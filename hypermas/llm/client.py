from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from hypermas.config import LLMConfig
from hypermas.llm.profiles import BackboneProfile, get_profile


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    from_disk_cache: bool = False
    finish_reason: str = "stop"
    latency_s: float = 0.0
    profile_name: str = ""


@dataclass
class TokenStats:
    calls: int = 0
    api_calls: int = 0
    disk_cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_cache_hit_tokens: int = 0
    errors: int = 0

    def record(self, resp: LLMResponse) -> None:
        self.calls += 1
        if resp.from_disk_cache:
            self.disk_cache_hits += 1
        else:
            self.api_calls += 1
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.total_tokens += resp.total_tokens
        self.api_cache_hit_tokens += resp.cache_hit_tokens

    def to_dict(self) -> Dict[str, int]:
        return {
            "calls": self.calls,
            "api_calls": self.api_calls,
            "disk_cache_hits": self.disk_cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "api_cache_hit_tokens": self.api_cache_hit_tokens,
            "errors": self.errors,
        }


class _SQLiteCache:


    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM llm_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, value: Dict[str, Any]) -> None:
        blob = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, payload, created_at) VALUES (?, ?, ?)",
                (key, blob, time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class AsyncDeepSeekClient:


    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.api_key = cfg.api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = cfg.base_url.rstrip("/")
        if not self.base_url.endswith("/chat/completions"):
            self.endpoint = f"{self.base_url}/chat/completions"
        else:
            self.endpoint = self.base_url
        self._cache = _SQLiteCache(cfg.cache_path) if cfg.cache_path else None
        self._sem: Optional[asyncio.Semaphore] = None
        self._client: Optional[httpx.AsyncClient] = None
        self.stats = TokenStats()

    async def __aenter__(self) -> "AsyncDeepSeekClient":
        self._ensure_client()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    def _ensure_client(self) -> None:
        if self._sem is None:
            self._sem = asyncio.Semaphore(max(1, self.cfg.max_concurrency))
        if self._client is None:
            limits = httpx.Limits(
                max_connections=max(64, self.cfg.max_concurrency * 2),
                max_keepalive_connections=max(32, self.cfg.max_concurrency),
            )
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.cfg.timeout_seconds, connect=15.0),
                limits=limits,
            )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        profile: BackboneProfile,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        model = profile.api_model or self.cfg.model
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else profile.max_tokens,
        }
        if profile.thinking_enabled:
            payload["thinking"] = {"type": "enabled"}
            if profile.reasoning_effort:
                payload["reasoning_effort"] = profile.reasoning_effort

        else:
            payload["thinking"] = {"type": "disabled"}
            temp = profile.default_temperature if temperature is None else temperature
            payload["temperature"] = float(temp)
        return payload

    @staticmethod
    def _cache_key(payload: Dict[str, Any], seed_tag: str = "") -> str:
        raw = json.dumps({"payload": payload, "tag": seed_tag}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def generate(
        self,
        messages: List[Dict[str, str]],
        profile_name: str = "flash-low",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed_tag: str = "",
        use_cache: bool = True,
    ) -> LLMResponse:
        profile = get_profile(profile_name)
        payload = self._build_payload(messages, profile, temperature=temperature, max_tokens=max_tokens)
        key = self._cache_key(payload, seed_tag=seed_tag)

        if use_cache and self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                resp = LLMResponse(
                    content=cached["content"],
                    reasoning_content=cached.get("reasoning_content", ""),
                    prompt_tokens=int(cached["prompt_tokens"]),
                    completion_tokens=int(cached["completion_tokens"]),
                    total_tokens=int(cached["total_tokens"]),
                    cache_hit_tokens=int(cached.get("cache_hit_tokens", 0)),
                    from_disk_cache=True,
                    finish_reason=cached.get("finish_reason", "stop"),
                    latency_s=0.0,
                    profile_name=profile_name,
                )
                self.stats.record(resp)
                return resp

        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Export DEEPSEEK_API_KEY or configure it in .env."
            )

        self._ensure_client()
        assert self._sem is not None and self._client is not None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries):
            t0 = time.perf_counter()
            try:
                async with self._sem:
                    r = await self._client.post(self.endpoint, json=payload, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable HTTP {r.status_code}: {r.text[:200]}",
                        request=r.request,
                        response=r,
                    )
                r.raise_for_status()
                data = r.json()
                choice = data["choices"][0]
                msg = choice["message"]
                usage = data.get("usage", {})
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                tt = int(usage.get("total_tokens", pt + ct))
                chit = int(usage.get("prompt_cache_hit_tokens", 0))
                finish = str(choice.get("finish_reason", "stop"))
                dt = time.perf_counter() - t0

                record = {
                    "content": content,
                    "reasoning_content": reasoning,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": tt,
                    "cache_hit_tokens": chit,
                    "finish_reason": finish,
                }
                if use_cache and self._cache is not None and content:
                    self._cache.set(key, record)

                resp = LLMResponse(
                    content=content,
                    reasoning_content=reasoning,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    cache_hit_tokens=chit,
                    from_disk_cache=False,
                    finish_reason=finish,
                    latency_s=dt,
                    profile_name=profile_name,
                )
                self.stats.record(resp)
                return resp
            except Exception as e:
                last_err = e
                backoff = min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.8))
                await asyncio.sleep(backoff)

        self.stats.errors += 1
        raise RuntimeError(f"DeepSeek API failed after {self.cfg.max_retries} retries: {last_err}")
