from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from hypermas.config import HyperMASConfig
from hypermas.datasets.loaders import BenchmarkItem
from hypermas.embeddings import FrozenSentenceEncoder
from hypermas.engine.executor import HyperMASExecutor, HyperMASPolicy
from hypermas.llm.client import AsyncDeepSeekClient
from hypermas.skills.bank import SkillBank


class HyperMASService:
    def __init__(self, cfg: HyperMASConfig, checkpoint_root: str | Path) -> None:
        self.cfg = cfg
        self.encoder = FrozenSentenceEncoder(
            cfg.embedding.model_path, dim=cfg.embedding.dim, device=cfg.embedding.device
        )
        self.policies: Dict[str, HyperMASPolicy] = {}
        self.banks: Dict[str, SkillBank] = {}
        root = Path(checkpoint_root)
        for domain in ("math", "code", "knowledge"):
            d_dir = root / domain
            pol = HyperMASPolicy(cfg)
            if (d_dir / "policy.pt").exists():
                pol.load(d_dir / "policy.pt", map_location=cfg.device)
            else:
                pol.eval()
            bank = SkillBank.load(d_dir / "skill_bank.json") if (d_dir / "skill_bank.json").exists() else SkillBank()
            self.policies[domain] = pol
            self.banks[domain] = bank

    async def solve_async(
        self,
        query: str,
        domain: str = "math",
        answer_type: str = "numeric",
        enable_skills: bool = True,
        enable_verifier: bool = True,
    ) -> Dict[str, Any]:
        if domain not in self.policies:
            raise ValueError(f"Unsupported domain: {domain}")
        item = BenchmarkItem(
            item_id="api_query",
            benchmark="api",
            domain=domain,
            subject=domain,
            query=query,
            answer=0.0 if answer_type == "numeric" else "",
            answer_type=answer_type,
        )
        async with AsyncDeepSeekClient(self.cfg.llm) as llm:
            executor = HyperMASExecutor(self.cfg, llm, self.encoder, self.policies[domain])
            res = await executor.execute_skill_guided(
                item,
                bank=self.banks[domain],
                sample_policy=False,
                enable_skills=enable_skills,
                enable_verifier=enable_verifier,
                seed_prefix="api",
            )
        return {
            "answer": res.final_text,
            "domain": domain,
            "skill_invoked": res.skill_invoked,
            "skill_accepted": res.skill_accepted,
            "fallback_triggered": res.fallback_triggered,
            "skill_id": res.skill_id,
            "explicit_hyperedges": res.explicit_hyperedges,
            "total_tokens": res.total_tokens,
            "latency_s": round(res.latency_s, 3),
        }


def run_http_server(
    cfg: HyperMASConfig,
    checkpoint_root: str | Path,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    service = HyperMASService(cfg, checkpoint_root)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "domains": {
                            d: len(b.active_skills) for d, b in service.banks.items()
                        },
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/v1/solve":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                query = str(body["query"])
                domain = str(body.get("domain", "math"))
                answer_type = str(body.get("answer_type", "numeric"))
                enable_skills = bool(body.get("enable_skills", True))
                enable_verifier = bool(body.get("enable_verifier", True))
                result = asyncio.run(
                    service.solve_async(
                        query=query,
                        domain=domain,
                        answer_type=answer_type,
                        enable_skills=enable_skills,
                        enable_verifier=enable_verifier,
                    )
                )
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"HyperMAS HTTP server listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
