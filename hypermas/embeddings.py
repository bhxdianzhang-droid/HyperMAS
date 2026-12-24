from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


class FrozenSentenceEncoder:


    def __init__(
        self,
        model_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        device: str = "cpu",
        max_length: int = 256,
    ) -> None:
        self.model_path = model_path
        self.dim = dim
        self.device = torch.device(device)
        self.max_length = max_length
        self._cache: Dict[str, torch.Tensor] = {}
        self._tokenizer = None
        self._model = None
        self._use_hash = model_path == "hash"

        if not self._use_hash:
            self._load_transformer()

    def _load_transformer(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        local_only = Path(self.model_path).exists()
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=local_only
        )
        self._model = AutoModel.from_pretrained(
            self.model_path, local_files_only=local_only
        )
        self._model.eval()
        self._model.to(self.device)
        for p in self._model.parameters():
            p.requires_grad_(False)
        hidden = getattr(self._model.config, "hidden_size", self.dim)
        self.dim = int(hidden)

    def _hash_encode(self, text: str) -> torch.Tensor:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return torch.from_numpy(vec)
        for tok in tokens:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) else -1.0
            vec[idx] += sign

        for a, b in zip(tokens, tokens[1:]):
            h = hashlib.blake2b(f"{a}_{b}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) else -1.0
            vec[idx] += 0.5 * sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return torch.from_numpy(vec)

    @torch.no_grad()
    def encode_batch(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        results: List[torch.Tensor | None] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for i, t in enumerate(texts):
            key = t[:2048]
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)
                missing_texts.append(key)

        if missing_texts:
            if self._use_hash:
                computed = [self._hash_encode(t) for t in missing_texts]
            else:
                assert self._tokenizer is not None and self._model is not None
                computed = []
                for start in range(0, len(missing_texts), batch_size):
                    chunk = missing_texts[start : start + batch_size]
                    enc = self._tokenizer(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self._model(**enc)
                    token_emb = out.last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
                    summed = torch.sum(token_emb * mask, dim=1)
                    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
                    pooled = F.normalize(summed / denom, p=2, dim=1).cpu()
                    for row in pooled:
                        computed.append(row)

            for idx, key, vec in zip(missing_indices, missing_texts, computed):
                self._cache[key] = vec
                results[idx] = vec

        return torch.stack([r for r in results if r is not None], dim=0)

    def encode(self, text: str) -> torch.Tensor:
        return self.encode_batch([text])[0]
