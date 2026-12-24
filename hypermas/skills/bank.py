from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SubHypergraphSchema:


    roles: List[str]
    hyperedges: List[List[str]]
    role_models: Dict[str, Tuple[List[str], str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roles": self.roles,
            "hyperedges": self.hyperedges,
            "role_models": {r: [list(p), s] for r, (p, s) in self.role_models.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SubHypergraphSchema":
        return cls(
            roles=list(d["roles"]),
            hyperedges=[list(e) for e in d["hyperedges"]],
            role_models={r: (list(v[0]), str(v[1])) for r, v in d["role_models"].items()},
        )


def canonical_signature(
    roles: Sequence[str],
    hyperedges: Sequence[Sequence[str]],
    topic_cluster: str = "",
) -> str:

    norm_roles = sorted(set(roles))
    norm_edges = sorted({tuple(sorted(set(e))) for e in hyperedges if len(set(e)) >= 2})
    edge_str = ";".join(",".join(e) for e in norm_edges)
    base = f"R[{'+'.join(norm_roles)}]|E[{edge_str}]"
    return f"{topic_cluster}::{base}" if topic_cluster else base


@dataclass
class CollaborativeSkill:


    skill_id: str
    signature: str
    domain: str
    embedding: torch.Tensor
    schema: SubHypergraphSchema
    template: str
    executor_model: str
    mean_utility: float
    mean_explicit_cost_k: float
    mean_compact_cost_k: float
    occurrences: int
    version: int = 1
    active: bool = True
    deactivated_reason: str = ""
    topic_cluster: str = ""
    rolling_window: int = 24
    rolling_outcomes: List[int] = field(default_factory=list)
    invocations: int = 0
    fallbacks: int = 0

    def record_outcome(self, correct: int, compact_tokens: int, fell_back: bool) -> None:
        self.invocations += 1
        if fell_back:
            self.fallbacks += 1
        self.rolling_outcomes.append(int(correct))
        if len(self.rolling_outcomes) > self.rolling_window:
            self.rolling_outcomes = self.rolling_outcomes[-self.rolling_window :]

        cost_k = compact_tokens / 1000.0
        if self.invocations == 1 or self.mean_compact_cost_k <= 0:
            self.mean_compact_cost_k = cost_k
        else:
            self.mean_compact_cost_k = 0.85 * self.mean_compact_cost_k + 0.15 * cost_k

    @property
    def rolling_success_rate(self) -> float:
        if not self.rolling_outcomes:
            return self.mean_utility
        return sum(self.rolling_outcomes) / len(self.rolling_outcomes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "signature": self.signature,
            "domain": self.domain,
            "embedding": [float(x) for x in self.embedding.detach().cpu().tolist()],
            "schema": self.schema.to_dict(),
            "template": self.template,
            "executor_model": self.executor_model,
            "mean_utility": self.mean_utility,
            "mean_explicit_cost_k": self.mean_explicit_cost_k,
            "mean_compact_cost_k": self.mean_compact_cost_k,
            "occurrences": self.occurrences,
            "version": self.version,
            "active": self.active,
            "deactivated_reason": self.deactivated_reason,
            "topic_cluster": self.topic_cluster,
            "rolling_window": self.rolling_window,
            "rolling_outcomes": list(self.rolling_outcomes),
            "invocations": self.invocations,
            "fallbacks": self.fallbacks,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CollaborativeSkill":
        return cls(
            skill_id=d["skill_id"],
            signature=d["signature"],
            domain=d["domain"],
            embedding=torch.tensor(d["embedding"], dtype=torch.float32),
            schema=SubHypergraphSchema.from_dict(d["schema"]),
            template=d["template"],
            executor_model=d["executor_model"],
            mean_utility=float(d["mean_utility"]),
            mean_explicit_cost_k=float(d["mean_explicit_cost_k"]),
            mean_compact_cost_k=float(d["mean_compact_cost_k"]),
            occurrences=int(d["occurrences"]),
            version=int(d.get("version", 1)),
            active=bool(d.get("active", True)),
            deactivated_reason=str(d.get("deactivated_reason", "")),
            topic_cluster=str(d.get("topic_cluster", "")),
            rolling_window=int(d.get("rolling_window", 24)),
            rolling_outcomes=list(d.get("rolling_outcomes", [])),
            invocations=int(d.get("invocations", 0)),
            fallbacks=int(d.get("fallbacks", 0)),
        )


class SkillBank:


    def __init__(self) -> None:
        self.skills: Dict[str, CollaborativeSkill] = {}
        self.deactivated_count: int = 0
        self.redistilled_count: int = 0
        self._signature_version: Dict[str, int] = {}

    @property
    def active_skills(self) -> List[CollaborativeSkill]:
        return [s for s in self.skills.values() if s.active]

    def has_active_signature(self, signature: str) -> bool:
        return any(s.active and s.signature == signature for s in self.skills.values())

    def add_or_update(self, skill: CollaborativeSkill) -> CollaborativeSkill:
        prev_v = self._signature_version.get(skill.signature, 0)
        is_redistill = prev_v > 0 and not self.has_active_signature(skill.signature)
        new_v = prev_v + 1
        self._signature_version[skill.signature] = new_v
        skill.version = new_v
        skill.skill_id = f"{skill.domain}_s{len(self.skills) + 1}_v{new_v}"
        if is_redistill:
            self.redistilled_count += 1
        self.skills[skill.skill_id] = skill
        return skill

    def retrieve(
        self,
        q_emb: torch.Tensor,
        tau_a: float = 0.55,
        max_skills: int = 1,
        domain: Optional[str] = None,
    ) -> List[Tuple[CollaborativeSkill, float]]:

        candidates = [
            s for s in self.skills.values()
            if s.active and (domain is None or s.domain == domain)
        ]
        if not candidates:
            return []

        q_norm = F.normalize(q_emb.detach().cpu().float().unsqueeze(0), p=2, dim=-1)
        mat = torch.stack(
            [F.normalize(s.embedding.detach().cpu().float(), p=2, dim=-1) for s in candidates],
            dim=0,
        )
        sims = torch.matmul(mat, q_norm.T).squeeze(-1).tolist()
        scored = [
            (skill, float(sim))
            for skill, sim in zip(candidates, sims)
            if float(sim) > tau_a
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:max_skills]

    def retire_underperforming(
        self,
        tau_off: float = 0.65,
        min_evals: int = 8,
    ) -> List[str]:

        retired: List[str] = []
        for s in self.skills.values():
            if not s.active:
                continue
            if len(s.rolling_outcomes) >= min_evals and s.rolling_success_rate < tau_off:
                s.active = False
                s.deactivated_reason = (
                    f"rolling_success={s.rolling_success_rate:.3f} < tau_off={tau_off:.2f}"
                )
                self.deactivated_count += 1
                retired.append(s.skill_id)
        return retired

    def summary(self) -> Dict[str, Any]:
        active = self.active_skills
        return {
            "active_skills": len(active),
            "total_created": len(self.skills),
            "deactivated": self.deactivated_count,
            "redistilled": self.redistilled_count,
            "median_occurrences": (
                sorted(s.occurrences for s in active)[len(active) // 2] if active else 0
            ),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "deactivated_count": self.deactivated_count,
            "redistilled_count": self.redistilled_count,
            "signature_version": self._signature_version,
            "skills": [s.to_dict() for s in self.skills.values()],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SkillBank":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls()
        bank.deactivated_count = int(data.get("deactivated_count", 0))
        bank.redistilled_count = int(data.get("redistilled_count", 0))
        bank._signature_version = {k: int(v) for k, v in data.get("signature_version", {}).items()}
        for sd in data.get("skills", []):
            s = CollaborativeSkill.from_dict(sd)
            bank.skills[s.skill_id] = s
        return bank
