from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from hypermas.config import HyperMASConfig
from hypermas.datasets.loaders import BenchmarkItem
from hypermas.embeddings import FrozenSentenceEncoder
from hypermas.engine.executor import HyperMASExecutor, HyperMASPolicy, QueryResult
from hypermas.llm.client import AsyncDeepSeekClient
from hypermas.models.verifier import VerifierSample
from hypermas.skills.bank import SkillBank
from hypermas.skills.distiller import ExecutionTrace, SkillDistiller


@dataclass
class EvolutionStagePoint:
    stage: int
    phase: int
    accuracy: float
    avg_explicit_edges: float
    skill_invocation_rate: float
    fallback_rate: float
    avg_tokens: float
    active_skills: int


@dataclass
class TrainingSummary:
    domain: str
    phase1_queries: int
    phase2_queries: int
    val_queries: int
    phase1_tokens: int
    phase2_tokens: int
    extract_calls: int
    extract_tokens: int
    total_wall_seconds: float
    skill_bank_summary: Dict[str, Any]
    verifier_stats: Dict[str, Any]
    evolution_curve: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "phase1_queries": self.phase1_queries,
            "phase2_queries": self.phase2_queries,
            "val_queries": self.val_queries,
            "phase1_tokens": self.phase1_tokens,
            "phase2_tokens": self.phase2_tokens,
            "extract_calls": self.extract_calls,
            "extract_tokens": self.extract_tokens,
            "total_wall_seconds": round(self.total_wall_seconds, 2),
            "skill_bank_summary": self.skill_bank_summary,
            "verifier_stats": self.verifier_stats,
            "evolution_curve": self.evolution_curve,
        }


class _EMAAdvantageBaseline:


    def __init__(self, decay: float = 0.9) -> None:
        self.decay = decay
        self.mean = 0.0
        self.var = 1.0
        self.initialized = False

    def normalize(self, rewards: List[float]) -> List[float]:
        if not rewards:
            return []
        b_mean = sum(rewards) / len(rewards)
        b_var = sum((r - b_mean) ** 2 for r in rewards) / max(1, len(rewards))
        if not self.initialized:
            self.mean = b_mean
            self.var = max(0.05, b_var)
            self.initialized = True
        else:
            self.mean = self.decay * self.mean + (1.0 - self.decay) * b_mean
            self.var = self.decay * self.var + (1.0 - self.decay) * max(0.02, b_var)
        std = math.sqrt(self.var + 1e-6)
        return [(r - self.mean) / std for r in rewards]


class HyperMASTrainer:


    def __init__(
        self,
        cfg: HyperMASConfig,
        llm: AsyncDeepSeekClient,
        encoder: FrozenSentenceEncoder,
        policy: Optional[HyperMASPolicy] = None,
        cost_aware_distill: bool = True,
        hypergraph_skill: bool = True,
        disable_role_mixture: bool = False,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.encoder = encoder
        self.policy = policy if policy is not None else HyperMASPolicy(cfg)
        self.policy.to(torch.device(cfg.device))
        self.executor = HyperMASExecutor(
            cfg=cfg,
            llm=llm,
            encoder=encoder,
            policy=self.policy,
            disable_role_mixture=disable_role_mixture,
        )
        self.distiller = SkillDistiller(
            cfg=cfg.distillation,
            llm=llm,
            s_max=cfg.hypergraph.s_max,
            cost_aware=cost_aware_distill,
            hypergraph_skill=hypergraph_skill,
        )
        self.bank = SkillBank()
        self.trace_buffer: List[ExecutionTrace] = []
        self.verifier_buffer: List[VerifierSample] = []

    def _policy_step(
        self,
        optimizer: torch.optim.Optimizer,
        batch_results: Sequence[QueryResult],
        rewards: List[float],
        ema: _EMAAdvantageBaseline,
    ) -> float:

        valid = [(res, r) for res, r in zip(batch_results, rewards) if res.log_prob is not None]
        if not valid:
            return 0.0

        raw_r = [r for _, r in valid]
        adv = ema.normalize(raw_r) if self.cfg.training.use_ema_advantage else raw_r

        losses = []
        for (res, _), a in zip(valid, adv):
            assert res.log_prob is not None and res.entropy is not None
            losses.append(-res.log_prob * float(a) - self.cfg.training.lambda_entropy * res.entropy)

        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.policy_parameters(), self.cfg.training.grad_clip)
        optimizer.step()
        return float(loss.item())

    async def train_domain(
        self,
        domain: str,
        train_items: Sequence[BenchmarkItem],
        val_items: Sequence[BenchmarkItem],
        batch_size: int = 10,
        phase1_override: Optional[int] = None,
        phase2_override: Optional[int] = None,
        verbose: bool = True,
    ) -> TrainingSummary:
        t0 = time.perf_counter()
        n_p1 = phase1_override if phase1_override is not None else self.cfg.training.phase1_steps.get(domain, 100)
        n_p2 = phase2_override if phase2_override is not None else self.cfg.training.phase2_steps.get(domain, 100)

        p1_items = list(train_items[:n_p1])
        p2_items = list(train_items[n_p1 : n_p1 + n_p2])
        if len(p2_items) < n_p2 and len(train_items) > 0:

            extra = list(train_items)[: (n_p2 - len(p2_items))]
            p2_items.extend(extra)

        optimizer = torch.optim.Adam(self.policy.policy_parameters(), lr=self.cfg.training.lr)
        ema1 = _EMAAdvantageBaseline()
        ema2 = _EMAAdvantageBaseline()

        evolution_curve: List[Dict[str, Any]] = []
        phase1_tokens = 0
        phase2_tokens = 0
        stage_counter = 0


        self.policy.train()
        stage_window: List[QueryResult] = []
        log_interval = max(batch_size, min(20, max(10, len(p1_items) // 3)))

        for start in range(0, len(p1_items), batch_size):
            batch = p1_items[start : start + batch_size]
            results = await asyncio.gather(
                *[
                    self.executor.execute_explicit_hypergraph(
                        item, sample_policy=True, seed_prefix=f"p1_{domain}_{start}"
                    )
                    for item in batch
                ]
            )
            rewards = [
                float(r.correct) - self.cfg.training.lambda_cost * (r.total_tokens / 1000.0)
                for r in results
            ]
            self._policy_step(optimizer, results, rewards, ema1)

            for r in results:
                phase1_tokens += r.total_tokens
                if r.trace is not None:
                    self.trace_buffer.append(r.trace)
            stage_window.extend(results)

            if len(stage_window) >= log_interval or (start + batch_size) >= len(p1_items):
                stage_counter += 1
                evolution_curve.append(self._summarize_stage(stage_counter, 1, stage_window))
                if verbose:
                    pt = evolution_curve[-1]
                    print(
                        f"[{domain} P1 stage {stage_counter}] acc={pt['accuracy']:.1f}% "
                        f"edges={pt['avg_explicit_edges']:.2f} tok={pt['avg_tokens']:.0f} "
                        f"traces={len(self.trace_buffer)}",
                        flush=True,
                    )
                stage_window = []


        distilled_init = await self.distiller.distill_from_buffer(
            self.trace_buffer, self.bank, domain=domain
        )
        if verbose:
            print(
                f"[{domain} Distill @P1->P2] +{len(distilled_init)} skills -> active={len(self.bank.active_skills)}",
                flush=True,
            )


        processed_p2 = 0
        trigger_every = max(batch_size, self.cfg.distillation.trigger_every)

        for start in range(0, len(p2_items), batch_size):
            batch = p2_items[start : start + batch_size]

            if processed_p2 > 0 and (processed_p2 % trigger_every) < batch_size:
                added = await self.distiller.distill_from_buffer(
                    self.trace_buffer, self.bank, domain=domain
                )
                if verbose and added:
                    print(
                        f"[{domain} Distill @P2 iter={processed_p2}] +{len(added)} skills "
                        f"(active={len(self.bank.active_skills)}, redistilled={self.bank.redistilled_count})",
                        flush=True,
                    )

            results = await asyncio.gather(
                *[
                    self.executor.execute_skill_guided(
                        item,
                        bank=self.bank,
                        sample_policy=True,
                        enable_skills=True,
                        enable_verifier=True,
                        seed_prefix=f"p2_{domain}_{start}",
                    )
                    for item in batch
                ]
            )


            rewards = [
                float(r.correct)
                - self.cfg.training.lambda_cost * (r.total_tokens / 1000.0)
                - self.cfg.training.mu_explicit_edge * float(r.explicit_hyperedges)
                for r in results
            ]
            self._policy_step(optimizer, results, rewards, ema2)

            for r in results:
                phase2_tokens += r.total_tokens
                if r.trace is not None:
                    self.trace_buffer.append(r.trace)
                if r.verifier_samples:
                    self.verifier_buffer.extend(r.verifier_samples)
                if r.skill_invoked and r.skill_id in self.bank.skills:

                    sk_label = int(r.verifier_samples[0].label) if r.verifier_samples else r.correct
                    self.bank.skills[r.skill_id].record_outcome(
                        correct=sk_label,
                        compact_tokens=r.compact_tokens or r.total_tokens,
                        fell_back=r.fallback_triggered,
                    )


            if len(self.verifier_buffer) >= 12:
                self.policy.verifier.fit_samples(self.verifier_buffer, epochs=16, lr=1e-3)


            retired = self.bank.retire_underperforming(
                tau_off=self.cfg.distillation.tau_off,
                min_evals=self.cfg.distillation.min_eval_before_retire,
            )
            if verbose and retired:
                print(f"[{domain} Retire] deactivated {retired}", flush=True)

            processed_p2 += len(batch)
            stage_window.extend(results)

            if len(stage_window) >= log_interval or (start + batch_size) >= len(p2_items):
                stage_counter += 1
                evolution_curve.append(self._summarize_stage(stage_counter, 2, stage_window))
                if verbose:
                    pt = evolution_curve[-1]
                    print(
                        f"[{domain} P2 stage {stage_counter}] acc={pt['accuracy']:.1f}% "
                        f"edges={pt['avg_explicit_edges']:.2f} inv={pt['skill_invocation_rate']:.2f} "
                        f"fb={pt['fallback_rate']:.1f}% tok={pt['avg_tokens']:.0f} "
                        f"skills={pt['active_skills']}",
                        flush=True,
                    )
                stage_window = []


        await self.distiller.distill_from_buffer(self.trace_buffer, self.bank, domain=domain)


        val_samples: List[VerifierSample] = []
        if val_items and self.bank.active_skills:
            val_results = await asyncio.gather(
                *[
                    self.executor.execute_skill_guided(
                        item,
                        bank=self.bank,
                        sample_policy=False,
                        enable_skills=True,
                        enable_verifier=False,
                        seed_prefix=f"val_{domain}",
                    )
                    for item in val_items
                ]
            )
            for vr in val_results:
                val_samples.extend(vr.verifier_samples)

        ver_fit = self.policy.verifier.fit_samples(self.verifier_buffer, epochs=22, lr=1e-3)
        cal_t, cal_b = (1.0, 0.0)
        if self.cfg.inference.use_calibrated_verifier and val_samples:
            cal_t, cal_b = self.policy.verifier.calibrate_on_validation(val_samples)

        self.policy.eval()
        return TrainingSummary(
            domain=domain,
            phase1_queries=len(p1_items),
            phase2_queries=len(p2_items),
            val_queries=len(val_items),
            phase1_tokens=phase1_tokens,
            phase2_tokens=phase2_tokens,
            extract_calls=self.distiller.extract_calls,
            extract_tokens=self.distiller.extract_tokens,
            total_wall_seconds=time.perf_counter() - t0,
            skill_bank_summary=self.bank.summary(),
            verifier_stats={
                **ver_fit,
                "val_samples": len(val_samples),
                "cal_temperature": round(cal_t, 4),
                "cal_bias": round(cal_b, 4),
            },
            evolution_curve=evolution_curve,
        )

    def _summarize_stage(
        self, stage: int, phase: int, results: Sequence[QueryResult]
    ) -> Dict[str, Any]:
        n = max(1, len(results))
        acc = 100.0 * sum(r.correct for r in results) / n
        edges = sum(r.explicit_hyperedges for r in results) / n
        inv_list = [r for r in results if r.skill_invoked]
        inv_rate = len(inv_list) / n
        fb_rate = (
            100.0 * sum(1 for r in inv_list if r.fallback_triggered) / len(inv_list)
            if inv_list
            else 100.0
        )
        avg_tok = sum(r.total_tokens for r in results) / n
        return {
            "stage": stage,
            "phase": phase,
            "accuracy": round(acc, 2),
            "avg_explicit_edges": round(edges, 2),
            "skill_invocation_rate": round(inv_rate, 3),
            "fallback_rate": round(fb_rate, 1),
            "avg_tokens": round(avg_tok, 1),
            "active_skills": len(self.bank.active_skills),
        }
