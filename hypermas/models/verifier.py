from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


INTRINSIC_DIM = 6
STATS_DIM = 3


@dataclass
class VerifierSample:
    q_emb: torch.Tensor
    out_emb: torch.Tensor
    skill_emb: torch.Tensor
    u_bar: float
    c_bar_k: float
    alpha_sim: float
    intrinsic: List[float]
    label: float


class CalibratedSkillVerifier(nn.Module):


    def __init__(
        self,
        embed_dim: int = 384,
        hidden_dim: int = 128,
        use_intrinsic_signals: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.use_intrinsic_signals = use_intrinsic_signals
        self.struct_dim = STATS_DIM + (INTRINSIC_DIM if use_intrinsic_signals else 0)

        self.semantic_branch = nn.Sequential(
            nn.Linear(embed_dim * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.struct_branch = nn.Sequential(
            nn.Linear(self.struct_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(64 + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("cal_temperature", torch.tensor(1.0))
        self.register_buffer("cal_bias", torch.tensor(0.0))
        self.trained: bool = False

    def _split_inputs(
        self,
        q_emb: torch.Tensor,
        out_emb: torch.Tensor,
        skill_emb: torch.Tensor,
        u_bar: float,
        c_bar_k: float,
        alpha_sim: float,
        intrinsic: Optional[Sequence[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = q_emb.device
        sem = torch.cat([q_emb, out_emb, skill_emb], dim=-1)
        stats = [float(u_bar), min(float(c_bar_k) / 10.0, 2.0), float(alpha_sim)]
        if self.use_intrinsic_signals:
            sig = list(intrinsic) if intrinsic is not None else [1.0, 1.0, 0.5, 0.5, 1.0, 0.3]
            stats.extend(float(x) for x in sig[:INTRINSIC_DIM])
        struct = torch.tensor(stats, dtype=torch.float32, device=device)
        return sem, struct

    def forward_logits(self, sem: torch.Tensor, struct: torch.Tensor) -> torch.Tensor:
        h_sem = self.semantic_branch(sem)
        h_str = self.struct_branch(struct)
        return self.fusion_mlp(torch.cat([h_sem, h_str], dim=-1)).squeeze(-1)

    def _heuristic_prior(
        self,
        u_bar: float,
        alpha_sim: float,
        intrinsic: Optional[Sequence[float]] = None,
    ) -> float:
        if self.use_intrinsic_signals and intrinsic is not None:
            clean_stop, format_valid, self_consistent, _, no_conflict, _ = intrinsic[:INTRINSIC_DIM]
            if clean_stop < 0.5 or format_valid < 0.5:
                return 0.05
            if self_consistent < 0.25 or no_conflict < 0.5:
                return 0.35


            sim_scaled = min(1.0, max(0.0, (alpha_sim - 0.35) / 0.45))
            score = 0.28 * u_bar + 0.32 * sim_scaled + 0.30 * self_consistent + 0.10 * no_conflict
            return float(max(0.05, min(0.96, score)))
        return float(max(0.05, min(0.95, 0.55 * u_bar + 0.45 * alpha_sim)))

    def predict_confidence(
        self,
        q_emb: torch.Tensor,
        out_emb: torch.Tensor,
        skill_emb: torch.Tensor,
        u_bar: float,
        c_bar_k: float,
        alpha_sim: float,
        intrinsic: Optional[Sequence[float]] = None,
    ) -> float:


        if self.use_intrinsic_signals and intrinsic is not None:
            if intrinsic[0] < 0.5 or intrinsic[1] < 0.5:
                return 0.05

        prior = self._heuristic_prior(u_bar, alpha_sim, intrinsic)
        if not self.trained:
            return prior

        self.eval()
        with torch.no_grad():
            sem, struct = self._split_inputs(
                q_emb, out_emb, skill_emb, u_bar, c_bar_k, alpha_sim, intrinsic
            )
            logit = self.forward_logits(sem.unsqueeze(0), struct.unsqueeze(0))[0]
            t_val = float(self.cal_temperature.item())
            b_val = float(self.cal_bias.item())
            if not math.isfinite(t_val) or not math.isfinite(b_val):
                t_val, b_val = 1.0, 0.0
            t_clamped = max(0.5, min(3.0, t_val))
            cal_logit = logit / t_clamped + b_val
            prob = float(torch.sigmoid(cal_logit).item())
            if not math.isfinite(prob):
                prob = prior


        if self.use_intrinsic_signals and intrinsic is not None:
            if intrinsic[2] < 0.15 or intrinsic[4] < 0.5:
                prob = min(prob, 0.42)
        return float(max(0.01, min(0.99, prob)))

    def fit_samples(
        self,
        samples: Sequence[VerifierSample],
        epochs: int = 20,
        lr: float = 1e-3,
        weight_decay: float = 5e-2,
    ) -> Dict[str, float]:

        if len(samples) < 6:
            return {"loss": 0.0, "n": float(len(samples)), "pos": 0.0, "neg": 0.0}

        device = next(self.parameters()).device
        sems, structs = [], []
        for s in samples:
            sm, st = self._split_inputs(
                s.q_emb.to(device),
                s.out_emb.to(device),
                s.skill_emb.to(device),
                s.u_bar,
                s.c_bar_k,
                s.alpha_sim,
                s.intrinsic,
            )
            sems.append(sm)
            structs.append(st)
        sem_t = torch.stack(sems, dim=0)
        str_t = torch.stack(structs, dim=0)
        ys = torch.tensor([s.label for s in samples], dtype=torch.float32, device=device)

        pos = float(ys.sum().item())
        neg = float(len(samples) - pos)
        if pos < 1 or neg < 1:

            return {"loss": 0.0, "n": float(len(samples)), "pos": pos, "neg": neg}


        neg_weight = min(2.4, max(1.0, (pos / neg) ** 0.45))
        sample_weights = torch.where(ys > 0.5, torch.ones_like(ys), torch.full_like(ys, neg_weight))
        ys_smooth = ys * 0.95 + 0.025

        self.train()
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        final_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.forward_logits(sem_t, str_t)
            bce = F.binary_cross_entropy_with_logits(logits, ys_smooth, reduction="none")
            loss = (bce * sample_weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            final_loss = float(loss.item())

        self.trained = True
        self.eval()
        return {"loss": final_loss, "n": float(len(samples)), "pos": pos, "neg": neg}

    def calibrate_on_validation(self, val_samples: Sequence[VerifierSample]) -> Tuple[float, float]:

        if len(val_samples) < 10 or not self.trained:
            return float(self.cal_temperature.item()), float(self.cal_bias.item())

        ys_list = [s.label for s in val_samples]
        pos = sum(1 for y in ys_list if y > 0.5)
        neg = len(ys_list) - pos
        if pos < 2 or neg < 2:
            return float(self.cal_temperature.item()), float(self.cal_bias.item())

        device = next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            sems, structs = [], []
            for s in val_samples:
                sm, st = self._split_inputs(
                    s.q_emb.to(device),
                    s.out_emb.to(device),
                    s.skill_emb.to(device),
                    s.u_bar,
                    s.c_bar_k,
                    s.alpha_sim,
                    s.intrinsic,
                )
                sems.append(sm)
                structs.append(st)
            raw_logits = self.forward_logits(torch.stack(sems), torch.stack(structs)).detach().clamp(-10.0, 10.0)
            ys = torch.tensor(ys_list, dtype=torch.float32, device=device)

        log_temp = nn.Parameter(torch.zeros((), device=device))
        bias = nn.Parameter(torch.zeros((), device=device))
        opt = torch.optim.Adam([log_temp, bias], lr=0.05)

        for _ in range(80):
            opt.zero_grad()
            t = torch.exp(log_temp.clamp(-0.5, 1.1))
            b = bias.clamp(-0.8, 0.8)
            loss = F.binary_cross_entropy_with_logits(raw_logits / t + b, ys) + 0.02 * (log_temp ** 2 + bias ** 2)
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()

        t_final = float(torch.exp(log_temp.clamp(-0.5, 1.1)).item())
        b_final = float(bias.clamp(-0.8, 0.8).item())
        if not (math.isfinite(t_final) and math.isfinite(b_final)):
            t_final, b_final = 1.0, 0.0
        self.cal_temperature.fill_(t_final)
        self.cal_bias.fill_(b_final)
        return t_final, b_final
