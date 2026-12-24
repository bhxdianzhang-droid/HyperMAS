from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hypermas.llm.profiles import ACTIVE_MODEL_NAMES, ALL_MODEL_NAMES, SKIP_INDEX, SKIP_TOKEN


@dataclass
class RoleMixtureAssignment:
    role_name: str
    role_index: int
    proposer_models: List[str]
    synthesizer_model: str
    active: bool
    active_model_indices: List[int]


class RoleMixtureSelector(nn.Module):


    def __init__(
        self,
        embed_dim: int = 384,
        hidden_dim: int = 128,
        pos_dim: int = 64,
        num_proposers: int = 2,
        num_models: int = len(ALL_MODEL_NAMES),
        temperature: float = 1.0,
        use_bilinear: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pos_dim = pos_dim
        self.num_proposers = num_proposers
        self.num_positions = num_proposers + 1
        self.num_models = num_models
        self.temperature = temperature
        self.use_bilinear = use_bilinear


        self.pos_embedding = nn.Embedding(self.num_positions, pos_dim)

        self.synth_skip_bias = nn.Parameter(torch.tensor(-1.8))

        if use_bilinear:


            self.row_proj = nn.Sequential(
                nn.Linear(embed_dim + pos_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.model_proj = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.score_head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:

            self.concat_mlp = nn.Sequential(
                nn.Linear(embed_dim * 2 + pos_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )

    def score_role(
        self,
        h_qr: torch.Tensor,
        model_embs: torch.Tensor,
    ) -> torch.Tensor:

        device = h_qr.device
        pos_ids = torch.arange(self.num_positions, device=device)
        e_p = self.pos_embedding(pos_ids)
        h_qr_exp = h_qr.unsqueeze(0).expand(self.num_positions, -1)

        if self.use_bilinear:
            row_h = self.row_proj(torch.cat([h_qr_exp, e_p], dim=-1))
            mod_h = self.model_proj(model_embs)
            P, M = row_h.size(0), mod_h.size(0)
            row_grid = row_h.unsqueeze(1).expand(P, M, -1)
            mod_grid = mod_h.unsqueeze(0).expand(P, M, -1)
            inter = torch.cat([row_grid, mod_grid, row_grid * mod_grid], dim=-1)
            logits = self.score_head(inter).squeeze(-1)
        else:
            P, M = self.num_positions, model_embs.size(0)
            row_cat = torch.cat([h_qr_exp, e_p], dim=-1).unsqueeze(1).expand(P, M, -1)
            mod_grid = model_embs.unsqueeze(0).expand(P, M, -1)
            logits = self.concat_mlp(torch.cat([row_cat, mod_grid], dim=-1)).squeeze(-1)

        logits = logits / max(1e-3, self.temperature)

        skip_bias = torch.zeros_like(logits)
        skip_bias[-1, SKIP_INDEX] = self.synth_skip_bias
        return logits + skip_bias

    def forward(
        self,
        role_names: Sequence[str],
        h_qr_list: torch.Tensor,
        model_embs: torch.Tensor,
        sample: bool = True,
        min_active_roles: int = 2,
        disable_role_mixture: bool = False,
        fixed_model_name: Optional[str] = None,
    ) -> Tuple[List[RoleMixtureAssignment], torch.Tensor, torch.Tensor]:

        device = h_qr_list.device
        total_log_prob = torch.zeros((), device=device)
        entropies: List[torch.Tensor] = []
        raw_assignments: List[RoleMixtureAssignment] = []
        synth_non_skip_scores: List[Tuple[float, int]] = []

        fixed_idx = (
            ALL_MODEL_NAMES.index(fixed_model_name)
            if fixed_model_name in ALL_MODEL_NAMES
            else 1
        )

        for r_idx, r_name in enumerate(role_names):
            logits = self.score_role(h_qr_list[r_idx], model_embs)

            if disable_role_mixture:

                synth_logits = logits[-1]
                probs_s = F.softmax(synth_logits, dim=-1)
                dist_s = torch.distributions.Categorical(probs=probs_s)

                p_skip = probs_s[SKIP_INDEX].clamp(1e-5, 1.0 - 1e-5)
                bern = torch.distributions.Bernoulli(probs=1.0 - p_skip)
                act = bern.sample() if sample else (1.0 - p_skip >= 0.5).float()
                total_log_prob = total_log_prob + bern.log_prob(act)
                entropies.append(bern.entropy())
                is_active = bool(act.item() > 0.5)
                synth_non_skip_scores.append((float((1.0 - p_skip).item()), r_idx))
                raw_assignments.append(
                    RoleMixtureAssignment(
                        role_name=r_name,
                        role_index=r_idx,
                        proposer_models=[ALL_MODEL_NAMES[fixed_idx]] if is_active else [],
                        synthesizer_model=ALL_MODEL_NAMES[fixed_idx] if is_active else SKIP_TOKEN,
                        active=is_active,
                        active_model_indices=[fixed_idx] if is_active else [],
                    )
                )
                continue


            synth_logits = logits[-1]
            synth_dist = torch.distributions.Categorical(logits=synth_logits)
            synth_action = synth_dist.sample() if sample else torch.argmax(synth_logits)
            total_log_prob = total_log_prob + synth_dist.log_prob(synth_action)
            entropies.append(synth_dist.entropy())


            non_skip_max = float(torch.max(synth_logits[:SKIP_INDEX]).item())
            synth_non_skip_scores.append((non_skip_max, r_idx))

            synth_idx = int(synth_action.item())
            is_active = synth_idx != SKIP_INDEX
            proposer_models: List[str] = []
            active_indices: List[int] = []

            if is_active:
                active_indices.append(synth_idx)
                for p in range(self.num_proposers):
                    p_logits = logits[p]

                    if p == 0:
                        masked = p_logits.clone()
                        masked[SKIP_INDEX] = -1e9
                        p_dist = torch.distributions.Categorical(logits=masked)
                        p_action = p_dist.sample() if sample else torch.argmax(masked)
                    else:
                        p_dist = torch.distributions.Categorical(logits=p_logits)
                        p_action = p_dist.sample() if sample else torch.argmax(p_logits)
                    total_log_prob = total_log_prob + p_dist.log_prob(p_action)
                    entropies.append(p_dist.entropy())
                    idx = int(p_action.item())
                    if idx != SKIP_INDEX:
                        proposer_models.append(ALL_MODEL_NAMES[idx])
                        active_indices.append(idx)

            raw_assignments.append(
                RoleMixtureAssignment(
                    role_name=r_name,
                    role_index=r_idx,
                    proposer_models=proposer_models,
                    synthesizer_model=ALL_MODEL_NAMES[synth_idx],
                    active=is_active,
                    active_model_indices=active_indices,
                )
            )


        active_count = sum(1 for a in raw_assignments if a.active)
        if active_count < min_active_roles:
            synth_non_skip_scores.sort(reverse=True)
            for _, r_idx in synth_non_skip_scores:
                if active_count >= min_active_roles:
                    break
                if not raw_assignments[r_idx].active:
                    logits = self.score_role(h_qr_list[r_idx], model_embs)
                    best_s = int(torch.argmax(logits[-1, :SKIP_INDEX]).item())
                    best_p = int(torch.argmax(logits[0, :SKIP_INDEX]).item())
                    if disable_role_mixture:
                        best_s = fixed_idx
                        best_p = fixed_idx
                    raw_assignments[r_idx] = RoleMixtureAssignment(
                        role_name=role_names[r_idx],
                        role_index=r_idx,
                        proposer_models=[ALL_MODEL_NAMES[best_p]],
                        synthesizer_model=ALL_MODEL_NAMES[best_s],
                        active=True,
                        active_model_indices=[best_s, best_p],
                    )
                    active_count += 1

        mean_entropy = (
            torch.stack(entropies).mean() if entropies else torch.zeros((), device=device)
        )
        return raw_assignments, total_log_prob, mean_entropy
