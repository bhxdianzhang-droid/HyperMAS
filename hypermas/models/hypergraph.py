from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hypermas.models.selector import RoleMixtureAssignment


@dataclass
class HyperedgeGroup:
    edge_id: int
    member_roles: List[str]
    anchor_role: str
    aggregator_role: str
    aggregator_model: str
    mean_affinity: float


class NodeEncoder(nn.Module):


    def __init__(self, embed_dim: int = 384, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, h_qr: torch.Tensor, mean_model_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_qr, mean_model_emb], dim=-1))


class HyperedgeBuilder(nn.Module):


    def __init__(
        self,
        embed_dim: int = 384,
        node_dim: int = 128,
        hidden_dim: int = 128,
        use_group_attention: bool = True,
    ) -> None:
        super().__init__()
        self.node_encoder = NodeEncoder(embed_dim=embed_dim, hidden_dim=node_dim)
        self.use_group_attention = use_group_attention
        if use_group_attention:
            self.group_attn = nn.MultiheadAttention(
                embed_dim=node_dim, num_heads=4, batch_first=True
            )
            self.attn_norm = nn.LayerNorm(node_dim)

        self.aff_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def compute_affinity_matrix(
        self,
        q_emb: torch.Tensor,
        active_h_qr: torch.Tensor,
        active_mean_model_embs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        z = self.node_encoder(active_h_qr, active_mean_model_embs)
        if self.use_group_attention and z.size(0) >= 2:
            z_seq = z.unsqueeze(0)
            attn_out, _ = self.group_attn(z_seq, z_seq, z_seq, need_weights=False)
            z = self.attn_norm(z + attn_out.squeeze(0))

        n = z.size(0)
        zi = z.unsqueeze(1).expand(n, n, -1)
        zj = z.unsqueeze(0).expand(n, n, -1)
        q_grid = q_emb.view(1, 1, -1).expand(n, n, -1)
        aff = self.aff_mlp(torch.cat([zi, zj, q_grid], dim=-1)).squeeze(-1)
        return z, aff

    def forward(
        self,
        q_emb: torch.Tensor,
        active_assignments: Sequence[RoleMixtureAssignment],
        active_h_qr: torch.Tensor,
        active_mean_model_embs: torch.Tensor,
        top_k: int = 2,
        sample: bool = True,
    ) -> Tuple[List[HyperedgeGroup], torch.Tensor, torch.Tensor, torch.Tensor]:

        device = q_emb.device
        n = len(active_assignments)
        if n < 2:
            empty_aff = torch.zeros((n, n), device=device)
            return [], torch.zeros((), device=device), torch.zeros((), device=device), empty_aff

        _, aff = self.compute_affinity_matrix(q_emb, active_h_qr, active_mean_model_embs)
        k_eff = max(1, min(top_k, n - 1))

        total_log_prob = torch.zeros((), device=device)
        entropies: List[torch.Tensor] = []

        raw_groups: List[Tuple[int, List[int]]] = []

        for i in range(n):
            mask = torch.ones(n, dtype=torch.bool, device=device)
            mask[i] = False
            chosen_partners: List[int] = []

            for _ in range(k_eff):
                scores = aff[i].masked_fill(~mask, -1e9)
                dist = torch.distributions.Categorical(logits=scores)
                if sample:
                    choice = dist.sample()
                else:
                    choice = torch.argmax(scores)
                total_log_prob = total_log_prob + dist.log_prob(choice)
                entropies.append(dist.entropy())
                c_idx = int(choice.item())
                chosen_partners.append(c_idx)
                mask = mask.clone()
                mask[c_idx] = False

            members = sorted([i] + chosen_partners)
            raw_groups.append((i, members))


        seen_keys: Dict[Tuple[int, ...], int] = {}
        hyperedges: List[HyperedgeGroup] = []
        aff_det = aff.detach()

        for anchor_i, members in raw_groups:
            if len(members) < 2:
                continue
            key = tuple(members)
            if key in seen_keys and n > k_eff + 1:

                partner_order = [
                    j for j in torch.argsort(aff_det[anchor_i], descending=True).tolist()
                    if j != anchor_i
                ]
                for extra in partner_order[k_eff:]:
                    alt = tuple(sorted([anchor_i] + partner_order[: k_eff - 1] + [extra]))
                    if alt not in seen_keys:
                        members = list(alt)
                        key = alt
                        break
            if key in seen_keys:
                continue
            seen_keys[key] = len(hyperedges)


            best_agg_local = members[0]
            best_mean_aff = -1e9
            for m_idx in members:
                others = [o for o in members if o != m_idx]
                mean_a = float(
                    sum(aff_det[m_idx, o].item() + aff_det[o, m_idx].item() for o in others)
                    / (2.0 * len(others))
                )
                if mean_a > best_mean_aff:
                    best_mean_aff = mean_a
                    best_agg_local = m_idx

            member_roles = sorted(active_assignments[idx].role_name for idx in members)
            agg_assign = active_assignments[best_agg_local]
            hyperedges.append(
                HyperedgeGroup(
                    edge_id=len(hyperedges),
                    member_roles=member_roles,
                    anchor_role=active_assignments[anchor_i].role_name,
                    aggregator_role=agg_assign.role_name,
                    aggregator_model=agg_assign.synthesizer_model,
                    mean_affinity=best_mean_aff,
                )
            )

        mean_entropy = (
            torch.stack(entropies).mean() if entropies else torch.zeros((), device=device)
        )
        return hyperedges, total_log_prob, mean_entropy, aff
