from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from hypermas.config import DistillationConfig
from hypermas.llm.client import AsyncDeepSeekClient
from hypermas.skills.bank import (
    CollaborativeSkill,
    SkillBank,
    SubHypergraphSchema,
    canonical_signature,
)


SKILL_EXTRACT_PROMPT = """You are given {N} successful execution traces that share the role-hyperedge signature {{{roles}, {hyperedges}}}.
Each trace contains the query, the per-role intermediate outputs, and the final answer. Write one self-contained instruction that captures the coordination behaviour these traces have in common. Include
(1) the order in which roles act, (2) what each role checks or produces, (3) the verification criterion that appears in the successful traces, and (4) the required output format. Do not include problem-specific content. Do not exceed 200 words."""


@dataclass
class ExecutionTrace:
    item_id: str
    domain: str
    subject: str
    query: str
    q_emb: torch.Tensor
    active_roles: List[str]
    role_models: Dict[str, Tuple[List[str], str]]
    hyperedges: List[List[str]]
    node_outputs: Dict[str, str]
    hyperedge_outputs: List[str]
    final_answer_text: str
    correct: int
    total_tokens: int
    from_fallback: bool = False


def _subject_cluster(domain: str, subject: str) -> str:

    if domain != "knowledge" or not subject:
        return domain
    s = subject.lower()
    if any(k in s for k in ("math", "algebra", "calculus", "statistics", "econometrics", "logic")):
        return "mmlu_quantitative"
    if any(k in s for k in ("physics", "astronomy", "electrical")):
        return "mmlu_physics_eng"
    if any(k in s for k in ("chemistry", "biology", "anatomy", "virology", "genetics", "nutrition")):
        return "mmlu_bio_chem"
    if any(k in s for k in ("medicine", "clinical", "medical", "aging")):
        return "mmlu_medicine"
    if any(k in s for k in ("computer", "machine_learning", "security")):
        return "mmlu_cs"
    if any(k in s for k in ("law", "jurisprudence", "moral", "ethics", "philosophy", "religion")):
        return "mmlu_law_phil"
    if any(k in s for k in ("history", "prehistory", "government", "politics", "foreign", "geography")):
        return "mmlu_history_gov"
    if any(k in s for k in ("economics", "accounting", "business", "management", "marketing", "public_relations")):
        return "mmlu_econ_biz"
    if any(k in s for k in ("psychology", "sociology", "human_sexuality")):
        return "mmlu_psych_soc"
    return "mmlu_general"


def extract_connected_subhypergraphs(
    trace: ExecutionTrace,
    s_max: int = 3,
    hypergraph_mode: bool = True,
) -> List[Tuple[List[str], List[List[str]]]]:

    if not hypergraph_mode:

        return [([r], []) for r in trace.active_roles[:1]]

    valid_edges = [sorted(set(e)) for e in trace.hyperedges if len(set(e)) >= 2]
    if not valid_edges:
        return []

    subgraphs: Dict[Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]], Tuple[List[str], List[List[str]]]] = {}


    for e in valid_edges:
        if len(e) <= s_max:
            key = (tuple(e), (tuple(e),))
            subgraphs[key] = (list(e), [list(e)])


    for i in range(len(valid_edges)):
        set_i = set(valid_edges[i])
        for j in range(i + 1, len(valid_edges)):
            set_j = set(valid_edges[j])
            if not (set_i & set_j):
                continue
            union = sorted(set_i | set_j)
            if len(union) <= s_max:
                edges_pair = sorted({tuple(valid_edges[i]), tuple(valid_edges[j])})
                key = (tuple(union), tuple(edges_pair))
                subgraphs[key] = (union, [list(e) for e in edges_pair])


    ranked = sorted(
        subgraphs.values(),
        key=lambda x: (len(x[1]), len(x[0])),
        reverse=True,
    )
    return ranked[:2]


def _spherical_subclusters(
    entries: Sequence[Tuple[ExecutionTrace, List[str], List[List[str]]]],
    max_clusters: int,
    min_cluster_size: int = 3,
) -> List[List[Tuple[ExecutionTrace, List[str], List[List[str]]]]]:

    n = len(entries)
    k = min(max_clusters, max(1, n // max(min_cluster_size, 1)))
    if k <= 1 or n < min_cluster_size * 2:
        return [list(entries)]

    embs = torch.stack(
        [F.normalize(tr.q_emb.detach().cpu().float(), p=2, dim=-1) for tr, _, _ in entries],
        dim=0,
    )

    chosen = [0]
    for _ in range(1, k):
        centroids = embs[chosen]
        max_sim = (embs @ centroids.T).max(dim=-1).values
        for c in chosen:
            max_sim[c] = 2.0
        next_idx = int(torch.argmin(max_sim).item())
        chosen.append(next_idx)

    C = F.normalize(embs[chosen].clone(), p=2, dim=-1)
    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(12):
        assign = (embs @ C.T).argmax(dim=-1)
        for j in range(k):
            mask = assign == j
            if mask.any():
                C[j] = F.normalize(embs[mask].mean(dim=0), p=2, dim=-1)

    buckets: List[List[Tuple[ExecutionTrace, List[str], List[List[str]]]]] = [[] for _ in range(k)]
    for idx, entry in enumerate(entries):
        buckets[int(assign[idx].item())].append(entry)
    return [b for b in buckets if len(b) >= min(2, min_cluster_size)]


class SkillDistiller:


    def __init__(
        self,
        cfg: DistillationConfig,
        llm: AsyncDeepSeekClient,
        s_max: int = 3,
        cost_aware: bool = True,
        hypergraph_skill: bool = True,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.s_max = s_max
        self.cost_aware = cost_aware
        self.hypergraph_skill = hypergraph_skill
        self.extract_calls: int = 0
        self.extract_tokens: int = 0

    def distillation_score(
        self,
        mean_utility: float,
        mean_explicit_cost_k: float,
        occurrences: int,
    ) -> float:

        lam = self.cfg.lambda_d if self.cost_aware else 0.0
        return float(mean_utility - lam * mean_explicit_cost_k + self.cfg.mu_d * math.log1p(occurrences))

    async def distill_from_buffer(
        self,
        traces: Sequence[ExecutionTrace],
        bank: SkillBank,
        domain: str,
        tau_d_override: Optional[float] = None,
    ) -> List[CollaborativeSkill]:

        tau_d = self.cfg.tau_d if tau_d_override is None else tau_d_override


        all_by_sig: Dict[str, List[Tuple[ExecutionTrace, List[str], List[List[str]]]]] = defaultdict(list)
        succ_by_sig: Dict[str, List[Tuple[ExecutionTrace, List[str], List[List[str]]]]] = defaultdict(list)

        for tr in traces:
            if tr.domain != domain:
                continue
            cluster = _subject_cluster(tr.domain, tr.subject)
            cands = extract_connected_subhypergraphs(
                tr, s_max=self.s_max, hypergraph_mode=self.hypergraph_skill
            )
            for v_nodes, e_edges in cands:
                sig = canonical_signature(v_nodes, e_edges, topic_cluster=cluster)
                all_by_sig[sig].append((tr, v_nodes, e_edges))
                if tr.correct == 1:
                    succ_by_sig[sig].append((tr, v_nodes, e_edges))

        newly_distilled: List[CollaborativeSkill] = []
        max_sub_k = {"math": 4, "code": 4, "knowledge": 3}.get(domain, 3)

        for sig, succ_entries in succ_by_sig.items():
            n_succ_total = len(succ_entries)
            if n_succ_total < self.cfg.min_occurrences:
                continue

            total_entries = all_by_sig[sig]
            mean_u_sig = n_succ_total / max(1, len(total_entries))


            subclusters = _spherical_subclusters(
                succ_entries,
                max_clusters=max_sub_k,
                min_cluster_size=max(3, self.cfg.min_occurrences),
            )
            for c_idx, cluster_entries in enumerate(subclusters):
                sub_sig = f"{sig}#c{c_idx}" if len(subclusters) > 1 else sig
                if bank.has_active_signature(sub_sig):
                    continue
                n_succ = len(cluster_entries)
                if n_succ < self.cfg.min_occurrences:
                    continue

                mean_u = mean_u_sig
                sub_costs_k: List[float] = []
                for tr, v_nodes, _ in cluster_entries:
                    frac = min(1.0, len(v_nodes) / max(1, len(tr.active_roles)))
                    sub_costs_k.append((tr.total_tokens / 1000.0) * max(0.5, frac))
                mean_cost_k = sum(sub_costs_k) / max(1, len(sub_costs_k))

                score = self.distillation_score(mean_u, mean_cost_k, n_succ)
                if score <= tau_d:
                    continue

                rep_roles = cluster_entries[0][1]
                rep_edges = cluster_entries[0][2]
                role_models: Dict[str, Tuple[List[str], str]] = {}
                for r in rep_roles:
                    model_counts = Counter(
                        (tuple(tr.role_models[r][0]), tr.role_models[r][1])
                        for tr, _, _ in cluster_entries
                        if r in tr.role_models
                    )
                    if model_counts:
                        best_p, best_s = model_counts.most_common(1)[0][0]
                        role_models[r] = (list(best_p), best_s)
                    else:
                        role_models[r] = (["flash-low"], "flash-low")

                schema = SubHypergraphSchema(
                    roles=rep_roles,
                    hyperedges=rep_edges,
                    role_models=role_models,
                )


                h_sigma = torch.stack(
                    [tr.q_emb.detach().cpu().float() for tr, _, _ in cluster_entries], dim=0
                ).mean(dim=0)
                h_sigma = F.normalize(h_sigma, p=2, dim=-1)


                template = await self._extract_template(sub_sig, rep_roles, rep_edges, cluster_entries[:5])


                executor_model = "flash-low"
                if domain == "math" and mean_u >= 0.94 and mean_cost_k < 2.4:
                    executor_model = "flash-fast"

                cluster_tag = _subject_cluster(domain, cluster_entries[0][0].subject)
                skill = CollaborativeSkill(
                    skill_id="pending",
                    signature=sub_sig,
                    domain=domain,
                    embedding=h_sigma,
                    schema=schema,
                    template=template,
                    executor_model=executor_model,
                    mean_utility=mean_u,
                    mean_explicit_cost_k=mean_cost_k,
                    mean_compact_cost_k=mean_cost_k * 0.35,
                    occurrences=n_succ,
                    topic_cluster=cluster_tag,
                    rolling_window=self.cfg.rolling_window,
                )
                added = bank.add_or_update(skill)
                newly_distilled.append(added)

        return newly_distilled

    async def _extract_template(
        self,
        signature: str,
        roles: Sequence[str],
        hyperedges: Sequence[Sequence[str]],
        sample_entries: Sequence[Tuple[ExecutionTrace, List[str], List[List[str]]]],
    ) -> str:

        prompt_header = SKILL_EXTRACT_PROMPT.format(
            N=len(sample_entries),
            roles=", ".join(roles),
            hyperedges=", ".join("(" + ", ".join(e) + ")" for e in hyperedges) or "(single-role)",
        )
        trace_blocks: List[str] = []
        for idx, (tr, v_nodes, _) in enumerate(sample_entries):
            role_summaries = []
            for r in v_nodes:
                out = (tr.node_outputs.get(r, "") or "")[:360].replace("\n", " ")
                role_summaries.append(f"  - {r}: {out}")
            final_snip = (tr.final_answer_text or "")[:240].replace("\n", " ")
            trace_blocks.append(
                f"Trace {idx + 1}:\n"
                f"  Query: {tr.query[:260].replace(chr(10), ' ')}\n"
                + "\n".join(role_summaries)
                + f"\n  Final answer: {final_snip}"
            )
        user_content = f"{prompt_header}\n\n" + "\n\n".join(trace_blocks)
        resp = await self.llm.generate(
            messages=[
                {
                    "role": "system",
                    "content": "You distill multi-agent execution traces into crisp, reusable <=200-word skill procedures.",
                },
                {"role": "user", "content": user_content},
            ],
            profile_name="flash-fast",
            temperature=0.0,
            max_tokens=360,
            seed_tag=f"extract_{signature}",
        )
        self.extract_calls += 1
        self.extract_tokens += resp.total_tokens


        words = resp.content.strip().split()
        if len(words) > self.cfg.max_skill_words:
            return " ".join(words[: self.cfg.max_skill_words])
        return resp.content.strip()
