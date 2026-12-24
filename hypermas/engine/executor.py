from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from hypermas.config import HyperMASConfig
from hypermas.datasets.evaluator import evaluate_answer, extract_intrinsic_signals
from hypermas.datasets.loaders import BenchmarkItem
from hypermas.embeddings import FrozenSentenceEncoder
from hypermas.llm.client import AsyncDeepSeekClient, LLMResponse
from hypermas.llm.profiles import ALL_MODEL_NAMES, MODEL_POOL
from hypermas.models.hypergraph import HyperedgeBuilder, HyperedgeGroup
from hypermas.models.selector import RoleMixtureAssignment, RoleMixtureSelector
from hypermas.models.verifier import CalibratedSkillVerifier, VerifierSample
from hypermas.roles import (
    RoleSpec,
    build_compact_skill_messages,
    build_final_synthesizer_prompt,
    build_hyperedge_prompt,
    build_node_synthesizer_messages,
    build_proposer_messages,
    get_roles_for_domain,
    maybe_augment_with_sandbox,
)
from hypermas.skills.bank import CollaborativeSkill, SkillBank, SubHypergraphSchema
from hypermas.skills.distiller import ExecutionTrace


@dataclass
class QueryResult:
    item_id: str
    benchmark: str
    domain: str
    subject: str
    correct: int
    parsed_answer: Any
    eval_info: str
    final_text: str
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    explicit_hyperedges: int
    skill_invoked: bool
    skill_accepted: bool
    fallback_triggered: bool
    skill_id: str = ""
    skill_similarity: float = 0.0
    verifier_confidence: float = 0.0
    compact_tokens: int = 0
    active_roles: List[str] = field(default_factory=list)
    latency_s: float = 0.0
    trace: Optional[ExecutionTrace] = None
    verifier_samples: List[VerifierSample] = field(default_factory=list)
    log_prob: Optional[torch.Tensor] = None
    entropy: Optional[torch.Tensor] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "benchmark": self.benchmark,
            "domain": self.domain,
            "subject": self.subject,
            "correct": self.correct,
            "eval_info": self.eval_info,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_calls": self.llm_calls,
            "explicit_hyperedges": self.explicit_hyperedges,
            "skill_invoked": self.skill_invoked,
            "skill_accepted": self.skill_accepted,
            "fallback_triggered": self.fallback_triggered,
            "skill_id": self.skill_id,
            "skill_similarity": round(self.skill_similarity, 4),
            "verifier_confidence": round(self.verifier_confidence, 4),
            "compact_tokens": self.compact_tokens,
            "active_roles": self.active_roles,
            "latency_s": round(self.latency_s, 3),
        }


class HyperMASPolicy(nn.Module):


    def __init__(self, cfg: HyperMASConfig) -> None:
        super().__init__()
        dim = cfg.embedding.dim
        hg = cfg.hypergraph
        self.selector = RoleMixtureSelector(
            embed_dim=dim,
            hidden_dim=hg.selector_hidden_dim,
            pos_dim=hg.selector_pos_dim,
            num_proposers=hg.num_proposers,
            num_models=len(ALL_MODEL_NAMES),
            temperature=hg.selector_temperature,
            use_bilinear=hg.use_bilinear_selector,
        )
        self.hypergraph = HyperedgeBuilder(
            embed_dim=dim,
            node_dim=hg.node_hidden_dim,
            hidden_dim=hg.aff_hidden_dim,
            use_group_attention=hg.use_group_attention,
        )
        self.verifier = CalibratedSkillVerifier(
            embed_dim=dim,
            hidden_dim=cfg.inference.verifier_hidden_dim,
            use_intrinsic_signals=cfg.inference.use_intrinsic_signals,
        )

    def policy_parameters(self):
        yield from self.selector.parameters()
        yield from self.hypergraph.parameters()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "verifier_trained": self.verifier.trained,
            },
            p,
        )

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        self.load_state_dict(ckpt["state_dict"])
        self.verifier.trained = bool(ckpt.get("verifier_trained", True))
        self.eval()


class HyperMASExecutor:


    def __init__(
        self,
        cfg: HyperMASConfig,
        llm: AsyncDeepSeekClient,
        encoder: FrozenSentenceEncoder,
        policy: HyperMASPolicy,
        disable_role_mixture: bool = False,
        fixed_model_name: str = "flash-low",
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.encoder = encoder
        self.policy = policy
        self.device = torch.device(cfg.device)
        self.disable_role_mixture = disable_role_mixture
        self.fixed_model_name = fixed_model_name


        self.model_embs = self.encoder.encode_batch(
            [p.profile_text for p in MODEL_POOL]
        ).to(self.device)

    @staticmethod
    def _format_embed_query(item: BenchmarkItem) -> str:
        if item.domain == "code":
            return f"Implement Python function:\n{item.query}"
        if item.domain == "knowledge":
            return f"Multiple choice knowledge question:\n{item.query}"
        return item.query

    def _encode_query_roles(
        self, item: BenchmarkItem, roles: Sequence[RoleSpec]
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        q_text = self._format_embed_query(item)
        texts = [q_text] + [f"Query: {q_text}\nRole ({r.name}): {r.description}" for r in roles]
        embs = self.encoder.encode_batch(texts).to(self.device)
        return embs[0], embs[1:]

    async def _run_role_node(
        self,
        role: RoleSpec,
        item: BenchmarkItem,
        proposer_models: Sequence[str],
        synthesizer_model: str,
        seed_prefix: str,
    ) -> Tuple[str, int, int, int, int]:

        p_models = list(proposer_models) or [synthesizer_model]


        prop_tasks = [
            self.llm.generate(
                messages=build_proposer_messages(role, item, idx),
                profile_name=m_name,
                seed_tag=f"{seed_prefix}_{role.name}_p{idx}",
            )
            for idx, m_name in enumerate(p_models)
        ]
        prop_resps: List[LLMResponse] = await asyncio.gather(*prop_tasks)

        pt = sum(r.prompt_tokens for r in prop_resps)
        ct = sum(r.completion_tokens for r in prop_resps)
        tt = sum(r.total_tokens for r in prop_resps)
        calls = len(prop_resps)


        proposals = [
            maybe_augment_with_sandbox(role, item, r.content, enabled=self.cfg.hypergraph.use_tool_sandbox)
            for r in prop_resps
        ]


        if len(proposals) > 1 or p_models[0] != synthesizer_model:
            synth_resp = await self.llm.generate(
                messages=build_node_synthesizer_messages(role, item, proposals),
                profile_name=synthesizer_model,
                seed_tag=f"{seed_prefix}_{role.name}_synth",
            )
            pt += synth_resp.prompt_tokens
            ct += synth_resp.completion_tokens
            tt += synth_resp.total_tokens
            calls += 1
            node_out = synth_resp.content
        else:
            node_out = proposals[0]

        return node_out, pt, ct, tt, calls

    async def execute_explicit_hypergraph(
        self,
        item: BenchmarkItem,
        sample_policy: bool = False,
        top_k_override: Optional[int] = None,
        seed_prefix: str = "exp",
    ) -> QueryResult:

        t0 = time.perf_counter()
        roles = get_roles_for_domain(item.domain)
        role_by_name = {r.name: r for r in roles}
        q_emb, h_qr = self._encode_query_roles(item, roles)

        assignments, sel_lp, sel_ent = self.policy.selector(
            role_names=[r.name for r in roles],
            h_qr_list=h_qr,
            model_embs=self.model_embs,
            sample=sample_policy,
            min_active_roles=max(2, min(3, len(roles))),
            disable_role_mixture=self.disable_role_mixture,
            fixed_model_name=self.fixed_model_name,
        )
        active = [a for a in assignments if a.active]
        active_indices = [a.role_index for a in active]
        active_h_qr = h_qr[active_indices]


        active_mean_mod = torch.stack(
            [self.model_embs[a.active_model_indices].mean(dim=0) for a in active],
            dim=0,
        )

        top_k = self.cfg.hypergraph.top_k if top_k_override is None else top_k_override
        hyperedges, edge_lp, edge_ent, _ = self.policy.hypergraph(
            q_emb=q_emb,
            active_assignments=active,
            active_h_qr=active_h_qr,
            active_mean_model_embs=active_mean_mod,
            top_k=top_k,
            sample=sample_policy,
        )


        node_tasks = [
            self._run_role_node(
                role=role_by_name[a.role_name],
                item=item,
                proposer_models=a.proposer_models,
                synthesizer_model=a.synthesizer_model,
                seed_prefix=f"{seed_prefix}_{item.item_id}",
            )
            for a in active
        ]
        node_results = await asyncio.gather(*node_tasks)

        node_outputs: Dict[str, str] = {}
        pt = ct = tt = calls = 0
        for a, (out, n_pt, n_ct, n_tt, n_calls) in zip(active, node_results):
            node_outputs[a.role_name] = out
            pt += n_pt
            ct += n_ct
            tt += n_tt
            calls += n_calls


        edge_tasks = []
        for e in hyperedges:
            members = {rname: node_outputs[rname] for rname in e.member_roles if rname in node_outputs}
            agg_model = self.fixed_model_name if self.disable_role_mixture else e.aggregator_model
            edge_tasks.append(
                self.llm.generate(
                    messages=build_hyperedge_prompt(item, members, e.edge_id),
                    profile_name=agg_model,
                    seed_tag=f"{seed_prefix}_{item.item_id}_e{e.edge_id}",
                )
            )
        edge_resps: List[LLMResponse] = await asyncio.gather(*edge_tasks) if edge_tasks else []
        edge_outputs = [r.content for r in edge_resps]
        pt += sum(r.prompt_tokens for r in edge_resps)
        ct += sum(r.completion_tokens for r in edge_resps)
        tt += sum(r.total_tokens for r in edge_resps)
        calls += len(edge_resps)


        fin_model = self.fixed_model_name if self.disable_role_mixture else "flash-high"
        if edge_outputs:
            fin_resp = await self.llm.generate(
                messages=build_final_synthesizer_prompt(item, [], edge_outputs),
                profile_name=fin_model,
                seed_tag=f"{seed_prefix}_{item.item_id}_fin",
            )
            pt += fin_resp.prompt_tokens
            ct += fin_resp.completion_tokens
            tt += fin_resp.total_tokens
            calls += 1
            final_text = fin_resp.content
        else:
            final_text = next(iter(node_outputs.values()), "")

        correct, parsed, info = evaluate_answer(item, final_text)
        role_models_map = {a.role_name: (list(a.proposer_models), a.synthesizer_model) for a in active}

        trace = ExecutionTrace(
            item_id=item.item_id,
            domain=item.domain,
            subject=item.subject,
            query=item.query,
            q_emb=q_emb.detach().cpu(),
            active_roles=[a.role_name for a in active],
            role_models=role_models_map,
            hyperedges=[list(e.member_roles) for e in hyperedges],
            node_outputs=node_outputs,
            hyperedge_outputs=edge_outputs,
            final_answer_text=final_text,
            correct=correct,
            total_tokens=tt,
            from_fallback=False,
        )

        return QueryResult(
            item_id=item.item_id,
            benchmark=item.benchmark,
            domain=item.domain,
            subject=item.subject,
            correct=correct,
            parsed_answer=parsed,
            eval_info=info,
            final_text=final_text,
            total_tokens=tt,
            prompt_tokens=pt,
            completion_tokens=ct,
            llm_calls=calls,
            explicit_hyperedges=len(hyperedges),
            skill_invoked=False,
            skill_accepted=False,
            fallback_triggered=False,
            active_roles=[a.role_name for a in active],
            latency_s=time.perf_counter() - t0,
            trace=trace,
            log_prob=sel_lp + edge_lp,
            entropy=0.5 * (sel_ent + edge_ent),
        )

    async def _expand_schema_explicitly(
        self,
        item: BenchmarkItem,
        schema: SubHypergraphSchema,
        q_emb: torch.Tensor,
        seed_prefix: str,
    ) -> Tuple[List[str], ExecutionTrace, int, int, int, int]:

        roles = get_roles_for_domain(item.domain)
        role_by_name = {r.name: r for r in roles}
        schema_roles = [r for r in schema.roles if r in role_by_name]
        if len(schema_roles) < 2:
            schema_roles = [r.name for r in roles[:3]]


        node_tasks = []
        role_models_used: Dict[str, Tuple[List[str], str]] = {}
        for rname in schema_roles:
            p_mods, s_mod = schema.role_models.get(rname, (["flash-low"], "flash-low"))
            if self.disable_role_mixture:
                p_mods, s_mod = [self.fixed_model_name], self.fixed_model_name
            role_models_used[rname] = (list(p_mods), s_mod)
            node_tasks.append(
                self._run_role_node(
                    role=role_by_name[rname],
                    item=item,
                    proposer_models=p_mods,
                    synthesizer_model=s_mod,
                    seed_prefix=f"{seed_prefix}_fb_{item.item_id}",
                )
            )

        node_results = await asyncio.gather(*node_tasks)
        node_outputs: Dict[str, str] = {}
        pt = ct = tt = calls = 0
        for rname, (out, n_pt, n_ct, n_tt, n_calls) in zip(schema_roles, node_results):
            node_outputs[rname] = out
            pt += n_pt
            ct += n_ct
            tt += n_tt
            calls += n_calls

        edges = [e for e in schema.hyperedges if len([r for r in e if r in node_outputs]) >= 2]
        if not edges:
            edges = [list(schema_roles)]

        edge_tasks = []
        agg_mod = self.fixed_model_name if self.disable_role_mixture else "flash-low"
        for idx, e in enumerate(edges):
            members = {rname: node_outputs[rname] for rname in e if rname in node_outputs}
            edge_tasks.append(
                self.llm.generate(
                    messages=build_hyperedge_prompt(item, members, idx),
                    profile_name=agg_mod,
                    seed_tag=f"{seed_prefix}_fb_{item.item_id}_e{idx}",
                )
            )
        edge_resps: List[LLMResponse] = await asyncio.gather(*edge_tasks)
        edge_outputs = [r.content for r in edge_resps]
        pt += sum(r.prompt_tokens for r in edge_resps)
        ct += sum(r.completion_tokens for r in edge_resps)
        tt += sum(r.total_tokens for r in edge_resps)
        calls += len(edge_resps)

        trace = ExecutionTrace(
            item_id=item.item_id,
            domain=item.domain,
            subject=item.subject,
            query=item.query,
            q_emb=q_emb.detach().cpu(),
            active_roles=schema_roles,
            role_models=role_models_used,
            hyperedges=edges,
            node_outputs=node_outputs,
            hyperedge_outputs=edge_outputs,
            final_answer_text=edge_outputs[-1] if edge_outputs else "",
            correct=0,
            total_tokens=tt,
            from_fallback=True,
        )
        return edge_outputs, trace, pt, ct, tt, calls

    async def execute_skill_guided(
        self,
        item: BenchmarkItem,
        bank: SkillBank,
        sample_policy: bool = False,
        enable_skills: bool = True,
        enable_verifier: bool = True,
        tau_a_override: Optional[float] = None,
        tau_b_override: Optional[float] = None,
        top_k_override: Optional[int] = None,
        random_acceptor_rate: Optional[float] = None,
        rng: Optional[random.Random] = None,
        seed_prefix: str = "eval",
    ) -> QueryResult:

        if not enable_skills or not bank.active_skills:
            return await self.execute_explicit_hypergraph(
                item,
                sample_policy=sample_policy,
                top_k_override=top_k_override,
                seed_prefix=seed_prefix,
            )

        t0 = time.perf_counter()
        q_emb = self.encoder.encode(self._format_embed_query(item)).to(self.device)
        tau_a = self.cfg.inference.tau_a if tau_a_override is None else tau_a_override
        tau_b = self.cfg.inference.tau_b if tau_b_override is None else tau_b_override

        retrieved = bank.retrieve(
            q_emb=q_emb,
            tau_a=tau_a,
            max_skills=self.cfg.hypergraph.max_skills_per_query,
            domain=item.domain,
        )
        if not retrieved:

            return await self.execute_explicit_hypergraph(
                item,
                sample_policy=sample_policy,
                top_k_override=top_k_override,
                seed_prefix=seed_prefix,
            )

        accepted_outputs: List[str] = []
        fallback_edge_outputs: List[str] = []
        verifier_samples: List[VerifierSample] = []
        fallback_trace: Optional[ExecutionTrace] = None

        pt = ct = tt = calls = 0
        compact_tokens_total = 0
        explicit_edges_total = 0
        fell_back_any = False
        accepted_any = False

        primary_skill, primary_sim = retrieved[0]
        primary_conf = 0.0

        for idx, (skill, sim) in enumerate(retrieved):
            exec_model = self.fixed_model_name if self.disable_role_mixture else skill.executor_model
            compact_resp = await self.llm.generate(
                messages=build_compact_skill_messages(skill.template, item),
                profile_name=exec_model,
                max_tokens=2400 if item.domain == "code" else None,
                seed_tag=f"{seed_prefix}_{item.item_id}_sk_{skill.skill_id}",
            )
            pt += compact_resp.prompt_tokens
            ct += compact_resp.completion_tokens
            tt += compact_resp.total_tokens
            compact_tokens_total += compact_resp.total_tokens
            calls += 1

            out_emb = self.encoder.encode(compact_resp.content[:1200]).to(self.device)
            intrinsic = extract_intrinsic_signals(
                item,
                compact_resp.content,
                finish_reason=compact_resp.finish_reason,
                use_sandbox=self.cfg.hypergraph.use_tool_sandbox,
            )


            sk_correct, _, _ = evaluate_answer(item, compact_resp.content)
            verifier_samples.append(
                VerifierSample(
                    q_emb=q_emb.detach().cpu(),
                    out_emb=out_emb.detach().cpu(),
                    skill_emb=skill.embedding.detach().cpu(),
                    u_bar=skill.mean_utility,
                    c_bar_k=skill.mean_compact_cost_k,
                    alpha_sim=sim,
                    intrinsic=intrinsic,
                    label=float(sk_correct),
                )
            )


            if random_acceptor_rate is not None:
                r_draw = (rng.random() if rng else random.random())
                conf = 1.0 - r_draw
                accept = r_draw < random_acceptor_rate
            elif not enable_verifier:
                conf = 1.0
                accept = True
            else:
                conf = self.policy.verifier.predict_confidence(
                    q_emb=q_emb,
                    out_emb=out_emb,
                    skill_emb=skill.embedding.to(self.device),
                    u_bar=skill.mean_utility,
                    c_bar_k=skill.mean_compact_cost_k,
                    alpha_sim=sim,
                    intrinsic=intrinsic,
                )
                accept = conf > tau_b

            if idx == 0:
                primary_conf = conf

            if accept:
                accepted_outputs.append(compact_resp.content)
                accepted_any = True
            else:
                fell_back_any = True

                fb_edges, fb_tr, f_pt, f_ct, f_tt, f_calls = await self._expand_schema_explicitly(
                    item=item,
                    schema=skill.schema,
                    q_emb=q_emb,
                    seed_prefix=seed_prefix,
                )
                fallback_edge_outputs.extend(fb_edges)
                explicit_edges_total += len(fb_edges)
                pt += f_pt
                ct += f_ct
                tt += f_tt
                calls += f_calls
                fallback_trace = fb_tr


        if len(accepted_outputs) == 1 and not fallback_edge_outputs:

            final_text = accepted_outputs[0]
        else:
            fin_model = self.fixed_model_name if self.disable_role_mixture else "flash-high"
            fin_resp = await self.llm.generate(
                messages=build_final_synthesizer_prompt(item, accepted_outputs, fallback_edge_outputs),
                profile_name=fin_model,
                seed_tag=f"{seed_prefix}_{item.item_id}_skfin",
            )
            pt += fin_resp.prompt_tokens
            ct += fin_resp.completion_tokens
            tt += fin_resp.total_tokens
            calls += 1
            final_text = fin_resp.content

        correct, parsed, info = evaluate_answer(item, final_text)
        if fallback_trace is not None:
            fallback_trace.final_answer_text = final_text
            fallback_trace.correct = correct
            fallback_trace.total_tokens = tt

        return QueryResult(
            item_id=item.item_id,
            benchmark=item.benchmark,
            domain=item.domain,
            subject=item.subject,
            correct=correct,
            parsed_answer=parsed,
            eval_info=info,
            final_text=final_text,
            total_tokens=tt,
            prompt_tokens=pt,
            completion_tokens=ct,
            llm_calls=calls,
            explicit_hyperedges=explicit_edges_total,
            skill_invoked=True,
            skill_accepted=accepted_any and not fell_back_any,
            fallback_triggered=fell_back_any,
            skill_id=primary_skill.skill_id,
            skill_similarity=primary_sim,
            verifier_confidence=primary_conf,
            compact_tokens=compact_tokens_total,
            active_roles=list(primary_skill.schema.roles),
            latency_s=time.perf_counter() - t0,
            trace=fallback_trace,
            verifier_samples=verifier_samples,
        )
