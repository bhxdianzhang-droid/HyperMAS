from __future__ import annotations

import asyncio

import torch

from hypermas.config import DistillationConfig
from hypermas.llm.client import LLMResponse
from hypermas.skills.bank import CollaborativeSkill, SkillBank, SubHypergraphSchema, canonical_signature
from hypermas.skills.distiller import ExecutionTrace, SkillDistiller, extract_connected_subhypergraphs


class _StubLLM:
    async def generate(self, messages, profile_name="flash-fast", **kwargs):
        return LLMResponse(
            content="Step 1: Decompose equations. Step 2: Independently verify. Output [Derivation], [Independent check], [Final answer].",
            prompt_tokens=80,
            completion_tokens=25,
            total_tokens=105,
        )


def test_canonical_signature_order_invariance():
    s1 = canonical_signature(["Verifier", "Solver", "Synthesizer"], [["Verifier", "Solver"], ["Synthesizer", "Solver", "Verifier"]])
    s2 = canonical_signature(["Synthesizer", "Solver", "Verifier"], [["Solver", "Verifier", "Synthesizer"], ["Solver", "Verifier"]])
    assert s1 == s2


def test_subhypergraph_extraction_respects_smax():
    tr = ExecutionTrace(
        item_id="m1",
        domain="math",
        subject="word",
        query="What is 2 + 2?",
        q_emb=torch.ones(16),
        active_roles=["Decomposer", "Solver", "Verifier", "Synthesizer"],
        role_models={},
        hyperedges=[["Solver", "Verifier"], ["Solver", "Verifier", "Synthesizer"], ["Decomposer", "Solver", "Verifier", "Synthesizer"]],
        node_outputs={"Solver": "4", "Verifier": "4", "Synthesizer": "4"},
        hyperedge_outputs=["4", "4"],
        final_answer_text="[Final answer] 4",
        correct=1,
        total_tokens=3000,
    )
    subs = extract_connected_subhypergraphs(tr, s_max=3, hypergraph_mode=True)
    assert len(subs) >= 1
    for nodes, edges in subs:
        assert len(nodes) <= 3
        assert len(edges) >= 1


def test_distillation_and_retirement_lifecycle(tmp_path):
    cfg = DistillationConfig(min_occurrences=2, tau_d=0.4, tau_off=0.6, min_eval_before_retire=4)
    distiller = SkillDistiller(cfg=cfg, llm=_StubLLM(), s_max=3)
    bank = SkillBank()

    base_emb = torch.zeros(16)
    base_emb[0] = 1.0
    traces = [
        ExecutionTrace(
            item_id=f"t{i}",
            domain="math",
            subject="word",
            query=f"Problem {i}",
            q_emb=base_emb.clone(),
            active_roles=["Solver", "Verifier", "Synthesizer"],
            role_models={"Solver": (["flash-low"], "flash-low"), "Verifier": (["flash-low"], "flash-low"), "Synthesizer": (["flash-high"], "flash-high")},
            hyperedges=[["Solver", "Verifier"], ["Solver", "Verifier", "Synthesizer"]],
            node_outputs={"Solver": "ok", "Verifier": "ok", "Synthesizer": "ok"},
            hyperedge_outputs=["ok", "ok"],
            final_answer_text="[Final answer] 42",
            correct=1,
            total_tokens=2400,
        )
        for i in range(4)
    ]

    added = asyncio.run(distiller.distill_from_buffer(traces, bank, domain="math"))
    assert len(added) >= 1
    assert len(bank.active_skills) >= 1


    hits = bank.retrieve(base_emb, tau_a=0.55, max_skills=1, domain="math")
    assert len(hits) == 1
    sk, sim = hits[0]
    assert sim > 0.99


    save_p = tmp_path / "bank.json"
    bank.save(save_p)
    reloaded = SkillBank.load(save_p)
    assert len(reloaded.active_skills) == len(bank.active_skills)


    for _ in range(5):
        sk.record_outcome(correct=0, compact_tokens=800, fell_back=False)
    retired = bank.retire_underperforming(tau_off=0.6, min_evals=4)
    assert sk.skill_id in retired
    assert bank.deactivated_count == 1


    re_added = asyncio.run(distiller.distill_from_buffer(traces, bank, domain="math"))
    assert len(re_added) >= 1
    assert bank.redistilled_count >= 1
