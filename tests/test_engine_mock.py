from __future__ import annotations

import asyncio
import re

from hypermas.config import HyperMASConfig
from hypermas.datasets.loaders import BenchmarkItem
from hypermas.embeddings import FrozenSentenceEncoder
from baselines.methods import run_baseline_benchmark
from hypermas.engine.executor import HyperMASExecutor
from hypermas.engine.trainer import HyperMASTrainer
from hypermas.llm.client import LLMResponse, TokenStats


class DeterministicMockLLM:


    def __init__(self) -> None:
        self.stats = TokenStats()

    async def generate(self, messages, profile_name="flash-low", **kwargs):
        user_txt = messages[-1]["content"]
        sys_txt = messages[0]["content"]
        if "reusable <=200-word" in sys_txt.lower():
            resp = LLMResponse(
                content="Solve step by step, verify via back-substitution, and output [Derivation], [Independent check], [Final answer].",
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
            )
            self.stats.record(resp)
            return resp


        m = re.search(r"Compute\s+(\d+)\s*\+\s*(\d+)", user_txt)
        ans = int(m.group(1)) + int(m.group(2)) if m else 0

        if "HARD" in user_txt and "distilled HyperMAS collaborative skill" in sys_txt:
            content = f"[Derivation]\nEstimate {ans + 7}\n[Independent check]\nRe-check gives {ans}, derivations disagree!\n[Final answer]\n{ans + 7}"
        else:
            content = f"[Derivation]\nSum is {ans}\n[Independent check]\nCheck confirms {ans}\n[Final answer]\n{ans}"

        tok = 160 if profile_name == "flash-fast" else (240 if profile_name == "flash-low" else 360)
        resp = LLMResponse(
            content=content,
            prompt_tokens=tok // 2,
            completion_tokens=tok // 2,
            total_tokens=tok,
            finish_reason="stop",
            profile_name=profile_name,
        )
        self.stats.record(resp)
        return resp


def test_full_phase1_phase2_and_fallback_pipeline():
    cfg = HyperMASConfig()
    cfg.embedding.model_path = "hash"
    cfg.embedding.dim = 64
    cfg.distillation.min_occurrences = 2
    cfg.distillation.tau_d = 0.2
    cfg.distillation.trigger_every = 4
    cfg.inference.tau_a = 0.3
    cfg.inference.tau_b = 0.6

    enc = FrozenSentenceEncoder(model_path="hash", dim=64)
    llm = DeterministicMockLLM()

    train_items = [
        BenchmarkItem(f"tr_{i}", "gsm8k", "math", f"Compute {i + 2} + {i + 3}", float(2 * i + 5), "numeric")
        for i in range(16)
    ]

    train_items[10] = BenchmarkItem("tr_h1", "gsm8k", "math", "HARD Compute 10 + 15", 25.0, "numeric")
    train_items[13] = BenchmarkItem("tr_h2", "gsm8k", "math", "HARD Compute 20 + 25", 45.0, "numeric")
    val_items = [
        BenchmarkItem(f"va_{i}", "gsm8k", "math", f"Compute {i + 10} + {i + 1}", float(2 * i + 11), "numeric")
        for i in range(6)
    ]

    trainer = HyperMASTrainer(cfg, llm, enc)
    summary = asyncio.run(
        trainer.train_domain(
            "math", train_items, val_items, batch_size=4, phase1_override=8, phase2_override=8, verbose=False
        )
    )
    assert summary.phase1_queries == 8
    assert summary.phase2_queries == 8
    assert len(trainer.bank.active_skills) >= 1
    assert len(summary.evolution_curve) >= 2


    ex = HyperMASExecutor(cfg, llm, enc, trainer.policy)
    easy_q = BenchmarkItem("te_easy", "gsm8k", "math", "Compute 7 + 8", 15.0, "numeric")
    hard_q = BenchmarkItem("te_hard", "gsm8k", "math", "HARD Compute 7 + 8", 15.0, "numeric")

    res_easy = asyncio.run(ex.execute_skill_guided(easy_q, trainer.bank))
    res_hard = asyncio.run(ex.execute_skill_guided(hard_q, trainer.bank))
    res_noskill = asyncio.run(ex.execute_skill_guided(easy_q, trainer.bank, enable_skills=False))

    assert res_easy.correct == 1
    assert res_easy.skill_invoked is True
    assert res_easy.total_tokens < res_noskill.total_tokens
    assert res_easy.explicit_hyperedges < res_noskill.explicit_hyperedges


    assert res_hard.fallback_triggered is True
    assert res_hard.correct == 1


    arg_res = asyncio.run(run_baseline_benchmark("arg_designer", [easy_q, hard_q], llm, enc, batch_size=2))
    assert arg_res["accuracy"] == 100.0
    assert arg_res["avg_tokens"] > res_easy.total_tokens
