from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from hypermas.config import HyperMASConfig
from hypermas.datasets.loaders import BenchmarkItem, DatasetHub
from hypermas.embeddings import FrozenSentenceEncoder
from baselines.methods import run_baseline_benchmark
from hypermas.engine.executor import HyperMASExecutor, HyperMASPolicy, QueryResult
from hypermas.engine.trainer import HyperMASTrainer
from hypermas.llm.client import AsyncDeepSeekClient
from hypermas.skills.bank import SkillBank


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, seed: int = 42) -> List[float]:

    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_query_results(
    benchmark: str,
    results: Sequence[QueryResult],
    wall_s: float,
    baseline_tokens: Optional[float] = None,
) -> Dict[str, Any]:
    n = max(1, len(results))
    correct_arr = [float(r.correct) for r in results]
    acc = 100.0 * sum(correct_arr) / n
    tok_arr = [float(r.total_tokens) for r in results]
    avg_tok = sum(tok_arr) / n
    edge_arr = [float(r.explicit_hyperedges) for r in results]
    avg_edges = sum(edge_arr) / n
    inv_results = [r for r in results if r.skill_invoked]
    inv_rate = len(inv_results) / n
    fb_rate_given_inv = (
        100.0 * sum(1 for r in inv_results if r.fallback_triggered) / len(inv_results)
        if inv_results
        else 0.0
    )
    fb_rate_all = 100.0 * sum(1 for r in results if r.fallback_triggered) / n
    accepted_results = [r for r in results if r.skill_accepted]
    skill_succ = (
        100.0 * sum(r.correct for r in accepted_results) / len(accepted_results)
        if accepted_results
        else (100.0 * sum(r.correct for r in inv_results) / len(inv_results) if inv_results else 0.0)
    )
    compact_toks = [r.compact_tokens for r in accepted_results if r.compact_tokens > 0]
    avg_compact_k = (sum(compact_toks) / len(compact_toks) / 1000.0) if compact_toks else 0.0
    tok_red = (
        100.0 * (1.0 - avg_tok / baseline_tokens)
        if (baseline_tokens and baseline_tokens > 0)
        else 0.0
    )
    return {
        "benchmark": benchmark,
        "n": len(results),
        "correct": int(sum(r.correct for r in results)),
        "accuracy": round(acc, 2),
        "accuracy_ci95": [round(100.0 * x, 2) for x in bootstrap_ci(correct_arr)],
        "avg_tokens": round(avg_tok, 1),
        "avg_tokens_k": round(avg_tok / 1000.0, 2),
        "avg_compact_k": round(avg_compact_k, 2),
        "token_reduction_pct": round(tok_red, 1),
        "avg_calls": round(sum(r.llm_calls for r in results) / n, 2),
        "avg_explicit_edges": round(avg_edges, 2),
        "edges_ci95": bootstrap_ci(edge_arr),
        "skill_invocation_rate": round(inv_rate, 3),
        "fallback_rate_given_inv": round(fb_rate_given_inv, 1),
        "fallback_rate_all": round(fb_rate_all, 1),
        "skill_success_rate": round(skill_succ, 1),
        "wall_seconds": round(wall_s, 2),
    }


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


async def eval_hypermas_set(
    executor: HyperMASExecutor,
    bank: SkillBank,
    items: Sequence[BenchmarkItem],
    batch_size: int = 24,
    enable_skills: bool = True,
    enable_verifier: bool = True,
    tau_a_override: Optional[float] = None,
    tau_b_override: Optional[float] = None,
    top_k_override: Optional[int] = None,
    random_acceptor_rate: Optional[float] = None,
    seed_prefix: str = "eval",
    verbose_tag: str = "",
) -> Tuple[List[QueryResult], float]:
    t0 = time.perf_counter()
    results: List[QueryResult] = []
    rng = random.Random(executor.cfg.seed)
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        res = await asyncio.gather(
            *[
                executor.execute_skill_guided(
                    it,
                    bank=bank,
                    sample_policy=False,
                    enable_skills=enable_skills,
                    enable_verifier=enable_verifier,
                    tau_a_override=tau_a_override,
                    tau_b_override=tau_b_override,
                    top_k_override=top_k_override,
                    random_acceptor_rate=random_acceptor_rate,
                    rng=rng,
                    seed_prefix=seed_prefix,
                )
                for it in batch
            ]
        )
        results.extend(res)
        if verbose_tag and (len(results) % max(batch_size * 4, 96) == 0 or len(results) == len(items)):
            cur_acc = 100.0 * sum(r.correct for r in results) / len(results)
            cur_tok = sum(r.total_tokens for r in results) / len(results)
            print(
                f"  [{verbose_tag}] {len(results)}/{len(items)} acc={cur_acc:.2f}% avg_tok={cur_tok:.0f}",
                flush=True,
            )
    return results, time.perf_counter() - t0


async def run_suite(args: argparse.Namespace) -> None:
    cfg = HyperMASConfig.from_yaml(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    out_dir = Path(args.output or cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(cfg.seed)

    hub = DatasetHub(cfg.data_dir, seed=cfg.seed)
    encoder = FrozenSentenceEncoder(
        cfg.embedding.model_path, dim=cfg.embedding.dim, device=cfg.embedding.device
    )


    scale = args.scale
    if scale == "smoke":
        bench_items = {
            "mmlu": hub.load_mmlu_test(limit=30),
            "gsm8k": hub.load_gsm8k_test(limit=30),
            "multiarith": hub.load_multiarith(limit=30),
            "svamp": hub.load_svamp(limit=30),
            "aqua": hub.load_aqua(limit=30),
            "humaneval": hub.load_humaneval_test(limit=24),
        }
        mbpp_ood = hub.load_mbpp_ood_test(limit=24)
        p1_map = {"math": 24, "code": 20, "knowledge": 24}
        p2_map = {"math": 24, "code": 20, "knowledge": 24}
        val_map = {"math": 16, "code": 14, "knowledge": 16}
        ablation_cap = 24
        sens_cap = 20
    else:
        mmlu_lim = cfg.evaluation.mmlu_limit if scale == "standard" else 0
        bench_items = {
            "mmlu": hub.load_mmlu_test(limit=mmlu_lim),
            "gsm8k": hub.load_gsm8k_test(limit=cfg.evaluation.gsm8k_limit),
            "multiarith": hub.load_multiarith(limit=cfg.evaluation.multiarith_limit),
            "svamp": hub.load_svamp(limit=cfg.evaluation.svamp_limit),
            "aqua": hub.load_aqua(limit=cfg.evaluation.aqua_limit),
            "humaneval": hub.load_humaneval_test(limit=cfg.evaluation.humaneval_limit),
        }
        mbpp_ood = hub.load_mbpp_ood_test(limit=cfg.evaluation.mbpp_ood_limit)
        p1_map = dict(cfg.training.phase1_steps)
        p2_map = dict(cfg.training.phase2_steps)
        val_map = dict(cfg.training.val_size)
        ablation_cap = 160
        sens_cap = 120

    print("=== HyperMAS Benchmark Suite ===", flush=True)
    print("Benchmark sizes:", {k: len(v) for k, v in bench_items.items()}, "mbpp_ood:", len(mbpp_ood), flush=True)

    async with AsyncDeepSeekClient(cfg.llm) as llm:


        train_summaries: Dict[str, Dict[str, Any]] = {}
        policies: Dict[str, HyperMASPolicy] = {}
        banks: Dict[str, SkillBank] = {}

        for domain in ("math", "code", "knowledge"):
            ckpt_dir = out_dir / "checkpoints" / domain
            sum_path = ckpt_dir / "train_summary.json"
            pol_path = ckpt_dir / "policy.pt"
            bnk_path = ckpt_dir / "skill_bank.json"

            if sum_path.exists() and pol_path.exists() and bnk_path.exists() and not args.force_retrain:
                print(f"[Stage A] Loading cached {domain} checkpoint from {ckpt_dir}", flush=True)
                pol = HyperMASPolicy(cfg)
                pol.load(pol_path, map_location=cfg.device)
                bnk = SkillBank.load(bnk_path)
                train_summaries[domain] = json.loads(sum_path.read_text(encoding="utf-8"))
                policies[domain] = pol
                banks[domain] = bnk
                continue

            print(f"\n[Stage A] Training HyperMAS domain={domain} ...", flush=True)
            n_tr = p1_map[domain] + p2_map[domain]
            if domain == "math":
                tr_items, va_items = hub.load_math_train_val(n_train=n_tr, n_val=val_map[domain])
            elif domain == "code":
                tr_items, va_items = hub.load_code_train_val(n_train=n_tr, n_val=val_map[domain])
            else:
                tr_items, va_items = hub.load_mmlu_train_val(n_train=n_tr, n_val=val_map[domain])

            trainer = HyperMASTrainer(cfg, llm, encoder)
            summ = await trainer.train_domain(
                domain=domain,
                train_items=tr_items,
                val_items=va_items,
                batch_size=args.train_batch_size,
                phase1_override=p1_map[domain],
                phase2_override=p2_map[domain],
            )
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            trainer.policy.save(pol_path)
            trainer.bank.save(bnk_path)
            _atomic_write_json(sum_path, summ.to_dict())
            train_summaries[domain] = summ.to_dict()
            policies[domain] = trainer.policy
            banks[domain] = trainer.bank

        _atomic_write_json(out_dir / "training_summaries.json", train_summaries)


        base_methods = [
            "vanilla",
            "cot",
            "sc_cot",
            "chain",
            "complete_graph",
            "g_designer",
            "arg_designer",
            "skillrl_single",
        ]
        baseline_results: Dict[str, Dict[str, Any]] = {}
        base_dir = out_dir / "baselines"
        base_dir.mkdir(parents=True, exist_ok=True)

        for method in base_methods:
            baseline_results[method] = {}
            for bname, items in bench_items.items():
                out_f = base_dir / f"{method}_{bname}.json"
                if out_f.exists():
                    baseline_results[method][bname] = json.loads(out_f.read_text(encoding="utf-8"))
                    continue
                print(f"[Stage B] Baseline={method:14s} Benchmark={bname:10s} (n={len(items)})", flush=True)
                res = await run_baseline_benchmark(
                    method, items, llm, encoder, batch_size=args.eval_batch_size
                )
                res_compact = {k: v for k, v in res.items() if k != "records"}
                _atomic_write_json(out_f, res_compact)
                _atomic_write_json(base_dir / f"{method}_{bname}_records.json", res["records"])
                baseline_results[method][bname] = res_compact
                print(
                    f"  -> acc={res_compact['accuracy']:.2f}% avg_tok={res_compact['avg_tokens']:.0f} ({res_compact['wall_seconds']}s)",
                    flush=True,
                )


        arg_mbpp_f = base_dir / "arg_designer_mbpp_ood.json"
        if arg_mbpp_f.exists():
            arg_mbpp = json.loads(arg_mbpp_f.read_text(encoding="utf-8"))
        else:
            print(f"[Stage B] Baseline=arg_designer   Benchmark=mbpp_ood   (n={len(mbpp_ood)})", flush=True)
            res = await run_baseline_benchmark(
                "arg_designer", mbpp_ood, llm, encoder, batch_size=args.eval_batch_size
            )
            arg_mbpp = {k: v for k, v in res.items() if k != "records"}
            _atomic_write_json(arg_mbpp_f, arg_mbpp)
        baseline_results["arg_designer"]["mbpp_ood"] = arg_mbpp
        _atomic_write_json(out_dir / "baselines_summary.json", baseline_results)


        hm_dir = out_dir / "hypermas_eval"
        hm_dir.mkdir(parents=True, exist_ok=True)
        hypermas_results: Dict[str, Any] = {}

        for bname, items in bench_items.items():
            out_f = hm_dir / f"hypermas_{bname}.json"
            if out_f.exists():
                hypermas_results[bname] = json.loads(out_f.read_text(encoding="utf-8"))
                continue
            dom = items[0].domain
            executor = HyperMASExecutor(cfg, llm, encoder, policies[dom])
            print(f"[Stage C] HyperMAS (Full) Benchmark={bname:10s} (n={len(items)})", flush=True)
            q_res, wall_s = await eval_hypermas_set(
                executor,
                banks[dom],
                items,
                batch_size=args.eval_batch_size,
                enable_skills=True,
                enable_verifier=True,
                seed_prefix=f"main_{bname}",
                verbose_tag=f"HyperMAS-{bname}",
            )
            arg_tok = baseline_results.get("arg_designer", {}).get(bname, {}).get("avg_tokens")
            summ = summarize_query_results(bname, q_res, wall_s, baseline_tokens=arg_tok)
            summ["active_skills_in_bank"] = len(banks[dom].active_skills)
            _atomic_write_json(out_f, summ)
            _atomic_write_json(
                hm_dir / f"hypermas_{bname}_records.json",
                [r.to_summary_dict() for r in q_res],
            )
            hypermas_results[bname] = summ
            print(
                f"  => {bname}: acc={summ['accuracy']:.2f}% tok={summ['avg_tokens_k']:.2f}K "
                f"(red={summ['token_reduction_pct']:.1f}%) edges={summ['avg_explicit_edges']:.2f} "
                f"inv={summ['skill_invocation_rate']:.2f} fb={summ['fallback_rate_given_inv']:.1f}%",
                flush=True,
            )


        ood_f = hm_dir / "hypermas_mbpp_ood.json"
        if ood_f.exists():
            hm_mbpp = json.loads(ood_f.read_text(encoding="utf-8"))
        else:
            print(f"[Stage C] HyperMAS Zero-Shot OOD Transfer: mbpp_ood (n={len(mbpp_ood)})", flush=True)
            executor_code = HyperMASExecutor(cfg, llm, encoder, policies["code"])
            q_res, wall_s = await eval_hypermas_set(
                executor_code,
                banks["code"],
                mbpp_ood,
                batch_size=args.eval_batch_size,
                seed_prefix="ood_mbpp",
                verbose_tag="HyperMAS-MBPP-OOD",
            )
            hm_mbpp = summarize_query_results(
                "mbpp_ood", q_res, wall_s, baseline_tokens=arg_mbpp.get("avg_tokens")
            )
            _atomic_write_json(ood_f, hm_mbpp)
        hypermas_results["mbpp_ood"] = hm_mbpp
        _atomic_write_json(out_dir / "hypermas_summary.json", hypermas_results)


        abl_path = out_dir / "ablation_summary.json"
        if abl_path.exists() and not args.force_ablations:
            ablation_data = json.loads(abl_path.read_text(encoding="utf-8"))
        else:
            print("\n[Stage D] Running Table 3 Ablations & Verifier Control ...", flush=True)
            abl_items = {
                b: (its[:ablation_cap] if len(its) > ablation_cap else its)
                for b, its in bench_items.items()
            }


            no_hg_banks: Dict[str, SkillBank] = {}
            no_cost_banks: Dict[str, SkillBank] = {}
            no_mix_executors: Dict[str, HyperMASExecutor] = {}

            for dom in ("math", "code", "knowledge"):
                n_tr = max(24, min(60, p1_map[dom]))
                if dom == "math":
                    tr_i, va_i = hub.load_math_train_val(n_train=n_tr * 2, n_val=max(16, val_map[dom] // 2))
                elif dom == "code":
                    tr_i, va_i = hub.load_code_train_val(n_train=n_tr * 2, n_val=max(14, val_map[dom] // 2))
                else:
                    tr_i, va_i = hub.load_mmlu_train_val(n_train=n_tr * 2, n_val=max(16, val_map[dom] // 2))


                tr_nohg = HyperMASTrainer(cfg, llm, encoder, hypergraph_skill=False)
                await tr_nohg.train_domain(
                    dom, tr_i, va_i, batch_size=args.train_batch_size,
                    phase1_override=n_tr, phase2_override=n_tr, verbose=False,
                )
                no_hg_banks[dom] = tr_nohg.bank


                tr_nocost = HyperMASTrainer(cfg, llm, encoder, cost_aware_distill=False)
                await tr_nocost.train_domain(
                    dom, tr_i, va_i, batch_size=args.train_batch_size,
                    phase1_override=n_tr, phase2_override=n_tr, verbose=False,
                )
                no_cost_banks[dom] = tr_nocost.bank


                no_mix_executors[dom] = HyperMASExecutor(
                    cfg, llm, encoder, policies[dom], disable_role_mixture=True, fixed_model_name="flash-low"
                )

            variant_specs = [
                ("w/o Skill Evo.", {"enable_skills": False, "enable_verifier": True}),
                ("w/o Hypergraph Skill", {"enable_skills": True, "enable_verifier": True, "bank_map": no_hg_banks}),
                ("w/o Role Mixture", {"enable_skills": True, "enable_verifier": True, "exec_map": no_mix_executors}),
                ("w/o Verifier & FB", {"enable_skills": True, "enable_verifier": False}),
                ("w/o Cost-aware Distill.", {"enable_skills": True, "enable_verifier": True, "bank_map": no_cost_banks}),
                ("HyperMAS (Full)", {"enable_skills": True, "enable_verifier": True}),
            ]

            ablation_rows: List[Dict[str, Any]] = []
            for vname, spec in variant_specs:
                per_bench: Dict[str, Any] = {}
                for bname, its in abl_items.items():
                    dom = its[0].domain
                    ex = spec.get("exec_map", {}).get(dom) or HyperMASExecutor(cfg, llm, encoder, policies[dom])
                    bk = spec.get("bank_map", {}).get(dom) or banks[dom]
                    q_res, wall_s = await eval_hypermas_set(
                        ex,
                        bk,
                        its,
                        batch_size=args.eval_batch_size,
                        enable_skills=spec["enable_skills"],
                        enable_verifier=spec["enable_verifier"],
                        seed_prefix=f"abl_{vname.replace(' ', '_')}_{bname}",
                    )
                    per_bench[bname] = summarize_query_results(bname, q_res, wall_s)

                b_vals = list(per_bench.values())
                row = {
                    "variant": vname,
                    "avg_accuracy": round(float(np.mean([x["accuracy"] for x in b_vals])), 2),
                    "avg_tokens_k": round(float(np.mean([x["avg_tokens_k"] for x in b_vals])), 2),
                    "avg_explicit_edges": round(float(np.mean([x["avg_explicit_edges"] for x in b_vals])), 2),
                    "avg_skill_success": (
                        None if not spec["enable_skills"]
                        else round(float(np.mean([x["skill_success_rate"] for x in b_vals])), 1)
                    ),
                    "avg_fallback": (
                        100.0 if not spec["enable_skills"]
                        else round(float(np.mean([x["fallback_rate_given_inv"] for x in b_vals])), 1)
                    ),
                    "per_benchmark": per_bench,
                }
                ablation_rows.append(row)
                print(
                    f"  [Ablation] {vname:24s}: avg={row['avg_accuracy']:.2f}% tok={row['avg_tokens_k']:.2f}K "
                    f"edges={row['avg_explicit_edges']:.2f} succ={row['avg_skill_success']} fb={row['avg_fallback']}%",
                    flush=True,
                )


            ver_ctrl_items = abl_items["aqua"]
            ex_math = HyperMASExecutor(cfg, llm, encoder, policies["math"])
            learned_res, w_l = await eval_hypermas_set(
                ex_math, banks["math"], ver_ctrl_items, batch_size=args.eval_batch_size, seed_prefix="vctrl_learned"
            )
            learned_sum = summarize_query_results("aqua", learned_res, w_l)
            inv_c = [r for r in learned_res if r.skill_invoked]
            accept_rate = (
                sum(1 for r in inv_c if r.skill_accepted) / len(inv_c) if inv_c else 0.7
            )
            rand_res, w_r = await eval_hypermas_set(
                ex_math,
                banks["math"],
                ver_ctrl_items,
                batch_size=args.eval_batch_size,
                random_acceptor_rate=accept_rate,
                seed_prefix="vctrl_random",
            )
            rand_sum = summarize_query_results("aqua", rand_res, w_r)

            ablation_data = {
                "table3": ablation_rows,
                "verifier_control_aqua": {
                    "accept_rate": round(100.0 * accept_rate, 1),
                    "learned_verifier": learned_sum,
                    "random_acceptor": rand_sum,
                },
            }
            _atomic_write_json(abl_path, ablation_data)


        sens_path = out_dir / "sensitivity_summary.json"
        if sens_path.exists() and not args.force_sensitivity:
            sens_data = json.loads(sens_path.read_text(encoding="utf-8"))
        else:
            print("\n[Stage E] Running Figure 3 Sensitivity Sweeps (k, tau_d, tau_a) ...", flush=True)
            sens_benches = {
                "mmlu": bench_items["mmlu"][:sens_cap],
                "humaneval": bench_items["humaneval"][:sens_cap],
                "gsm8k": bench_items["gsm8k"][:sens_cap],
            }
            sens_data = {"top_k": {}, "tau_d": {}, "tau_a": {}}


            for k_val in [1, 2, 3, 4, 5]:
                sens_data["top_k"][str(k_val)] = {}
                for bname, its in sens_benches.items():
                    dom = its[0].domain
                    ex = HyperMASExecutor(cfg, llm, encoder, policies[dom])
                    q_res, w = await eval_hypermas_set(
                        ex, banks[dom], its, batch_size=args.eval_batch_size,
                        top_k_override=k_val, seed_prefix=f"sens_k{k_val}_{bname}",
                    )
                    sens_data["top_k"][str(k_val)][bname] = summarize_query_results(bname, q_res, w)
                print(
                    f"  [Sens k={k_val}] "
                    + " ".join(f"{b}={sens_data['top_k'][str(k_val)][b]['accuracy']:.1f}%" for b in sens_benches),
                    flush=True,
                )


            for ta in [0.30, 0.45, 0.55, 0.70, 0.85]:
                sens_data["tau_a"][str(ta)] = {}
                for bname, its in sens_benches.items():
                    dom = its[0].domain
                    ex = HyperMASExecutor(cfg, llm, encoder, policies[dom])
                    q_res, w = await eval_hypermas_set(
                        ex, banks[dom], its, batch_size=args.eval_batch_size,
                        tau_a_override=ta, seed_prefix=f"sens_ta{ta}_{bname}",
                    )
                    sens_data["tau_a"][str(ta)][bname] = summarize_query_results(bname, q_res, w)
                print(
                    f"  [Sens tau_a={ta}] "
                    + " ".join(f"{b}={sens_data['tau_a'][str(ta)][b]['accuracy']:.1f}%" for b in sens_benches),
                    flush=True,
                )


            for td in [0.20, 0.35, 0.50, 0.65, 0.80]:
                sens_data["tau_d"][str(td)] = {}
                for bname, its in sens_benches.items():
                    dom = its[0].domain

                    sub_bank = SkillBank()
                    for s in banks[dom].active_skills:
                        score = s.mean_utility - cfg.distillation.lambda_d * s.mean_explicit_cost_k + cfg.distillation.mu_d * float(np.log1p(s.occurrences))

                        if score >= td * 1.45:
                            sub_bank.skills[s.skill_id] = s
                    ex = HyperMASExecutor(cfg, llm, encoder, policies[dom])
                    q_res, w = await eval_hypermas_set(
                        ex, sub_bank, its, batch_size=args.eval_batch_size,
                        seed_prefix=f"sens_td{td}_{bname}",
                    )
                    sens_data["tau_d"][str(td)][bname] = summarize_query_results(bname, q_res, w)
                print(
                    f"  [Sens tau_d={td}] "
                    + " ".join(f"{b}={sens_data['tau_d'][str(td)][b]['accuracy']:.1f}%" for b in sens_benches),
                    flush=True,
                )

            _atomic_write_json(sens_path, sens_data)

        _atomic_write_json(out_dir / "llm_token_stats.json", llm.stats.to_dict())
        print("\n=== Suite Complete! API Token Stats ===", llm.stats.to_dict(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HyperMAS benchmark, ablation, and sensitivity suite")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--output", default="results")
    parser.add_argument("--scale", choices=["smoke", "standard", "full"], default="standard")
    parser.add_argument("--train-batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=28)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-ablations", action="store_true")
    parser.add_argument("--force-sensitivity", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
