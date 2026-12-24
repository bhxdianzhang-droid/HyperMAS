from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from hypermas.plotting import (
    plot_ablation_chart,
    plot_figure1_evolution,
    plot_figure3_sensitivity,
    plot_main_comparison,
)

BENCH_ORDER = ["mmlu", "gsm8k", "multiarith", "svamp", "aqua", "humaneval"]


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_artifacts(results_dir: Path, figures_dir: Path) -> Dict[str, Any]:
    train_sum = _load(results_dir / "training_summaries.json")
    hm_sum = _load(results_dir / "hypermas_summary.json")
    base_sum = _load(results_dir / "baselines_summary.json")
    abl_sum = _load(results_dir / "ablation_summary.json")
    sens_sum = _load(results_dir / "sensitivity_summary.json")
    tok_stats = _load(results_dir / "llm_token_stats.json")

    figures_dir.mkdir(parents=True, exist_ok=True)
    if train_sum:
        plot_figure1_evolution(train_sum, figures_dir / "fig1_evolution.png")
    if hm_sum and base_sum:
        plot_main_comparison(hm_sum, base_sum, figures_dir / "fig2_main_comparison.png")
    if sens_sum:
        plot_figure3_sensitivity(sens_sum, figures_dir / "fig3_sensitivity.png")
    if abl_sum.get("table3"):
        plot_ablation_chart(abl_sum["table3"], figures_dir / "fig4_ablation.png")

    method_summary: Dict[str, Any] = {}
    for mkey, md in base_sum.items():
        accs = [md[b]["accuracy"] for b in BENCH_ORDER if b in md]
        toks = [md[b]["avg_tokens_k"] for b in BENCH_ORDER if b in md]
        method_summary[mkey] = {
            "per_benchmark": {b: md[b]["accuracy"] for b in BENCH_ORDER if b in md},
            "macro_avg": round(float(np.mean(accs)), 2) if accs else 0.0,
            "avg_tokens_k": round(float(np.mean(toks)), 2) if toks else 0.0,
        }

    if hm_sum:
        hm_accs = [hm_sum[b]["accuracy"] for b in BENCH_ORDER if b in hm_sum]
        hm_toks = [hm_sum[b]["avg_tokens_k"] for b in BENCH_ORDER if b in hm_sum]
        hm_edges = [hm_sum[b]["avg_explicit_edges"] for b in BENCH_ORDER if b in hm_sum]
        method_summary["hypermas"] = {
            "per_benchmark": {b: hm_sum[b]["accuracy"] for b in BENCH_ORDER if b in hm_sum},
            "macro_avg": round(float(np.mean(hm_accs)), 2) if hm_accs else 0.0,
            "avg_tokens_k": round(float(np.mean(hm_toks)), 2) if hm_toks else 0.0,
            "avg_explicit_edges": round(float(np.mean(hm_edges)), 2) if hm_edges else 0.0,
        }

    no_sk_per_b: Dict[str, Any] = {}
    for row in abl_sum.get("table3", []):
        if row.get("variant") == "w/o Skill Evo.":
            no_sk_per_b = row.get("per_benchmark", {})
            break

    skill_behavior: Dict[str, Any] = {}
    for b in BENCH_ORDER:
        d = hm_sum.get(b)
        if not d:
            continue
        nosk_t = no_sk_per_b.get(b, {}).get("avg_tokens")
        cg_t = base_sum.get("complete_graph", {}).get(b, {}).get("avg_tokens")
        skill_behavior[b] = {
            "n": d["n"],
            "active_skills": d.get("active_skills_in_bank", 0),
            "invocation_rate": d["skill_invocation_rate"],
            "fallback_rate": d["fallback_rate_given_inv"],
            "avg_explicit_edges": d["avg_explicit_edges"],
            "avg_compact_k": d["avg_compact_k"],
            "avg_tokens_k": d["avg_tokens_k"],
            "token_reduction_vs_explicit_pct": round(100.0 * (1.0 - d["avg_tokens"] / nosk_t), 1) if nosk_t else None,
            "token_reduction_vs_complete_graph_pct": round(100.0 * (1.0 - d["avg_tokens"] / cg_t), 1) if cg_t else None,
            "accuracy": d["accuracy"],
        }

    summary = {
        "backbone": "deepseek-flash",
        "benchmarks": BENCH_ORDER,
        "main_results": method_summary,
        "skill_bank_behavior": skill_behavior,
        "ablation_study": [
            {k: v for k, v in row.items() if k != "per_benchmark"}
            for row in abl_sum.get("table3", [])
        ],
        "ood_transfer_mbpp": {
            "hypermas": hm_sum.get("mbpp_ood", {}),
            "arg_designer": base_sum.get("arg_designer", {}).get("mbpp_ood", {}),
        },
        "verifier_control_aqua": abl_sum.get("verifier_control_aqua", {}),
        "sensitivity": sens_sum,
        "token_telemetry": tok_stats,
    }
    (results_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HyperMAS figures and unified benchmark summary JSON")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    build_artifacts(Path(args.results_dir), Path(args.figures_dir))
    print(f"Generated figures in {args.figures_dir} and summary at {Path(args.results_dir) / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
