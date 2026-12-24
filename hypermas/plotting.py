from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_figure1_evolution(training_summaries: Dict[str, Dict[str, Any]], out_path: str | Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    colors = {"knowledge": "#d97706", "code": "#2563eb", "math": "#059669"}
    labels = {"knowledge": "MMLU", "code": "Code (MBPP)", "math": "GSM8K"}
    markers = {"knowledge": "o", "code": "s", "math": "^"}

    metrics = [
        ("accuracy", "Accuracy (%)", "(a) Task Performance"),
        ("avg_explicit_edges", "Avg. Hyperedge Count", "(b) Explicit Hyperedges"),
        ("skill_invocation_rate", "Invocation Rate", "(c) Skill Invocation"),
        ("fallback_rate", "Fallback Rate (%)", "(d) Fallback Rate"),
    ]

    for ax, (key, ylabel, title) in zip(axes, metrics):
        max_stage = 1
        phase2_start = None
        for dom in ("knowledge", "code", "math"):
            summ = training_summaries.get(dom)
            if not summ or not summ.get("evolution_curve"):
                continue
            curve = summ["evolution_curve"]
            xs = [pt["stage"] for pt in curve]
            ys = [pt[key] for pt in curve]
            max_stage = max(max_stage, max(xs))
            for pt in curve:
                if pt["phase"] == 2:
                    phase2_start = pt["stage"] if phase2_start is None else min(phase2_start, pt["stage"])
                    break
            ax.plot(
                xs,
                ys,
                marker=markers[dom],
                linewidth=2.0,
                markersize=5,
                color=colors[dom],
                label=labels[dom],
            )
        if phase2_start is not None:
            ax.axvspan(phase2_start - 0.5, max_stage + 0.5, color="#fef3c7", alpha=0.45, zorder=0)
            ax.axvline(phase2_start - 0.5, color="#b45309", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Evolution Stage")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=True, framealpha=0.85)

    fig.suptitle(
        "HyperMAS Dynamics Across Evolution Stages (Shaded = Skill-Augmented Phase)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figure3_sensitivity(sensitivity_data: Dict[str, Any], out_path: str | Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    first_panel = (
        ("top_k", "Hyperedge Size k", "(a) Hyperedge Size k")
        if sensitivity_data.get("top_k")
        else ("tau_b", r"Verifier Threshold $\tau_b$", r"(a) Verifier Threshold $\tau_b$")
    )
    panels = [
        first_panel,
        ("tau_d", r"Distillation Threshold $\tau_d$", r"(b) Distillation Threshold $\tau_d$"),
        ("tau_a", r"Activation Threshold $\tau_a$", r"(c) Activation Threshold $\tau_a$"),
    ]
    benches = [("mmlu", "MMLU", "#f59e0b"), ("humaneval", "HumanEval", "#3b82f6"), ("gsm8k", "GSM8K", "#10b981")]

    for ax, (param_key, xlabel, title) in zip(axes, panels):
        sweep = sensitivity_data.get(param_key, {})
        if not sweep:
            ax.set_title(title)
            continue
        vals = sorted(sweep.keys(), key=lambda x: float(x))
        x_idx = np.arange(len(vals))
        width = 0.25
        all_scores: List[float] = []
        for b_idx, (bkey, blabel, color) in enumerate(benches):
            ys = [float(sweep[v].get(bkey, {}).get("accuracy", 0.0)) for v in vals]
            all_scores.extend([y for y in ys if y > 0])
            ax.bar(x_idx + (b_idx - 1) * width, ys, width=width, label=blabel, color=color, alpha=0.88)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(v) for v in vals])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title, fontweight="bold")
        if all_scores:
            ymin = max(0.0, min(all_scores) - 4.0)
            ymax = min(100.5, max(all_scores) + 2.5)
            ax.set_ylim(ymin, ymax)
        ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    fig.suptitle("Hyperparameter Sensitivity Analysis of HyperMAS", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_main_comparison(
    hypermas_results: Dict[str, Dict[str, Any]],
    baseline_results: Dict[str, Dict[str, Dict[str, Any]]],
    out_path: str | Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]})

    bench_order = ["mmlu", "gsm8k", "multiarith", "svamp", "aqua", "humaneval"]
    bench_labels = ["MMLU", "GSM8K", "MultiArith", "SVAMP", "AQuA", "HumanEval"]

    x = np.arange(len(bench_order))
    w = 0.16

    def get_scores(method: str) -> List[float]:
        if method == "hypermas":
            return [float(hypermas_results.get(b, {}).get("accuracy", 0.0)) for b in bench_order]
        return [float(baseline_results.get(method, {}).get(b, {}).get("accuracy", 0.0)) for b in bench_order]

    ax1.bar(x - 2.0 * w, get_scores("cot"), width=w, label="CoT", color="#94a3b8")
    ax1.bar(x - 1.0 * w, get_scores("g_designer"), width=w, label="G-Designer", color="#0ea5e9")
    ax1.bar(x + 0.0 * w, get_scores("arg_designer"), width=w, label="ARG-Designer", color="#3b82f6")
    ax1.bar(x + 1.0 * w, get_scores("complete_graph"), width=w, label="Complete Graph", color="#ec4899", alpha=0.85)
    ax1.bar(x + 2.0 * w, get_scores("hypermas"), width=w, label="HyperMAS", color="#059669")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bench_labels)
    ax1.set_ylabel("Accuracy / pass@1 (%)")
    ax1.set_title("(a) Per-Benchmark Performance Comparison", fontweight="bold")
    ax1.set_ylim(75, 101.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5, ncol=2)

    method_meta = [
        ("vanilla", "Vanilla", "#64748b", "o", (6, -10)),
        ("cot", "CoT", "#94a3b8", "s", (6, 4)),
        ("sc_cot", "SC (CoT)", "#6366f1", "D", (6, -10)),
        ("chain", "Chain", "#a855f7", "v", (6, -11)),
        ("complete_graph", "Complete Graph", "#ec4899", "^", (-72, -14)),
        ("g_designer", "G-Designer", "#0ea5e9", "P", (-10, 8)),
        ("arg_designer", "ARG-Designer", "#2563eb", "X", (6, -10)),
        ("skillrl_single", "SkillRL", "#f59e0b", "p", (6, 5)),
    ]
    for m_key, m_label, color, marker, offset in method_meta:
        m_dict = baseline_results.get(m_key, {})
        accs = [m_dict[b]["accuracy"] for b in bench_order if b in m_dict]
        toks = [m_dict[b]["avg_tokens_k"] for b in bench_order if b in m_dict]
        if accs and toks:
            ax2.scatter(np.mean(toks), np.mean(accs), s=90, color=color, marker=marker, label=m_label, zorder=4)
            ax2.annotate(m_label, (np.mean(toks), np.mean(accs)), xytext=offset, textcoords="offset points", fontsize=8)

    hm_accs = [hypermas_results[b]["accuracy"] for b in bench_order if b in hypermas_results]
    hm_toks = [hypermas_results[b]["avg_tokens_k"] for b in bench_order if b in hypermas_results]
    if hm_accs and hm_toks:
        ax2.scatter(np.mean(hm_toks), np.mean(hm_accs), s=195, color="#059669", marker="*", edgecolors="black", linewidths=0.8, label="HyperMAS", zorder=6)
        ax2.annotate("HyperMAS", (np.mean(hm_toks), np.mean(hm_accs)), xytext=(-26, 10), textcoords="offset points", fontsize=9.5, fontweight="bold", color="#065f46")

    ax2.set_xlabel("Avg. Token Cost per Query (K tokens)")
    ax2.set_ylabel("6-Benchmark Macro Average (%)")
    ax2.set_title("(b) Effectiveness–Efficiency Frontier", fontweight="bold")
    ax2.set_ylim(91.8, 94.85)
    ax2.set_xlim(-0.2, 6.4)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_chart(ablation_rows: List[Dict[str, Any]], out_path: str | Path) -> None:
    if not ablation_rows:
        return
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.2))
    names = [r["variant"] for r in ablation_rows]
    accs = [float(r["avg_accuracy"]) for r in ablation_rows]
    toks = [float(r["avg_tokens_k"]) for r in ablation_rows]
    edges = [float(r["avg_explicit_edges"]) for r in ablation_rows]
    y = np.arange(len(names))

    colors = ["#059669" if "HyperMAS" in n and "w/o" not in n else "#64748b" for n in names]
    ax1.barh(y, accs, color=colors, alpha=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.set_xlabel("Macro Average Accuracy (%)")
    ax1.set_title("(a) Ablation Impact on Accuracy", fontweight="bold")
    if accs:
        ax1.set_xlim(max(0.0, min(accs) - 2.5), min(100.5, max(accs) + 1.4))
    for i, v in enumerate(accs):
        ax1.text(v + 0.12, i, f"{v:.2f}%", va="center", fontsize=8.5)

    w = 0.36
    ax2.barh(y - w / 2, toks, height=w, color="#2563eb", alpha=0.85, label="Tokens (K)")
    ax2.barh(y + w / 2, edges, height=w, color="#f59e0b", alpha=0.85, label="Explicit Hyperedges")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.set_xlabel("Communication Cost (Lower is Better)")
    ax2.set_title("(b) Ablation Impact on Communication Cost", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
