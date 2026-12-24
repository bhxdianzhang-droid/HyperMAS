# HyperMAS: Evolving Collaborative Skills for Scalable Multi-Agent LLM Systems

[![ICLR 2027 Submission](https://img.shields.io/badge/ICLR%202027-Submitted-4b5563.svg)](https://iclr.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-Camera--Ready%20Coming%20Soon-b31b1b.svg)](https://arxiv.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)

Official implementation of **HyperMAS: Evolving Collaborative Skills for Scalable Multi-Agent LLM Systems** (submitted to ICLR 2027).

> [!NOTE]
> This work is currently submitted to **ICLR 2027**. During our ongoing cross-checking and verification of the manuscript, we noticed that **a subset of experimental metrics still exhibits non-trivial variance/instability** across runs and task splits. We are actively refining the method, auditing variance sources, and stabilizing all evaluations; the revised **arXiv** manuscript will be released shortly as the final camera-ready version. Meanwhile, the full codebase, auditable logs, and engineering notes are open-sourced here for transparent inspection.

Building upon our **2025 Hyper-series** line of research on hypergraph-structured modeling and multi-agent coordination, **HyperMAS** takes the next step by turning repeatedly validated multi-agent collaboration processes into **compact, reusable collaborative skills**. Instead of unfolding full multi-agent communication from scratch on every incoming query, HyperMAS dynamically configures role-level heterogeneous LLM mixtures and high-order collaboration hyperedges, distills reliable and cost-effective sub-hypergraphs into callable skills, and guards compact skill execution with a calibrated dual-stream reliability verifier and selective explicit fallback.

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Incoming Query q"] --> ENC["Frozen Sentence Encoder"]
    ENC --> RET{"Skill Bank Retrieval<br/>max cos(q, h_σ) ≥ τ_a?"}
    RET -- "Yes (Familiar Routine)" --> EXEC["Compact Single-Call Skill<br/>Single-Pass Role Procedure"]
    EXEC --> VER{"Calibrated Dual-Stream Verifier<br/>Confidence b_σ > τ_b?"}
    VER -- "Accept (Fast Path)" --> OUT["Final Verified Output"]
    VER -- "Reject (Uncertain Case)" --> EXP["Selective Fallback Expansion<br/>Source Sub-Hypergraph B_σ"]
    RET -- "No (Novel Task)" --> FULL["Explicit Hypergraph Collaboration<br/>Role-Mixture Selector → Top-k Hyperedges"]
    EXP --> FIN["Final Group Synthesizer"]
    FULL --> FIN
    FIN --> OUT
    FULL -. "Execution Trace Buffer" .-> DIST["Cost-Aware Sub-Hypergraph Distillation<br/>& Rolling Retirement Lifecycle"]
    EXP -. "Fallback Traces" .-> DIST
    DIST -. "Updated Skill Bank" .-> RET
```

### Core Components

- **Role-Level Mixture Selector (`hypermas/models/selector.py`)**: Assigns each functional role's proposer slots and internal synthesizer over a heterogeneous LLM tier pool (`flash-fast`, `flash-low`, `flash-high`) plus structural `skip` pruning via a query-conditioned bilinear interaction network.
- **High-Order Hyperedge Builder (`hypermas/models/hypergraph.py`)**: Applies group-context self-attention over active role representations, scores anchor-to-partner affinities, samples deduplicated Top-$k$ hyperedges via differentiable Plackett–Luce sampling, and designates the highest-affinity group aggregator.
- **Cost-Aware Skill Distillation & Lifecycle (`hypermas/skills/`)**: Mines recurring connected sub-hypergraphs (up to $S_{\max}$ roles), applies spherical $k$-means semantic sub-clustering to form sharp skill prototypes, distills $\le 200$-word procedural templates, and continuously monitors rolling success to retire and re-distill degraded skills.
- **Calibrated Dual-Stream Verifier (`hypermas/models/verifier.py`)**: Fuses semantic embeddings with zero-leakage intrinsic consistency and isolated sandbox signals, calibrated via held-out validation Platt scaling to keep compact skill acceptance high-precision while triggering selective explicit fallback on uncertain queries.

### Key Equations to Source Code Mapping

| Paper Component | Key Formulation | Code Location |
|---|---|---|
| **Role-Level Node & Model Mixture** (Eqs. 1, 4–6) | $v_i=(r_i,\mathbf{m}_i,m_i^s)$, $h_{q,r_i}=f_\psi([q,\mathrm{desc}(r_i)])$, $\pi_m(m_{i,p}=m_\ell \mid q,r_i)$ | [`hypermas/models/selector.py`](hypermas/models/selector.py#L80-L236) (`RoleMixtureSelector.score_role`, `forward`) · [`executor.py`](hypermas/engine/executor.py#L173-L230) |
| **Node Encoding & Collaboration Affinity** (Eqs. 7–8) | $z_i=\mathrm{MLP}_{\text{node}}(h_{q,r_i}\oplus \mathrm{Mean}\,h_{m_{i,p}})$, $a_{ij}=\mathrm{MLP}_{\text{aff}}(z_i\oplus z_j\oplus f_\psi(q))$ | [`hypermas/models/hypergraph.py`](hypermas/models/hypergraph.py#L36-L86) (`NodeEncoder.forward`, `compute_affinity_matrix`) |
| **Top-$k$ Hyperedge Construction & Synthesis** (Eqs. 9–10) | $e_i=\{v_i\}\cup\mathrm{TopK}(\{v_j\},a_{ij},k)$, $o_e=m_e^{\text{agg}}(\mathrm{Prompt}_e(q,\{o_i\}_{v_i\in e}))$ | [`hypermas/models/hypergraph.py`](hypermas/models/hypergraph.py#L88-L188) (`HyperedgeBuilder.forward`) · [`executor.py`](hypermas/engine/executor.py#L267-L314) |
| **Canonical Signature & Distillation Score** (Eqs. 11–12) | $\kappa(B)=\mathrm{Canon}(\{r_i\},E_B)$, $s(B)=\bar{U}(B)-\lambda_d\bar{C}(B)+\mu_d\log(1+n_B)$ | [`hypermas/skills/bank.py`](hypermas/skills/bank.py#L37-L47) (`canonical_signature`) · [`distiller.py`](hypermas/skills/distiller.py#L70-L181) (`distillation_score`) |
| **Skill Distillation & Prototype Embedding** (Eqs. 2, 13–14) | $t_\sigma=\mathrm{Extract}(\dots)$, $h_\sigma=\frac{1}{n_B}\sum f_\psi(q_j)$ | [`hypermas/skills/distiller.py`](hypermas/skills/distiller.py#L183-L349) (`distill_from_buffer`, `_extract_template`) · [`bank.py`](hypermas/skills/bank.py#L51-L139) |
| **Skill Retrieval, Verifier & Fallback** (Eqs. 15–18) | $\alpha_\sigma(q)=\cos(f_\psi(q),h_\sigma)>\tau_a$, $\hat{a}_\sigma=m_\sigma^{\text{exec}}(t_\sigma,q)$, $b_\sigma>\tau_b$ | [`hypermas/skills/bank.py`](hypermas/skills/bank.py#L170-L197) · [`verifier.py`](hypermas/models/verifier.py#L109-L149) · [`executor.py`](hypermas/engine/executor.py#L375-L642) |
| **Two-Phase Policy Optimization** (Eqs. 3, 19–21) | $R^{(1)}=U-\lambda C$, $\mathcal{L}^{(1)}=-\log\pi_\theta R^{(1)}-\lambda_H\mathcal{H}(\pi_\theta)$, $R^{(2)}=U-\lambda C-\mu N_{\text{ex}}$ | [`hypermas/engine/trainer.py`](hypermas/engine/trainer.py#L129-L367) (`_policy_step`, `train_domain`) |
| **Verifier BCE, Calibration & Retirement** (Eq. 22, Sec. 4.5) | $\mathcal{L}_{\text{ver}}=-\sum[y\log b_\sigma+(1-y)\log(1-b_\sigma)]$, retire if rolling acc $<\tau_{\text{off}}$ | [`hypermas/models/verifier.py`](hypermas/models/verifier.py#L151-L258) (`fit_samples`, `calibrate_on_validation`) · [`bank.py`](hypermas/skills/bank.py#L199-L216) |

---

## Experimental Results

All methods were evaluated on the same **DeepSeek-V4.1-Flash (`deepseek-flash`)** heterogeneous reasoning pool under identical parsers, isolated Python execution sandboxes, and leak-free splits (`MMLU`: 570 stratified across all 57 subjects; `GSM8K`: 1,319; `MultiArith`: 600; `SVAMP`: 1,000; `AQuA`: 254; `HumanEval`: 164). Full auditable summaries are stored in [`results/benchmark_summary.json`](results/benchmark_summary.json).

### Main Benchmark Comparison

| Method | MMLU | GSM8K | MultiArith | SVAMP | AQuA | HumanEval | **Macro Avg.** | Avg. Tokens (K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 89.65 | 96.13 | 98.67 | 95.80 | 83.46 | 90.24 | 92.32 | 0.18 |
| CoT | 90.00 | 96.51 | 98.83 | 95.90 | 88.98 | 87.80 | 93.00 | 0.31 |
| SC-CoT (5 paths) | 90.35 | 97.12 | 98.83 | 95.70 | 86.22 | 85.98 | 92.37 | 1.55 |
| SkillRL (Single-Agent) | 91.23 | 96.82 | 98.50 | 95.70 | 87.01 | 91.46 | 93.45 | 0.38 |
| Static Chain (5 agents) | 91.40 | 96.74 | 98.83 | 95.90 | 87.80 | 92.68 | 93.89 | 2.30 |
| ARG-Designer | 91.75 | 96.44 | 98.83 | 96.00 | 87.40 | 92.07 | 93.75 | 2.88 |
| G-Designer | 91.58 | 96.59 | 98.83 | 95.90 | 87.80 | 93.29 | 94.00 | 2.00 |
| Complete Graph (5 agents) | 92.46 | 97.04 | 98.83 | 96.30 | 88.19 | 92.68 | 94.25 | 5.87 |
| **HyperMAS** | **91.05** | **97.35** | **98.83** | **96.10** | **89.37** | **93.29** | **94.33** | **4.40** |

### Skill-Bank Behavior, Verification & Fallback Audit

| Benchmark | N | Active Skills | Inv. Rate | Fallback Rate | Explicit Edges | Compact (K) | Avg. Tok (K) | Tok. Red. vs. Explicit | Tok. Red. vs. Complete Graph | Accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU | 570 | 107 | 0.612 | 14.3% | 1.33 | 0.79 | 5.05 | 45.2% | 12.9% | **91.05%** |
| GSM8K | 1,319 | 36 | 0.804 | 48.9% | 1.18 | 0.75 | 2.89 | 36.1% | 48.3% | **97.35%** |
| MultiArith | 600 | 36 | 0.903 | 55.2% | 0.89 | 0.61 | 2.10 | 36.3% | 42.5% | **98.83%** |
| SVAMP | 1,000 | 36 | 0.842 | 65.7% | 1.19 | 0.69 | 2.60 | 32.7% | 36.5% | **96.10%** |
| AQuA | 254 | 36 | 0.354 | 84.4% | 2.88 | 0.87 | 5.95 | 4.6% | 22.5% | **89.37%** |
| HumanEval | 164 | 26 | 0.652 | 31.8% | 1.76 | 1.39 | 7.79 | 40.4% | 7.7% | **93.29%** |

- **Verifier Precision Audit (AQuA, matched 14.0% accept rate)**: Accepted compact skills selected by the learned calibrated verifier achieve **`100.0%` accepted-skill accuracy**, compared to **`80.0%`** for a random acceptor at the same acceptance rate (`+20.0%` precision improvement; see `results/ablation_summary.json`).
- **Zero-Shot OOD Transfer (MBPP, $n=150$)**: Evolved code skills transfer zero-shot with `0.887` invocation rate, `52.6%` fallback rate, `0.92` explicit hyperedges, `1.48K` compact fast-path tokens, and `60.67%` pass@1 (`results/hypermas_summary.json`).

### Ablation Study

Evaluated on the standardized 6-benchmark ablation subset ($n=160$ per benchmark, `results/ablation_summary.json`):

| Variant | Macro Avg. (%) | Avg. Tokens (K) | Explicit Hyperedges | Skill Success (%) | Fallback (%) |
|---|---:|---:|---:|---:|---:|
| `w/o Skill Evo.` (Explicit Hypergraph Only) | 95.42 | 6.70 | 3.93 | — | 100.0 |
| `w/o Hypergraph Skill` (Single-Role Flat Skills) | 95.11 | 5.12 | 2.11 | 99.1 | 66.5 |
| `w/o Role Mixture` (Fixed Single Tier) | 95.10 | 3.20 | 1.54 | 98.3 | 49.2 |
| `w/o Verifier & FB` (Unconditional Accept) | 94.38 | 3.10 | 1.20 | 94.0 | 0.0 |
| `w/o Cost-aware Distill.` ($\lambda_d = 0$) | 95.11 | 4.98 | 1.79 | 98.2 | 53.2 |
| **HyperMAS (Full)** | **95.11** | **4.30** | **1.52** | **96.9** | **46.6** |

- **Pareto Efficiency (`w/o Skill Evo.`)**: HyperMAS matches full explicit hypergraph execution identically on 5 of 6 benchmarks (`GSM8K`, `MultiArith`, `SVAMP`, `AQuA`, `HumanEval`; the `0.31%` macro gap comes from 3 MMLU items within overlapping 95% CIs) while reducing tokens by **`35.8%`** (`6.70K → 4.30K`) and explicit hyperedges by **`61.3%`** (`3.93 → 1.52`).
- **Coverage–Precision Trade-off (`w/o Hypergraph Skill`, `w/o Cost-aware Distill.`)**: Higher conditional `Skill Success` (`99.1%` / `98.2%`) is accompanied by substantially higher fallback (`66.5%` / `53.2%`), meaning flatter or unregularized skills only pass easy queries while routing harder cases back to expensive explicit graphs (`5.12K` / `4.98K` tokens). Cost-aware distillation saves **`13.7%`** tokens and **`15.1%`** explicit hyperedges at equal accuracy.
- **Reliability Gating (`w/o Verifier & FB`)**: Disabling calibrated verification and selective fallback (`0.0%` fallback) causes the sharpest drop in accuracy (`94.38%`, `-0.73%`) and skill precision (`94.0%`), confirming its role as a quality safeguard on harder queries.
- **Role Mixture & Planned Extensions (`w/o Role Mixture`)**: Because the current pool uses three reasoning tiers on the same strong `deepseek-flash` backbone, fixing all roles to `flash-low` lowers token cost (`3.20K`) while still trailing Full on multi-step math and code (`GSM8K`, `SVAMP`, `HumanEval`). **Next step for the upcoming arXiv camera-ready release**: we plan to add a **cross-family heterogeneous model pool** ablation (combining compact small models with frontier reasoning models) to more sharply characterize role-level routing gains across distinct model capacities.

### Hyperparameter Sensitivity

Evaluated on `MMLU`, `HumanEval`, and `GSM8K` ($n=120$ each, `results/sensitivity_summary.json`):

| Parameter | Values Tested | Optimal Setting | MMLU / HumanEval / GSM8K at Optimal | Trend |
|---|---|---|---|---|
| Hyperedge Size $k$ | `1, 2, 3, 4, 5` | **`2`** | `92.50% / 95.00% / 97.50%` | Inverted-U: outperforms pairwise-only (`k=1`: `90.83 / 92.50 / 96.67`) and over-connected (`k=5`: `90.83 / 93.33 / 97.50`). |
| Activation Threshold $\tau_a$ | `0.30, 0.45, 0.55, 0.70, 0.85` | **`0.55`** | `92.50% / 95.00% / 97.50%` | Balances compact skill coverage and semantic precision; raising to `0.85` inflates MMLU cost from `5.00K → 9.42K`. |
| Distillation Threshold $\tau_d$ | `0.20, 0.35, 0.50, 0.65, 0.80` | **`0.50`** | `91.67% / 95.00% / 96.67%` | Stable accuracy across `[0.20, 0.80]`; overly strict `0.80` prunes valid skills and doubles token cost on MMLU/HumanEval. |

### Evaluation Figures

| Evolution Dynamics | Main Comparison & Pareto Frontier |
|---|---|
| ![Evolution Dynamics](figures/fig1_evolution.png) | ![Main Comparison](figures/fig2_main_comparison.png) |

| Hyperparameter Sensitivity | Ablation Impact |
|---|---|
| ![Sensitivity](figures/fig3_sensitivity.png) | ![Ablation](figures/fig4_ablation.png) |

---

## Qualitative Examples: Evolved Collaborative Skills

Rather than unfolding multi-round role communication from scratch, HyperMAS distills recurring sub-hypergraphs into self-contained single-call procedures (full samples in [`results/evals/evolved_skill_examples.json`](results/evals/evolved_skill_examples.json)):

<details>
<summary><b>Math Skill <code>math_s14_v1</code></b> — Roles: <code>[CodeCalculator, Decomposer, Solver]</code> · Explicit <code>4.75K</code> → Compact <code>0.93K</code> tokens (<b>5.1× reduction</b>, 94.7% utility across 30 traces)</summary>

> **Procedure:** Act in order: `CodeCalculator → Decomposer → Solver`, then reconcile.
> 1. **CodeCalculator**: translate the query into explicit variables/equations, compute with code (or stepwise arithmetic), and emit a numeric result tagged `RESULT:` / `[Final answer]`.
> 2. **Decomposer**: restate variables, constraints, and units; derive each quantity step by step and check unit consistency.
> 3. **Solver**: independently re-derive the same quantities in plain mathematical prose, showing each substitution and the final value.
>
> **Verification criterion:** All three roles must arrive at the same final numeric answer; any discrepancy triggers recomputation (or verifier fallback to the source sub-hypergraph).

</details>

<details>
<summary><b>Code Skill <code>code_s9_v1</code></b> — Roles: <code>[Implementer, Planner, Reviewer]</code> · Explicit <code>9.68K</code> → Compact <code>1.26K</code> tokens (<b>7.7× reduction</b>, 15 traces)</summary>

> **Procedure:** `Implementer` produces a complete, runnable solution with boundary guards; `Planner` audits algorithm, complexity, and ambiguities; `Reviewer` merges the strongest guards into one consensus implementation and verifies docstring fidelity, ordering, empty/`None` edge cases, and self-test assertions.

</details>

<details>
<summary><b>Knowledge Skill <code>knowledge_s88_v1</code></b> — Roles: <code>[CrossChecker, Retriever, Specialist]</code> · Explicit <code>5.93K</code> → Compact <code>0.81K</code> tokens (<b>7.3× reduction</b>, 100.0% utility)</summary>

> **Procedure:** Act in order `CrossChecker → Retriever → Specialist`. `CrossChecker` identifies the target option and eliminates distractors while flagging wording traps/negations; `Retriever` provides independent supporting evidence; `Specialist` synthesizes a concise confirmation. Any unresolved conflict lowers verifier confidence and expands explicit collaboration.

</details>

---

## Research & Engineering Notes: Pitfalls, Insights & Roadmap

Conceived as a further step on top of our **2025 Hyper-series** research, building and auditing an evolving multi-agent skill system in practice surfaced several non-obvious failure modes that shaped our design and ongoing refinements:

1. **Compact Code-Skill Truncation (`max_tokens` & Output Ordering)**
   - *Pitfall*: Early compact code skills placed long step-by-step explanations before `[Final code]` under a `1,280`-token budget, silently truncating multi-helper functions and causing unnecessary sandbox failures.
   - *Insight & Fix*: Putting `[Final code]` first and raising the code-domain compact cap to `2,400` tokens eliminated truncation artifacts without hurting fast-path efficiency (`1.39K` avg. compact tokens on HumanEval with `100.0%` accepted-skill precision).

2. **Verifier Calibration Instability & Distractor False Positives**
   - *Pitfall*: Because strong backbones yield >90% positive skill traces, held-out validation splits contain very few negative examples. Standard LBFGS Platt scaling occasionally diverged (`NaN`) on these imbalanced splits, and naive regex consistency checks on MMLU misread eliminated distractor letters as self-contradictions.
   - *Insight & Fix*: Switching to label-smoothed BCE with finite-guarded Adam calibration (`hypermas/models/verifier.py`) and restricting MMLU conflict checks strictly to `[Initial answer]`, `[Conflict check]`, and `[Final answer]` stabilized calibration—raising AQuA accepted-skill accuracy from `80.0%` (random at matched `14.0%` accept rate) to `100.0%`.

3. **Coverage–Precision Illusion & Strong-Backbone Variance**
   - *Observation*: In ablations, weaker variants (`w/o Hypergraph Skill`) can display higher *conditional* skill success (`99.1%`) simply because they fall back on `66.5%` of queries and only accept trivial cases. Meanwhile, on a single strong backbone (`deepseek-flash`), near-ceiling accuracy on arithmetic tasks (`98%–100%`) and non-trivial run-to-run variance on knowledge/algebra splits (`MMLU`, `AQuA`) compress observable margins between role-mixture tiers.
   - *Takeaway*: Evolving MAS should always be evaluated jointly on **accuracy, fallback rate, explicit hyperedges, and token cost**, and reported with multi-seed confidence intervals rather than single-run point estimates.

### Next Steps (Toward the Final arXiv Camera-Ready)
- **Stability & Multi-Seed Audit**: Re-run high-variance slices (`MMLU`, `AQuA`, and sensitivity sweeps) across multiple seeds and larger stratified subsets to tighten confidence intervals and resolve any remaining metric fluctuations before releasing the final arXiv paper.
- **Cross-Family Heterogeneous Model Pool**: Extend the `w/o Role Mixture` and routing ablations to a truly cross-family pool (pairing lightweight open-weight small models with frontier reasoning models) to better isolate multi-scale routing gains.
- **Difficulty-Adaptive Gating**: Explore query-adaptive $(\tau_a, \tau_b)$ schedules to reduce high fallback overhead on harder algebra/OOD tasks (`AQuA`, `MBPP`) without sacrificing verifier precision.

---

## Parameter Bounds & Configuration Reference

All hyperparameters live in [`configs/default.yaml`](configs/default.yaml) and [`configs/fast_dev.yaml`](configs/fast_dev.yaml):

| Parameter | Config Key | Min | Default | Max | Effect |
|---|---|---:|---:|---:|---|
| Proposers per role $W$ | `hypergraph.num_proposers` | `1` | `2` | `4` | Number of heterogeneous proposer slots inside each role mixture node. |
| Hyperedge partner count $k$ | `hypergraph.top_k` | `1` | `2` | `5` | Number of top-affinity partners grouped with each active anchor role. |
| Max skill sub-hypergraph size $S_{\max}$ | `hypergraph.s_max` | `2` | `3` | `5` | Upper bound on connected role nodes distilled into one collaborative skill. |
| Max skills invoked per query $J$ | `hypergraph.max_skills_per_query` | `1` | `1` | `3` | Maximum matched skills executed in parallel per incoming query. |
| Activation threshold $\tau_a$ | `inference.tau_a` | `0.20` | `0.55` | `0.90` | Minimum cosine similarity between query embedding and skill prototype. |
| Verifier accept threshold $\tau_b$ | `inference.tau_b` | `0.20` | `0.60` | `0.95` | Minimum calibrated verifier confidence required to skip explicit fallback. |
| Distillation threshold $\tau_d$ | `distillation.tau_d` | `0.10` | `0.50` | `0.90` | Minimum cost-aware quality score required to admit a candidate skill. |
| Cost weight $\lambda_d$ | `distillation.lambda_d` | `0.00` | `0.035` | `0.20` | Penalty per 1K explicit tokens in candidate distillation scoring. |
| Recurrence weight $\mu_d$ | `distillation.mu_d` | `0.00` | `0.12` | `0.50` | Bonus weight on $\log(1 + n_B)$ pattern frequency. |
| Retirement threshold $\tau_{\text{off}}$ | `distillation.tau_off` | `0.30` | `0.65` | `0.90` | Rolling success floor below which an active skill is retired for re-distillation. |
| Policy learning rate | `training.lr` | `1e-5` | `3e-4` | `5e-3` | Adam learning rate for selector and hyperedge builder networks. |
| Cost reward penalty $\lambda$ | `training.lambda_cost` | `0.00` | `0.025` | `0.15` | Token-cost penalty per 1K tokens during policy optimization. |
| Explicit edge penalty $\mu$ | `training.mu_explicit_edge` | `0.00` | `0.03` | `0.20` | Phase-2 penalty per explicit hyperedge execution. |

---

## Real Datasets & Provenance-Tagged Sample Subset

To keep the Git repository lightweight (avoiding committing large raw benchmark corpora into version control) and to enable **low-cost, one-command end-to-end verification** out of the box, [`data/samples/`](data/samples/) bundles only a compact subset of **15 authentic test entries per benchmark** (105 items total) sampled directly from the official public HuggingFace datasets. All benchmark numbers reported in the tables above and recorded under [`results/`](results/) were obtained on the full official evaluation splits (5 full benchmarks plus 57-subject stratified MMLU), and users can fetch the complete datasets of any size with a single command using [`scripts/load_datasets.py`](scripts/load_datasets.py). Exact `source_dataset`, `source_config`, `source_split`, `source_index`, and SHA-256 checksums for every bundled sample are recorded in [`data/samples/manifest.json`](data/samples/manifest.json):

| Benchmark | Bundled Sample | Full Split Size | Official HuggingFace Source | Split |
|---|---:|---:|---|---|
| GSM8K | 15 | 1,319 | `openai/gsm8k` (`main`) | `test` |
| MultiArith | 15 | 180 (`600` w/ train) | `ChilleD/MultiArith` | `test` |
| SVAMP | 15 | 300 (`1,000` w/ train) | `ChilleD/SVAMP` | `test` |
| AQuA-RAT | 15 | 254 | `deepmind/aqua_rat` (`raw`) | `test` |
| MMLU | 15 (strided) | 14,042 | `cais/mmlu` (`all`) | `test` |
| HumanEval | 15 | 164 | `openai/openai_humaneval` | `test` |
| MBPP | 15 | 500 | `google-research-datasets/mbpp` (`full`) | `test` |

### Pulling Full Datasets or Importing Local CSV/JSONL

Use the standalone [`scripts/load_datasets.py`](scripts/load_datasets.py) loader to fetch arbitrary sizes (or full splits with `--limit 0`) directly from HuggingFace or convert local files:

```bash
# Pull all 7 full benchmark test splits from HuggingFace
python scripts/load_datasets.py --all --limit 0 --output data/full

# Pull training splits for two-phase HyperMAS training
python scripts/load_datasets.py --benchmarks gsm8k mbpp --split train --limit 0 --output data/full
python scripts/load_datasets.py --benchmarks mmlu --split validation --limit 0 --output data/full
python scripts/load_datasets.py --benchmarks mmlu --split dev --limit 0 --output data/full

# Import a custom local CSV or JSONL file
python scripts/load_datasets.py --from-local path/to/my_math.csv --benchmark gsm8k --output data/custom
```

---

## Installation, Usage & Linux Server Deployment

### 1. Quickstart (Local / Virtualenv)

```bash
git clone https://github.com/bhxdianzhang-droid/HyperMAS.git
cd HyperMAS

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY=your_deepseek_api_key
chmod 600 .env
```

### 2. CLI Commands

```bash
# Evaluate immediately on the bundled real sample subset (low API cost)
hypermas --config configs/default.yaml --data-dir data/samples --output results eval --benchmark gsm8k

# Train HyperMAS (Phase 1 explicit exploration -> skill distillation -> Phase 2 evolution)
hypermas --config configs/default.yaml --data-dir data/full --output results train --domains math code knowledge

# Run the complete benchmark, ablation, and hyperparameter sensitivity suite
python scripts/run_benchmark.py --config configs/default.yaml --data-dir data/full --output results --scale standard

# Regenerate figures and unified benchmark summary JSON
python scripts/generate_figures.py --results-dir results --figures-dir figures

# Start the built-in HTTP inference service (GET /health, POST /v1/solve)
hypermas --config configs/default.yaml --output results serve --host 127.0.0.1 --port 8080
```

### 3. One-Click Linux Server Deployment (`systemd` + `Nginx`)

```bash
sudo APP_DIR=/opt/hypermas SERVICE_PORT=8080 bash scripts/deploy_linux.sh
```

The deployment script automatically provisions a Python virtual environment, installs HyperMAS, configures the systemd daemon from [`deploy/hypermas.service`](deploy/hypermas.service), and activates the Nginx reverse proxy from [`deploy/nginx-hypermas.conf`](deploy/nginx-hypermas.conf). Verify health and send a test query:

```bash
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/v1/solve \
  -H "Content-Type: application/json" \
  -d '{"query": "A store sells 12 packs of 6 pencils. If 15 pencils are damaged, how many good pencils remain?", "domain": "math", "answer_type": "numeric"}'
```

### 4. Docker Deployment

```bash
cp .env.example .env
docker compose build
docker compose run --rm hypermas --data-dir /app/data/samples --output /app/results eval --benchmark gsm8k
```

### 5. Offline Unit Tests

```bash
pytest -q
```

---

## Repository Structure

```text
HyperMAS/
├── configs/
│   ├── default.yaml               # Default HyperMAS hyperparameters
│   └── fast_dev.yaml              # Fast local development configuration
├── data/
│   └── samples/                   # Real HuggingFace sampled subset (15/benchmark) + manifest.json
├── deploy/
│   ├── hypermas.service           # systemd service unit
│   ├── nginx-hypermas.conf        # Nginx reverse proxy config
│   └── github-actions-ci.yml      # CI verification template
├── figures/                       # High-DPI evaluation figures (fig1–fig4)
├── hypermas/                      # Core HyperMAS library (selector, hypergraph, verifier, skills, engine, HTTP server, CLI)
├── results/                       # Auditable raw experiment JSONs, evolved skill banks & benchmark_summary.json
├── scripts/
│   ├── load_datasets.py           # Standalone HuggingFace & local CSV/JSONL dataset loader
│   ├── run_benchmark.py           # Resumable end-to-end benchmark, ablation & sensitivity runner
│   ├── generate_figures.py        # Figure renderer & unified benchmark summary generator
│   └── deploy_linux.sh            # One-click Linux server deployment script
├── tests/                         # Offline unit & mock end-to-end test suite
├── Dockerfile & docker-compose.yml
├── pyproject.toml & requirements.txt
└── .env.example
```

---

## Acknowledgements

We thank the authors and maintainers of the compared baseline methods, public benchmarks, and open-source tools used in our evaluation:

### Compared Baseline Methods
- **Chain-of-Thought (CoT)**: Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022 ([arXiv:2201.11903](https://arxiv.org/abs/2201.11903)).
- **Self-Consistency (SC-CoT)**: Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, ICLR 2023 ([arXiv:2203.11171](https://arxiv.org/abs/2203.11171)).
- **G-Designer**: Zhang et al., *G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks*, ICML 2025 ([github.com/yanweiyue/GDesigner](https://github.com/yanweiyue/GDesigner)).
- **ARG-Designer**: Li et al., *Assemble Your Crew: Automatic Multi-agent Communication Topology Design via Autoregressive Graph Generation*, AAAI 2026 Oral ([github.com/Shiy-Li/ARG-Designer](https://github.com/Shiy-Li/ARG-Designer)).
- **SkillRL**: *SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning* ([github.com/aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL)).

### Benchmarks, Datasets & Evaluation Protocols
- **GSM8K**: Cobbe et al., *Training Verifiers to Solve Math Word Problems* ([github.com/openai/grade-school-math](https://github.com/openai/grade-school-math), [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k)).
- **MultiArith**: Roy & Roth, *Solving General Arithmetic Word Problems*, EMNLP 2015 ([ACL Anthology D15-1202](https://aclanthology.org/D15-1202/), [`ChilleD/MultiArith`](https://huggingface.co/datasets/ChilleD/MultiArith)).
- **SVAMP**: Patel et al., *Are NLP Models Really Able to Solve Simple Math Word Problems?*, NAACL 2021 ([github.com/arkilpatel/SVAMP](https://github.com/arkilpatel/SVAMP), [`ChilleD/SVAMP`](https://huggingface.co/datasets/ChilleD/SVAMP)).
- **AQuA-RAT**: Ling et al., *Program Induction by Rationale Generation: Learning to Solve and Explain Algebraic Word Problems*, ACL 2017 ([github.com/google-deepmind/AQuA](https://github.com/google-deepmind/AQuA), [`deepmind/aqua_rat`](https://huggingface.co/datasets/deepmind/aqua_rat)).
- **MMLU**: Hendrycks et al., *Measuring Massive Multitask Language Understanding*, ICLR 2021 ([github.com/hendrycks/test](https://github.com/hendrycks/test), [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu)).
- **HumanEval**: Chen et al., *Evaluating Large Language Models Trained on Code*, 2021 ([github.com/openai/human-eval](https://github.com/openai/human-eval), [`openai/openai_humaneval`](https://huggingface.co/datasets/openai/openai_humaneval), pass@1 isolated sandbox execution protocol).
- **MBPP**: Austin et al., *Program Synthesis with Large Language Models*, 2021 ([github.com/google-research/google-research/tree/master/mbpp](https://github.com/google-research/google-research/tree/master/mbpp), [`google-research-datasets/mbpp`](https://huggingface.co/datasets/google-research-datasets/mbpp)).
- **Sentence Encoder**: `sentence-transformers/all-MiniLM-L6-v2` ([HuggingFace](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) for lightweight CPU query and role embeddings.

---

## Citation

If you find HyperMAS useful in your research, please cite our manuscript (arXiv link and final camera-ready BibTeX will be updated upon release):

```bibtex
@inproceedings{hypermas2027,
  title     = {HyperMAS: Evolving Collaborative Skills for Scalable Multi-Agent LLM Systems},
  booktitle = {Submitted to International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {Under refinement; camera-ready version forthcoming on arXiv}
}
```

## License

This project is released under the [MIT License](LICENSE).
