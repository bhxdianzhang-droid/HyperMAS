from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class LLMConfig:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    max_concurrency: int = 40
    timeout_seconds: float = 90.0
    max_retries: int = 5
    cache_path: str = "cache/llm_cache.sqlite3"


@dataclass
class EmbeddingConfig:
    model_path: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = 384
    device: str = "cpu"


@dataclass
class HypergraphConfig:
    num_proposers: int = 2
    top_k: int = 2
    s_max: int = 3
    max_skills_per_query: int = 1
    selector_hidden_dim: int = 128
    selector_pos_dim: int = 64
    selector_temperature: float = 1.0
    node_hidden_dim: int = 128
    aff_hidden_dim: int = 128
    use_group_attention: bool = True
    use_bilinear_selector: bool = True
    use_tool_sandbox: bool = True


@dataclass
class DistillationConfig:
    trigger_every: int = 60
    lambda_d: float = 0.04
    mu_d: float = 0.12
    tau_d: float = 0.50
    min_occurrences: int = 2
    max_skill_words: int = 200
    rolling_window: int = 24
    min_eval_before_retire: int = 8
    tau_off: float = 0.65


@dataclass
class InferenceConfig:
    tau_a: float = 0.55
    tau_b: float = 0.60
    verifier_hidden_dim: int = 128
    verifier_temperature: float = 1.0
    use_calibrated_verifier: bool = True
    use_intrinsic_signals: bool = True


@dataclass
class TrainingConfig:
    lr: float = 3e-4
    lambda_entropy: float = 0.01
    lambda_cost: float = 0.025
    mu_explicit_edge: float = 0.03
    use_ema_advantage: bool = True
    grad_clip: float = 1.0
    phase1_steps: Dict[str, int] = field(
        default_factory=lambda: {"math": 120, "code": 90, "knowledge": 140}
    )
    phase2_steps: Dict[str, int] = field(
        default_factory=lambda: {"math": 120, "code": 90, "knowledge": 140}
    )
    val_size: Dict[str, int] = field(
        default_factory=lambda: {"math": 80, "code": 60, "knowledge": 100}
    )


@dataclass
class EvaluationConfig:
    gsm8k_limit: int = 0
    multiarith_limit: int = 0
    svamp_limit: int = 0
    aqua_limit: int = 0
    humaneval_limit: int = 0
    mmlu_limit: int = 570
    mbpp_ood_limit: int = 150


@dataclass
class HyperMASConfig:
    seed: int = 42
    device: str = "cpu"
    data_dir: str = "data"
    output_dir: str = "results"
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    hypergraph: HypergraphConfig = field(default_factory=HypergraphConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "HyperMASConfig":
        raw: Dict[str, Any] = {}
        if path is not None and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        cfg = cls(
            seed=int(raw.get("seed", 42)),
            device=os.getenv("HYPERMAS_DEVICE", raw.get("device", "cpu")),
            data_dir=os.getenv("HYPERMAS_DATA_DIR", raw.get("data_dir", "data")),
            output_dir=os.getenv("HYPERMAS_OUTPUT_DIR", raw.get("output_dir", "results")),
        )

        llm_raw = raw.get("llm", {})
        cfg.llm = LLMConfig(
            model=os.getenv("DEEPSEEK_MODEL", llm_raw.get("model", "deepseek-flash")),
            base_url=os.getenv("DEEPSEEK_BASE_URL", llm_raw.get("base_url", "https://api.deepseek.com")),
            api_key=os.getenv("DEEPSEEK_API_KEY", llm_raw.get("api_key", "")),
            max_concurrency=int(os.getenv("HYPERMAS_MAX_CONCURRENCY", llm_raw.get("max_concurrency", 40))),
            timeout_seconds=float(llm_raw.get("timeout_seconds", 90.0)),
            max_retries=int(llm_raw.get("max_retries", 5)),
            cache_path=llm_raw.get("cache_path", "cache/llm_cache.sqlite3"),
        )

        emb_raw = raw.get("embedding", {})
        cfg.embedding = EmbeddingConfig(
            model_path=os.getenv("HYPERMAS_EMBED_MODEL", emb_raw.get("model_path", "sentence-transformers/all-MiniLM-L6-v2")),
            dim=int(emb_raw.get("dim", 384)),
            device=os.getenv("HYPERMAS_DEVICE", emb_raw.get("device", "cpu")),
        )

        for section_name, section_cls in [
            ("hypergraph", HypergraphConfig),
            ("distillation", DistillationConfig),
            ("inference", InferenceConfig),
            ("training", TrainingConfig),
            ("evaluation", EvaluationConfig),
        ]:
            sec = raw.get(section_name, {})
            if sec:
                valid = {k: v for k, v in sec.items() if k in section_cls.__dataclass_fields__}
                setattr(cfg, section_name, section_cls(**valid))

        return cfg
