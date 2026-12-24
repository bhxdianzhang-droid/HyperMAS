from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

SKIP_TOKEN = "skip"


@dataclass(frozen=True)
class BackboneProfile:
    name: str
    api_model: str
    thinking_enabled: bool
    reasoning_effort: Optional[str]
    default_temperature: float
    max_tokens: int
    relative_cost: float
    profile_text: str


MODEL_POOL: List[BackboneProfile] = [
    BackboneProfile(
        name="flash-fast",
        api_model="deepseek-flash",
        thinking_enabled=False,
        reasoning_effort=None,
        default_temperature=0.6,
        max_tokens=768,
        relative_cost=1.0,
        profile_text=(
            "DeepSeek-V4.1-Flash Fast (non-thinking mode). Lightweight, ultra-low token cost, "
            "low latency backbone ideal for direct drafting, rapid arithmetic, factual retrieval, "
            "concise summaries, and routine coordination templates where deep deliberation is unnecessary."
        ),
    ),
    BackboneProfile(
        name="flash-low",
        api_model="deepseek-flash",
        thinking_enabled=True,
        reasoning_effort="low",
        default_temperature=1.0,
        max_tokens=1280,
        relative_cost=1.8,
        profile_text=(
            "DeepSeek-V4.1-Flash Balanced (low reasoning effort). Balanced capability and token cost "
            "backbone strong at structured step-by-step math derivation, edge-case code testing, "
            "option elimination, and compact multi-role skill execution."
        ),
    ),
    BackboneProfile(
        name="flash-high",
        api_model="deepseek-flash",
        thinking_enabled=True,
        reasoning_effort="high",
        default_temperature=1.0,
        max_tokens=2048,
        relative_cost=3.0,
        profile_text=(
            "DeepSeek-V4.1-Flash Deep (high reasoning effort). High-capability deliberative backbone "
            "specialized for hard multi-step algebra, subtle algorithmic debugging, cross-checking "
            "conflicting domain evidence, and final high-stakes group synthesis."
        ),
    ),
    BackboneProfile(
        name=SKIP_TOKEN,
        api_model="",
        thinking_enabled=False,
        reasoning_effort=None,
        default_temperature=0.0,
        max_tokens=0,
        relative_cost=0.0,
        profile_text=(
            "Skip token. Omits an unnecessary proposer slot or deactivates a redundant role node "
            "to save communication tokens when a smaller collaborative structure suffices."
        ),
    ),
]

PROFILE_BY_NAME: Dict[str, BackboneProfile] = {p.name: p for p in MODEL_POOL}
ALL_MODEL_NAMES: List[str] = [p.name for p in MODEL_POOL]
ACTIVE_MODEL_NAMES: List[str] = [p.name for p in MODEL_POOL if p.name != SKIP_TOKEN]
SKIP_INDEX: int = ALL_MODEL_NAMES.index(SKIP_TOKEN)


def get_profile(name: str) -> BackboneProfile:
    if name not in PROFILE_BY_NAME:
        raise KeyError(f"Unknown backbone profile '{name}'. Available: {ALL_MODEL_NAMES}")
    return PROFILE_BY_NAME[name]
