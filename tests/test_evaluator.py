from __future__ import annotations

from hypermas.datasets.evaluator import (
    evaluate_answer,
    extract_code_block,
    extract_intrinsic_signals,
    parse_choice,
    parse_number,
)
from hypermas.datasets.loaders import BenchmarkItem


def test_parse_number_and_choice():
    assert parse_number("[Derivation]\n3*4 = 12\n[Final answer] 12") == 12.0
    assert parse_number("Therefore, the answer is \\boxed{1,250.5}.") == 1250.5
    assert abs(parse_number("Final answer: \\frac{3}{4}") - 0.75) < 1e-9
    assert parse_choice("Checking options...\n[Final answer] C", "ABCD") == "C"
    assert parse_choice("The correct answer is (E).", "ABCDE") == "E"


def test_code_sandbox_evaluation_pass_and_fail():
    item = BenchmarkItem(
        item_id="he_test",
        benchmark="humaneval",
        domain="code",
        query="def add(a: int, b: int) -> int:\n    '''Return sum'''\n",
        answer={
            "entry_point": "add",
            "prompt": "def add(a: int, b: int) -> int:\n    '''Return sum'''\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        },
        answer_type="code",
        metadata={"entry_point": "add"},
    )
    ok_good, _, _ = evaluate_answer(item, "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```")
    ok_bad, _, _ = evaluate_answer(item, "```python\ndef add(a: int, b: int) -> int:\n    return a - b\n```")
    assert ok_good == 1
    assert ok_bad == 0


def test_intrinsic_signals_detect_self_disagreement():
    item = BenchmarkItem("m", "gsm8k", "math", "2+2?", 4.0, "numeric")
    consistent_out = "[Derivation]\n2+2=4\n[Independent check]\n4-2=2, the two derivations do not disagree, so 4\n[Final answer]\n4"
    conflicting_out = "[Derivation]\n2+2=5\n[Independent check]\n4-2=2, derivations disagree, so 4\n[Final answer]\n4"
    s_good = extract_intrinsic_signals(item, consistent_out, finish_reason="stop")
    s_bad = extract_intrinsic_signals(item, conflicting_out, finish_reason="stop")
    assert s_good[2] == 1.0
    assert s_good[4] == 1.0
    assert s_bad[2] == 0.0
    assert s_bad[4] == 0.0
