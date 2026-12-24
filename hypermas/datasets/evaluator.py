from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from hypermas.datasets.loaders import BenchmarkItem


def _clean_text(text: str) -> str:
    if not text:
        return ""

    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.replace("**", "").strip()


def parse_number(text: str) -> Optional[float]:

    cleaned = _clean_text(text)
    if not cleaned:
        return None


    parts = re.split(
        r"(?i)\[final answer\]|####|final\s+answer\s*(?:is|:)|therefore,?\s+the\s+answer\s+is",
        cleaned,
    )
    tail = parts[-1].strip() if len(parts) > 1 else cleaned


    boxes = re.findall(r"\\boxed\{([^{}]+)\}", tail)
    if boxes:
        tail = boxes[-1]
    else:
        all_boxes = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
        if all_boxes and len(parts) == 1:
            tail = all_boxes[-1]


    tail = re.sub(r"(?<=\d),(?=\d{3}\b)", "", tail)
    tail = tail.replace("\u2212", "-").replace("$", "").replace("%", "")
    tail = re.sub(r"\\(?:d?frac)\{\s*(-?\d+(?:\.\d+)?)\s*\}\{\s*(-?\d+(?:\.\d+)?)\s*\}", r"\1/\2", tail)

    matches = re.findall(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*-?\d+(?:\.\d+)?)?", tail)
    if not matches and len(parts) > 1:

        cleaned_norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned).replace("\u2212", "-")
        matches = re.findall(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*-?\d+(?:\.\d+)?)?", cleaned_norm)
    if not matches:
        return None

    raw = matches[-1].replace(" ", "")
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            den = float(den_s)
            if abs(den) < 1e-12:
                return None
            val = float(num_s) / den
        except ValueError:
            return None
    else:
        try:
            val = float(raw)
        except ValueError:
            return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def parse_choice(text: str, valid_letters: str = "ABCD") -> Optional[str]:

    cleaned = _clean_text(text)
    if not cleaned:
        return None

    parts = re.split(
        r"(?i)\[final answer\]|####|final\s+answer\s*(?:is|:)|correct\s+answer\s*(?:is|:)|the\s+answer\s+is",
        cleaned,
    )
    tail = parts[-1].strip() if len(parts) > 1 else cleaned

    boxes = re.findall(r"\\boxed\{([^{}]+)\}", tail)
    if boxes:
        tail = boxes[-1].strip()


    cls = f"[{valid_letters}]"
    explicit = re.findall(rf"(?i)(?:option\s+|choice\s+|\()?({cls})(?:\)|\.|\b)", tail)
    if explicit:

        if len(parts) > 1:
            first_line = tail.splitlines()[0].strip() if tail.splitlines() else tail
            m_first = re.search(rf"\b({cls})\b", first_line.upper())
            if m_first:
                return m_first.group(1)
        return explicit[-1].upper()


    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        m = re.findall(rf"\b({cls})\b", ln.upper())
        if m:
            return m[-1]
    return None


def extract_code_block(text: str, entry_point: str = "") -> str:

    cleaned = _clean_text(text)
    if not cleaned:
        return ""


    final_split = re.split(r"(?i)\[final code\]|\[final implementation\]|\[final answer\]", cleaned)
    search_region = final_split[-1] if len(final_split) > 1 else cleaned

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", search_region, flags=re.DOTALL | re.IGNORECASE)
    if not blocks and len(final_split) > 1:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)

    if blocks:
        if entry_point:

            for blk in reversed(blocks):
                if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", blk):
                    return blk.strip()
        return blocks[-1].strip()


    m = re.search(r"(?m)^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+\s*\()", search_region)
    if m:
        return search_region[m.start() :].strip()
    return search_region.strip()


_SANDBOX_PREAMBLE = """
import resource, signal, sys
try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
except Exception:
    pass
"""


def run_python_sandbox(code: str, timeout_s: float = 4.0) -> Tuple[bool, str, str]:

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        script_path = f.name
        f.write(_SANDBOX_PREAMBLE + "\n" + code)

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", script_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        ok = proc.returncode == 0
        return ok, (proc.stdout or "")[:1500], (proc.stderr or "")[:1500]
    except subprocess.TimeoutExpired:
        return False, "", "TimeoutExpired"
    except Exception as e:
        return False, "", str(e)
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def evaluate_code_solution(code: str, answer_spec: Dict[str, Any], timeout_s: float = 4.0) -> Tuple[bool, str]:

    entry = answer_spec["entry_point"]
    prompt = answer_spec.get("prompt", "")
    test_code = answer_spec["test"]
    is_mbpp = bool(answer_spec.get("is_mbpp", False))

    extracted = extract_code_block(code, entry_point=entry)
    if not extracted:
        return False, "empty_code"


    if re.search(rf"(?m)^\s*def\s+{re.escape(entry)}\s*\(", extracted):

        prompt_imports = "\n".join(
            ln for ln in prompt.splitlines() if re.match(r"^\s*(?:from\s+\S+\s+import|import\s+\S+)", ln)
        )
        program = f"{prompt_imports}\n\n{extracted}\n"
    else:

        lines = extracted.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            indented = "\n".join("    " + ln for ln in lines)
        else:
            indented = extracted
        program = f"{prompt}\n{indented}\n"

    if is_mbpp:
        harness = f"{program}\n{test_code}\n"
    else:
        harness = f"{program}\n{test_code}\ncheck({entry})\n"

    ok, out, err = run_python_sandbox(harness, timeout_s=timeout_s)
    return ok, ("ok" if ok else (err.splitlines()[-1] if err.splitlines() else "runtime_error"))


def evaluate_answer(item: BenchmarkItem, raw_output: str) -> Tuple[int, Any, str]:

    if item.answer_type == "numeric":
        pred = parse_number(raw_output)
        gt = float(item.answer)
        if pred is None:
            return 0, None, "parse_failed"
        ok = int(abs(pred - gt) < 1e-6 or (abs(gt) > 1e-6 and abs(pred - gt) / max(1.0, abs(gt)) < 1e-7))
        return ok, pred, "ok" if ok else f"pred={pred}_gt={gt}"

    if item.answer_type == "choice_abcde":
        pred = parse_choice(raw_output, "ABCDE")
        ok = int(pred == str(item.answer).upper())
        return ok, pred, "ok" if ok else f"pred={pred}_gt={item.answer}"

    if item.answer_type == "choice_abcd":
        pred = parse_choice(raw_output, "ABCD")
        ok = int(pred == str(item.answer).upper())
        return ok, pred, "ok" if ok else f"pred={pred}_gt={item.answer}"

    if item.answer_type == "code":
        ok_b, info = evaluate_code_solution(raw_output, item.answer)
        return int(ok_b), extract_code_block(raw_output, item.answer["entry_point"]), info

    raise ValueError(f"Unsupported answer_type: {item.answer_type}")


def extract_intrinsic_signals(
    item: BenchmarkItem,
    raw_output: str,
    finish_reason: str = "stop",
    use_sandbox: bool = True,
) -> List[float]:

    cleaned = _clean_text(raw_output)
    clean_stop = 1.0 if (finish_reason == "stop" and len(cleaned) > 10) else 0.0
    length_norm = min(1.0, len(cleaned) / 2500.0)
    lower = cleaned.lower()


    lower_pos = re.sub(
        r"\b(?:no|not|never|without|zero|neither|don't|do not|does not|did not)\s+(?:\w+\s+){0,2}"
        r"(?:disagree\w*|conflict\w*|contradict\w*|discrepanc\w*|error\w*|issue\w*|bug\w*)",
        " ",
        lower,
    )
    uncertainty_phrases = (
        "unresolved conflict",
        "conflict remains",
        "derivations disagree",
        "two routes disagree",
        "not sure",
        "cannot determine",
        "unable to verify",
        "assertionerror",
        "test failed",
    )
    no_conflict = 0.0 if any(p in lower_pos for p in uncertainty_phrases) else 1.0

    if item.answer_type in ("numeric", "choice_abcde"):
        has_deriv = bool(re.search(r"(?i)(?:\[derivation\]|^\s*derivation\s*:)", cleaned, re.MULTILINE))
        has_check = bool(
            re.search(r"(?i)(?:\[(?:independent check|check|verification)\]|^\s*(?:independent check|verification)\s*:)", cleaned, re.MULTILINE)
        )
        has_section = 1.0 if (has_deriv and has_check) else (0.5 if has_check else 0.0)


        parser = (
            (lambda s: parse_choice(s, "ABCDE"))
            if item.answer_type == "choice_abcde"
            else parse_number
        )
        final_ans = parser(cleaned)
        format_valid = 1.0 if final_ans is not None else 0.0

        self_consistent = 0.75 if format_valid > 0.5 else 0.0
        if has_deriv and has_check and final_ans is not None:
            m_d = re.search(
                r"(?is)(?:\[derivation\]|derivation\s*:)(.*?)(?:\[(?:independent check|check|verification)\]|(?:independent check|verification)\s*:)",
                cleaned,
            )
            m_c = re.search(
                r"(?is)(?:\[(?:independent check|check|verification)\]|(?:independent check|verification)\s*:)(.*?)(?:\[final answer\]|final answer\s*:)",
                cleaned,
            )
            a_d = parser(m_d.group(1)) if m_d else None
            a_c = parser(m_c.group(1)) if m_c else None
            if a_d is not None and a_c is not None:
                if isinstance(final_ans, float) and isinstance(a_d, float) and isinstance(a_c, float):
                    agree = abs(a_d - a_c) < 1e-6 and abs(a_c - final_ans) < 1e-6
                else:
                    agree = (a_d == a_c == final_ans)
                self_consistent = 1.0 if agree else 0.0
            elif a_c is not None:
                agree = (
                    abs(a_c - final_ans) < 1e-6
                    if isinstance(final_ans, float) and isinstance(a_c, float)
                    else (a_c == final_ans)
                )
                self_consistent = 0.95 if agree else 0.1
        return [clean_stop, format_valid, self_consistent, has_section, no_conflict, length_norm]

    if item.answer_type == "choice_abcd":
        has_init = bool(re.search(r"(?i)(?:\[(?:initial answer|route 1)\]|initial answer\s*:)", cleaned))
        has_second = bool(re.search(r"(?i)(?:\[(?:second evidence[^\]]*|route 2|conflict check)\]|second evidence)", cleaned))
        has_section = 1.0 if (has_init and has_second) else (0.5 if has_second else 0.0)

        final_ans = parse_choice(cleaned, "ABCD")
        format_valid = 1.0 if final_ans is not None else 0.0

        self_consistent = 0.8 if (format_valid > 0.5 and no_conflict > 0.5) else 0.0
        if has_init and final_ans is not None:
            m1 = re.search(
                r"(?is)(?:\[(?:initial answer|route 1)\]|initial answer\s*:)(.*?)(?:\[(?:second evidence[^\]]*|route 2|conflict check|final answer)\]|second evidence|conflict check\s*:|final answer\s*:)",
                cleaned,
            )
            a1 = parse_choice(m1.group(1), "ABCD") if m1 else None

            m_conf = re.search(
                r"(?is)(?:\[conflict check\]|conflict check\s*:)(.*?)(?:\[final answer\]|final answer\s*:|$)",
                cleaned,
            )
            conf_text = m_conf.group(1).lower() if m_conf else ""
            conf_pos = re.sub(
                r"\b(?:no|not|none|never|without|zero|resolved|neither)\s+(?:\w+\s+){0,2}"
                r"(?:conflict\w*|disagree\w*|contradict\w*|discrepanc\w*|issue\w*)",
                " ",
                conf_text,
            )
            explicit_conflict = any(
                p in conf_pos for p in ("unresolved", "conflict remains", "disagree", "contradict", "uncertain")
            )
            if explicit_conflict:
                no_conflict = 0.0
            if a1 is not None:
                if a1 == final_ans and not explicit_conflict:
                    self_consistent = 1.0
                elif a1 != final_ans:

                    self_consistent = 0.35
                else:
                    self_consistent = 0.1
        return [clean_stop, format_valid, self_consistent, has_section, no_conflict, length_norm]

    if item.answer_type == "code":
        entry = item.metadata.get("entry_point", "")
        code = extract_code_block(cleaned, entry_point=entry)
        syntax_ok = False
        has_entry = False
        if code:
            try:
                ast.parse(code)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
            has_entry = bool(not entry or re.search(rf"\bdef\s+{re.escape(entry)}\b", code))
        format_valid = 1.0 if (syntax_ok and has_entry) else 0.0


        if re.search(r"(?i)\[self-tests?\]", cleaned):
            test_region = re.split(r"(?i)\[self-tests?\]", cleaned)[-1]
        else:
            test_region = cleaned
        raw_asserts = re.findall(r"(?m)^[ \t]*(assert\s+.+)$", test_region)
        assert_lines = [
            ln.strip() for ln in raw_asserts
            if (not entry or re.search(rf"\b{re.escape(entry)}\s*\(", ln))
        ]
        has_section = 1.0 if assert_lines else 0.0

        self_consistent = 0.75 if format_valid > 0.5 else 0.0
        if format_valid > 0.5 and assert_lines and use_sandbox:
            prompt_imports = "\n".join(
                ln for ln in item.query.splitlines()
                if re.match(r"^\s*(?:from\s+\S+\s+import|import\s+\S+)", ln)
            )
            self_test_code = f"{prompt_imports}\n\n{code}\n\n" + "\n".join(assert_lines[:8]) + "\n"
            ok_self, _, _ = run_python_sandbox(self_test_code, timeout_s=3.0)
            self_consistent = 1.0 if ok_self else 0.0
        return [clean_stop, format_valid, self_consistent, has_section, no_conflict, length_norm]

    return [clean_stop, 0.5, 0.5, 0.0, no_conflict, length_norm]
