from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "splits": {"test": "test", "train": "train"},
        "domain": "math",
        "answer_type": "numeric",
    },
    "multiarith": {
        "dataset": "ChilleD/MultiArith",
        "config": "default",
        "splits": {"test": "test", "train": "train"},
        "domain": "math",
        "answer_type": "numeric",
    },
    "svamp": {
        "dataset": "ChilleD/SVAMP",
        "config": "default",
        "splits": {"test": "test", "train": "train"},
        "domain": "math",
        "answer_type": "numeric",
    },
    "aqua": {
        "dataset": "deepmind/aqua_rat",
        "config": "raw",
        "splits": {"test": "test", "train": "train", "validation": "validation"},
        "domain": "math",
        "answer_type": "choice_abcde",
    },
    "mmlu": {
        "dataset": "cais/mmlu",
        "config": "all",
        "splits": {"test": "test", "validation": "validation", "dev": "dev"},
        "domain": "knowledge",
        "answer_type": "choice_abcd",
    },
    "humaneval": {
        "dataset": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "splits": {"test": "test"},
        "domain": "code",
        "answer_type": "code",
    },
    "mbpp": {
        "dataset": "google-research-datasets/mbpp",
        "config": "full",
        "splits": {"test": "test", "train": "train", "validation": "validation"},
        "domain": "code",
        "answer_type": "code",
    },
}


def _mmlu_macro_group(subject: str) -> str:
    s = subject.lower()
    if any(k in s for k in ("math", "algebra", "calculus", "statistics", "physics", "chemistry", "biology", "astronomy", "computer", "machine_learning", "electrical", "engineering", "anatomy")):
        return "STEM"
    if any(k in s for k in ("law", "jurisprudence", "philosophy", "ethics", "moral", "religion", "history", "prehistory", "logic")):
        return "Humanities and Law"
    if any(k in s for k in ("economics", "econometrics", "government", "politics", "geography", "psychology", "sociology", "public_relations", "human_sexuality", "foreign_policy")):
        return "Social Sciences"
    return "Medicine and Professional Studies"


def _infer_mbpp_entry(row: Dict[str, Any]) -> str:
    defs = re.findall(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(", str(row.get("code", "")))
    tests = row.get("test_list") or []
    calls = Counter(re.findall(r"\b([A-Za-z_]\w*)\s*\(", "\n".join(tests)))
    for name, _ in calls.most_common():
        if name in defs:
            return name
    if defs:
        return defs[0]
    for name, _ in calls.most_common():
        if name not in {"assert", "list", "set", "sorted", "tuple", "str", "len", "round", "abs"}:
            return name
    return "solution"


def _infer_mbpp_signature(row: Dict[str, Any], entry: str) -> str:
    m = re.search(rf"(?m)^(\s*def\s+{re.escape(entry)}\s*\([^)]*\)\s*(?:->\s*[^:]+)?:)", str(row.get("code", "")))
    if m:
        return m.group(1).strip()
    return f"def {entry}(*args):"


def _normalize_row(
    benchmark: str,
    row: Dict[str, Any],
    source_dataset: str,
    source_config: str,
    source_split: str,
    source_index: int,
) -> Dict[str, Any]:
    base = {
        "benchmark": benchmark,
        "source_dataset": source_dataset,
        "source_config": source_config,
        "source_split": source_split,
        "source_index": int(source_index),
    }

    if benchmark == "gsm8k":
        ans_str = str(row["answer"])
        gt = float(ans_str.split("####")[-1].strip().replace(",", ""))
        return {
            **base,
            "item_id": f"gsm8k_{source_split}_{source_index}",
            "domain": "math",
            "subject": "word_problem",
            "query": str(row["question"]).strip(),
            "answer": gt,
            "answer_type": "numeric",
            "metadata": {},
        }

    if benchmark == "multiarith":
        q = str(row.get("question") or row.get("sQuestion", "")).strip()
        raw_ans = row.get("final_ans")
        if raw_ans is None and "lSolutions" in row:
            raw_ans = row["lSolutions"][0]
        return {
            **base,
            "item_id": f"multiarith_{source_split}_{source_index}",
            "domain": "math",
            "subject": "arithmetic",
            "query": q,
            "answer": float(str(raw_ans).strip().replace(",", "")),
            "answer_type": "numeric",
            "metadata": {},
        }

    if benchmark == "svamp":
        body = str(row.get("Body", "")).strip()
        ques = str(row.get("Question", "")).strip()
        q = f"{body} {ques}".strip() if (body or ques) else str(row.get("question_concat", "")).strip()
        return {
            **base,
            "item_id": f"svamp_{source_split}_{source_index}",
            "domain": "math",
            "subject": str(row.get("Type", "svamp")).strip() or "svamp",
            "query": q,
            "answer": float(str(row["Answer"]).strip().replace(",", "")),
            "answer_type": "numeric",
            "metadata": {"svamp_id": row.get("ID", "")},
        }

    if benchmark == "aqua":
        opts_raw = row["options"]
        if isinstance(opts_raw, str):
            opts_list = json.loads(opts_raw)
        else:
            opts_list = list(opts_raw)
        opts = "\n".join(str(o).strip() for o in opts_list)
        q = f"{str(row['question']).strip()}\n{opts}"
        return {
            **base,
            "item_id": f"aqua_{source_split}_{source_index}",
            "domain": "math",
            "subject": "algebra_mc",
            "query": q,
            "answer": str(row["correct"]).strip().upper(),
            "answer_type": "choice_abcde",
            "metadata": {},
        }

    if benchmark == "mmlu":
        choices = row["choices"]
        if isinstance(choices, str):
            choices = json.loads(choices)
        ans_raw = str(row["answer"]).strip().upper()
        ans = "ABCD"[int(ans_raw)] if ans_raw in ("0", "1", "2", "3") else ans_raw
        subj = str(row.get("subject", "general")).strip()
        macro = _mmlu_macro_group(subj)
        q = (
            f"MMLU {macro} — {subj.replace('_', ' ')}.\n"
            + str(row["question"]).strip()
            + "\n"
            + "\n".join(f"{letter}. {opt}" for letter, opt in zip("ABCD", choices))
        )
        return {
            **base,
            "item_id": f"mmlu_{source_split}_{source_index}",
            "domain": "knowledge",
            "subject": subj,
            "query": q,
            "answer": ans,
            "answer_type": "choice_abcd",
            "metadata": {"macro_group": macro},
        }

    if benchmark == "humaneval":
        tid = str(row["task_id"])
        prompt = str(row["prompt"])
        entry = str(row["entry_point"])
        test_code = str(row["test"])
        return {
            **base,
            "item_id": tid,
            "domain": "code",
            "subject": "python_function",
            "query": prompt,
            "answer": {"entry_point": entry, "test": test_code, "prompt": prompt},
            "answer_type": "code",
            "metadata": {"entry_point": entry, "task_id": tid},
        }

    if benchmark == "mbpp":
        tid = int(row["task_id"])
        entry = _infer_mbpp_entry(row)
        sig = _infer_mbpp_signature(row, entry)
        prompt = f'{sig}\n    """{str(row["text"]).strip()}"""\n'
        setup = str(row.get("test_setup_code") or "").strip()
        tests = row["test_list"]
        if isinstance(tests, str):
            tests = json.loads(tests)
        tests_str = "\n".join(tests)
        full_test = f"{setup}\n{tests_str}\n" if setup else f"{tests_str}\n"
        return {
            **base,
            "item_id": f"mbpp_{source_split}_{tid}",
            "domain": "code",
            "subject": "python_function",
            "query": prompt,
            "answer": {"entry_point": entry, "test": full_test, "prompt": prompt, "is_mbpp": True},
            "answer_type": "code",
            "metadata": {"entry_point": entry, "task_id": tid},
        }

    raise ValueError(f"Unsupported benchmark: {benchmark}")


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    limit: int = 0,
    stride: int = 1,
    timeout: float = 30.0,
) -> Tuple[List[Tuple[int, Dict[str, Any]]], int]:
    collected: List[Tuple[int, Dict[str, Any]]] = []
    total_rows = 0
    page_size = 100
    offset = 0
    jump_mode = stride > page_size
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        while True:
            if jump_mode:
                fetch_len = 1
            else:
                fetch_len = page_size
                if limit > 0 and stride == 1:
                    remaining = limit - len(collected)
                    if remaining <= 0:
                        break
                    fetch_len = min(page_size, remaining)
            last_err: Optional[Exception] = None
            data: Dict[str, Any] = {}
            for attempt in range(4):
                try:
                    resp = client.get(
                        HF_ROWS_URL,
                        params={
                            "dataset": dataset,
                            "config": config,
                            "split": split,
                            "offset": offset,
                            "length": fetch_len,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            if not data:
                raise RuntimeError(f"Failed fetching {dataset}/{config}/{split} at offset {offset}: {last_err}")

            total_rows = int(data.get("num_rows_total", 0))
            rows = data.get("rows", [])
            if not rows:
                break
            for entry in rows:
                idx = int(entry["row_idx"])
                if jump_mode or stride <= 1 or (idx % stride == 0):
                    collected.append((idx, entry["row"]))
                    if limit > 0 and len(collected) >= limit:
                        return collected, total_rows
            offset += stride if jump_mode else len(rows)
            if offset >= total_rows:
                break
    return collected, total_rows


def load_from_local(
    local_path: Path,
    benchmark: str,
    limit: int = 0,
) -> List[Dict[str, Any]]:
    raw_rows: List[Dict[str, Any]] = []
    if local_path.suffix.lower() == ".csv":
        with local_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    elif local_path.suffix.lower() == ".jsonl":
        with local_path.open("r", encoding="utf-8") as f:
            raw_rows = [json.loads(line) for line in f if line.strip()]
    elif local_path.suffix.lower() == ".json":
        obj = json.loads(local_path.read_text(encoding="utf-8"))
        raw_rows = obj if isinstance(obj, list) else obj.get("rows", [])
    else:
        raise ValueError(f"Unsupported file format: {local_path.suffix}")

    if limit > 0:
        raw_rows = raw_rows[:limit]

    normalized = []
    for idx, row in enumerate(raw_rows):
        if "query" in row and "answer" in row and "answer_type" in row:
            rec = dict(row)
            rec.setdefault("benchmark", benchmark)
            rec.setdefault("source_dataset", f"local:{local_path.name}")
            rec.setdefault("source_config", "local")
            rec.setdefault("source_split", "local")
            rec.setdefault("source_index", idx)
            normalized.append(rec)
        else:
            normalized.append(
                _normalize_row(
                    benchmark=benchmark,
                    row=row,
                    source_dataset=f"local:{local_path.name}",
                    source_config="local",
                    source_split="local",
                    source_index=idx,
                )
            )
    return normalized


def write_jsonl(path: Path, items: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + ("\n" if items else "")
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real public benchmark datasets from HuggingFace or convert local CSV/JSONL files.")
    parser.add_argument("--benchmarks", nargs="+", choices=list(DATASET_SPECS.keys()), default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output", default="data/full")
    parser.add_argument("--from-local", default="")
    parser.add_argument("--benchmark", default="")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"datasets": {}}

    if args.from_local:
        if not args.benchmark:
            raise SystemExit("--benchmark is required when using --from-local")
        items = load_from_local(Path(args.from_local), args.benchmark, limit=args.limit)
        out_file = out_dir / f"{args.benchmark}.jsonl"
        sha = write_jsonl(out_file, items)
        manifest["datasets"][args.benchmark] = {
            "file": out_file.name,
            "source_dataset": f"local:{Path(args.from_local).name}",
            "source_split": "local",
            "count": len(items),
            "sha256": sha,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[local] {args.benchmark}: wrote {len(items)} items -> {out_file}")
        return

    targets = list(DATASET_SPECS.keys()) if args.all else (args.benchmarks or ["gsm8k"])
    for bname in targets:
        spec = DATASET_SPECS[bname]
        split_name = spec["splits"].get(args.split, "test")
        step = args.stride
        if bname == "mmlu" and args.limit > 0 and args.stride == 1 and args.limit < 500:
            step = max(1, 14042 // args.limit)
        rows, total = fetch_hf_rows(
            dataset=spec["dataset"],
            config=spec["config"],
            split=split_name,
            limit=args.limit,
            stride=step,
        )
        items = [
            _normalize_row(
                benchmark=bname,
                row=row,
                source_dataset=spec["dataset"],
                source_config=spec["config"],
                source_split=split_name,
                source_index=idx,
            )
            for idx, row in rows
        ]
        suffix = "" if args.split == "test" else f"_{args.split}"
        out_file = out_dir / f"{bname}{suffix}.jsonl"
        sha = write_jsonl(out_file, items)
        manifest["datasets"][f"{bname}{suffix}"] = {
            "file": out_file.name,
            "source_dataset": spec["dataset"],
            "source_config": spec["config"],
            "source_split": split_name,
            "source_total_rows": total,
            "sampled_count": len(items),
            "source_indices": [it["source_index"] for it in items],
            "sha256": sha,
        }
        print(
            f"[hf] {bname:10s} ({spec['dataset']} [{split_name}]): "
            f"wrote {len(items):5d} / {total:5d} items -> {out_file}"
        )

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    main()
