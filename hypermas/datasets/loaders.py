from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BenchmarkItem:
    item_id: str
    benchmark: str
    domain: str
    query: str
    answer: Any
    answer_type: str
    subject: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _infer_mbpp_entry(row: Dict[str, Any]) -> str:
    defs = re.findall(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(", row["code"])
    calls = Counter(re.findall(r"\b([A-Za-z_]\w*)\s*\(", "\n".join(row["test_list"])))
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
    m = re.search(rf"(?m)^(\s*def\s+{re.escape(entry)}\s*\([^)]*\)\s*(?:->\s*[^:]+)?:)", row["code"])
    if m:
        return m.group(1).strip()
    return f"def {entry}(*args):"


class DatasetHub:
    def __init__(self, data_dir: str | Path, seed: int = 42) -> None:
        self.root = Path(data_dir)
        self.seed = seed

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        raw = path.read_bytes()
        return [json.loads(line) for line in raw.split(b"\n") if line.strip()]

    def _load_standard_jsonl(self, filename: str, limit: int = 0) -> Optional[List[BenchmarkItem]]:
        path = self.root / filename
        if not path.exists():
            return None
        rows = self._read_jsonl(path)
        if not rows or "query" not in rows[0] or "answer_type" not in rows[0]:
            return None
        items = []
        for r in rows:
            meta = dict(r.get("metadata") or {})
            for pk in ("source_dataset", "source_config", "source_split", "source_index"):
                if pk in r:
                    meta[pk] = r[pk]
            items.append(
                BenchmarkItem(
                    item_id=str(r["item_id"]),
                    benchmark=str(r["benchmark"]),
                    domain=str(r["domain"]),
                    query=str(r["query"]),
                    answer=r["answer"],
                    answer_type=str(r["answer_type"]),
                    subject=str(r.get("subject", "")),
                    metadata=meta,
                )
            )
        if limit > 0 and limit < len(items):
            if items[0].benchmark == "mmlu":
                return self._stratified_sample(items, limit, seed=self.seed)
            rng = random.Random(self.seed)
            idx = list(range(len(items)))
            rng.shuffle(idx)
            items = [items[i] for i in idx[:limit]]
        return items

    def load_gsm8k_test(self, limit: int = 0) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("gsm8k.jsonl", limit=limit)
        if std is not None:
            return std
        rows = self._read_jsonl(self.root / "test.jsonl")
        items = []
        for i, r in enumerate(rows):
            gt = float(r["answer"].split("####")[-1].strip().replace(",", ""))
            items.append(
                BenchmarkItem(
                    item_id=f"gsm8k_test_{i}",
                    benchmark="gsm8k",
                    domain="math",
                    query=r["question"].strip(),
                    answer=gt,
                    answer_type="numeric",
                    subject="word_problem",
                )
            )
        if limit > 0:
            rng = random.Random(self.seed)
            idx = list(range(len(items)))
            rng.shuffle(idx)
            items = [items[i] for i in idx[:limit]]
        return items

    def load_multiarith(self, limit: int = 0) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("multiarith.jsonl", limit=limit)
        if std is not None:
            return std
        rows = json.loads((self.root / "multi.json").read_text(encoding="utf-8"))
        items = []
        for i, r in enumerate(rows):
            items.append(
                BenchmarkItem(
                    item_id=f"multiarith_{i}",
                    benchmark="multiarith",
                    domain="math",
                    query=r["sQuestion"].strip(),
                    answer=float(r["lSolutions"][0]),
                    answer_type="numeric",
                    subject="arithmetic",
                )
            )
        if limit > 0:
            rng = random.Random(self.seed)
            idx = list(range(len(items)))
            rng.shuffle(idx)
            items = [items[i] for i in idx[:limit]]
        return items

    def load_svamp(self, limit: int = 0) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("svamp.jsonl", limit=limit)
        if std is not None:
            return std
        rows = json.loads((self.root / "svamp.json").read_text(encoding="utf-8"))
        items = []
        for i, r in enumerate(rows):
            q = f"{r['Body'].strip()} {r['Question'].strip()}"
            items.append(
                BenchmarkItem(
                    item_id=f"svamp_{i}",
                    benchmark="svamp",
                    domain="math",
                    query=q,
                    answer=float(r["Answer"]),
                    answer_type="numeric",
                    subject="svamp",
                )
            )
        if limit > 0:
            rng = random.Random(self.seed)
            idx = list(range(len(items)))
            rng.shuffle(idx)
            items = [items[i] for i in idx[:limit]]
        return items

    def load_aqua(self, limit: int = 0) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("aqua.jsonl", limit=limit)
        if std is not None:
            return std
        rows = self._read_jsonl(self.root / "aqua.json")
        items = []
        for i, r in enumerate(rows):
            opts = "\n".join(str(o).strip() for o in r["options"])
            q = f"{r['question'].strip()}\n{opts}"
            items.append(
                BenchmarkItem(
                    item_id=f"aqua_{i}",
                    benchmark="aqua",
                    domain="math",
                    query=q,
                    answer=str(r["correct"]).strip().upper(),
                    answer_type="choice_abcde",
                    subject="algebra_mc",
                )
            )
        if limit > 0:
            rng = random.Random(self.seed)
            idx = list(range(len(items)))
            rng.shuffle(idx)
            items = [items[i] for i in idx[:limit]]
        return items

    def load_math_train_val(
        self, n_train: int = 240, n_val: int = 80
    ) -> Tuple[List[BenchmarkItem], List[BenchmarkItem]]:
        test_hashes = set()
        for loader in (self.load_gsm8k_test, self.load_multiarith, self.load_svamp, self.load_aqua):
            try:
                for it in loader():
                    test_hashes.add(_norm_text(it.query))
            except FileNotFoundError:
                pass

        std_train = self._load_standard_jsonl("gsm8k_train.jsonl")
        if std_train is not None:
            pool = [it for it in std_train if _norm_text(it.query) not in test_hashes]
        else:
            rows = self._read_jsonl(self.root / "train.jsonl")
            pool = []
            for i, r in enumerate(rows):
                q = r["question"].strip()
                if _norm_text(q) in test_hashes:
                    continue
                gt = float(r["answer"].split("####")[-1].strip().replace(",", ""))
                pool.append(
                    BenchmarkItem(
                        item_id=f"gsm8k_train_{i}",
                        benchmark="gsm8k",
                        domain="math",
                        query=q,
                        answer=gt,
                        answer_type="numeric",
                        subject="word_problem",
                    )
                )
        rng = random.Random(self.seed)
        rng.shuffle(pool)
        train_items = pool[:n_train]
        val_items = pool[n_train : n_train + n_val]
        return train_items, val_items

    def _mmlu_macro_group(self, subject: str) -> str:
        s = subject.lower()
        if any(k in s for k in ("math", "algebra", "calculus", "statistics", "physics", "chemistry", "biology", "astronomy", "computer", "machine_learning", "electrical", "engineering", "anatomy")):
            return "STEM"
        if any(k in s for k in ("law", "jurisprudence", "philosophy", "ethics", "moral", "religion", "history", "prehistory", "logic")):
            return "Humanities and Law"
        if any(k in s for k in ("economics", "econometrics", "government", "politics", "geography", "psychology", "sociology", "public_relations", "human_sexuality", "foreign_policy")):
            return "Social Sciences"
        return "Medicine and Professional Studies"

    def _load_mmlu_parquet(self, filename: str, split_name: str) -> List[BenchmarkItem]:
        import pyarrow.parquet as pq

        path = self.root / filename
        cols = ["question", "choices", "answer", "subject"]
        table = pq.read_table(path, columns=cols)
        items: List[BenchmarkItem] = []
        for i, r in enumerate(table.to_pylist()):
            opts = r["choices"]
            ans_raw = str(r["answer"]).strip().upper()
            ans = "ABCD"[int(ans_raw)] if ans_raw in ("0", "1", "2", "3") else ans_raw
            subj = str(r.get("subject", "general")).strip()
            subj_pretty = subj.replace("_", " ")
            macro = self._mmlu_macro_group(subj)
            q = (
                f"MMLU {macro} — {subj_pretty}.\n"
                + r["question"].strip()
                + "\n"
                + "\n".join(f"{letter}. {opt}" for letter, opt in zip("ABCD", opts))
            )
            items.append(
                BenchmarkItem(
                    item_id=f"mmlu_{split_name}_{i}",
                    benchmark="mmlu",
                    domain="knowledge",
                    query=q,
                    answer=ans,
                    answer_type="choice_abcd",
                    subject=subj,
                )
            )
        return items

    def load_mmlu_train_val(
        self, n_train: int = 280, n_val: int = 100
    ) -> Tuple[List[BenchmarkItem], List[BenchmarkItem]]:
        val_std = self._load_standard_jsonl("mmlu_validation.jsonl")
        dev_std = self._load_standard_jsonl("mmlu_dev.jsonl")
        val_rows = val_std if val_std is not None else self._load_mmlu_parquet("mmlu-validation.parquet", "valsrc")
        dev_rows = dev_std if dev_std is not None else self._load_mmlu_parquet("mmlu-dev.parquet", "dev")
        train_items = self._stratified_sample(val_rows, n_train, seed=self.seed)
        val_items = self._stratified_sample(dev_rows, n_val, seed=self.seed + 1)
        return train_items, val_items

    def load_mmlu_test(self, limit: int = 570) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("mmlu.jsonl", limit=limit)
        if std is not None:
            return std
        all_rows = self._load_mmlu_parquet("mmlu-test.parquet", "test")
        if limit <= 0 or limit >= len(all_rows):
            return all_rows
        return self._stratified_sample(all_rows, limit, seed=self.seed)

    @staticmethod
    def _stratified_sample(items: List[BenchmarkItem], limit: int, seed: int) -> List[BenchmarkItem]:
        if limit <= 0 or limit >= len(items):
            return list(items)
        rng = random.Random(seed)
        by_subj: Dict[str, List[BenchmarkItem]] = defaultdict(list)
        for it in items:
            by_subj[it.subject].append(it)
        for subj in by_subj:
            rng.shuffle(by_subj[subj])

        subjects = sorted(by_subj.keys())
        selected: List[BenchmarkItem] = []
        round_idx = 0
        while len(selected) < limit:
            added = False
            for s in subjects:
                if round_idx < len(by_subj[s]):
                    selected.append(by_subj[s][round_idx])
                    added = True
                    if len(selected) >= limit:
                        break
            if not added:
                break
            round_idx += 1
        return selected

    def load_humaneval_test(self, limit: int = 0) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("humaneval.jsonl", limit=limit)
        if std is not None:
            return std
        rows = self._read_jsonl(self.root / "he.jsonl")
        items: List[BenchmarkItem] = []
        for r in rows:
            tid = str(r["task_id"])
            prompt = str(r["prompt"])
            entry = str(r["entry_point"])
            test_code = str(r["test"])
            items.append(
                BenchmarkItem(
                    item_id=tid,
                    benchmark="humaneval",
                    domain="code",
                    query=prompt,
                    answer={"entry_point": entry, "test": test_code, "prompt": prompt},
                    answer_type="code",
                    subject="python_function",
                    metadata={"entry_point": entry},
                )
            )
        if limit > 0:
            items = items[:limit]
        return items

    def load_code_train_val(
        self, n_train: int = 180, n_val: int = 60
    ) -> Tuple[List[BenchmarkItem], List[BenchmarkItem]]:
        he_prompts = set()
        try:
            for it in self.load_humaneval_test():
                he_prompts.add(_norm_text(it.metadata.get("entry_point", "")))
        except FileNotFoundError:
            pass

        tr_std = self._load_standard_jsonl("mbpp_train.jsonl")
        va_std = self._load_standard_jsonl("mbpp_validation.jsonl")
        if tr_std is not None and va_std is not None:
            train_pool = [it for it in tr_std if _norm_text(it.metadata.get("entry_point", "")) not in he_prompts]
            val_pool = [it for it in va_std if _norm_text(it.metadata.get("entry_point", "")) not in he_prompts]
        else:
            rows = self._read_jsonl(self.root / "mbpp.jsonl")
            train_pool = []
            val_pool = []
            for r in rows:
                tid = int(r["task_id"])
                entry = _infer_mbpp_entry(r)
                if _norm_text(entry) in he_prompts:
                    continue
                sig = _infer_mbpp_signature(r, entry)
                prompt = (
                    f"{sig}\n"
                    f'    """{r["text"].strip()}"""\n'
                )
                setup = (r.get("test_setup_code") or "").strip()
                tests = "\n".join(r["test_list"])
                full_test = f"{setup}\n{tests}\n" if setup else f"{tests}\n"
                item = BenchmarkItem(
                    item_id=f"mbpp_{tid}",
                    benchmark="mbpp",
                    domain="code",
                    query=prompt,
                    answer={"entry_point": entry, "test": full_test, "prompt": prompt, "is_mbpp": True},
                    answer_type="code",
                    subject="python_function",
                    metadata={"entry_point": entry, "task_id": tid},
                )
                if 601 <= tid <= 974:
                    train_pool.append(item)
                elif 511 <= tid <= 600:
                    val_pool.append(item)

        rng = random.Random(self.seed)
        rng.shuffle(train_pool)
        rng.shuffle(val_pool)
        return train_pool[:n_train], val_pool[:n_val]

    def load_mbpp_ood_test(self, limit: int = 150) -> List[BenchmarkItem]:
        std = self._load_standard_jsonl("mbpp.jsonl", limit=limit)
        if std is not None:
            return std
        rows = self._read_jsonl(self.root / "mbpp.jsonl")
        pool: List[BenchmarkItem] = []
        for r in rows:
            tid = int(r["task_id"])
            if not (11 <= tid <= 510):
                continue
            entry = _infer_mbpp_entry(r)
            sig = _infer_mbpp_signature(r, entry)
            prompt = f'{sig}\n    """{r["text"].strip()}"""\n'
            setup = (r.get("test_setup_code") or "").strip()
            tests = "\n".join(r["test_list"])
            full_test = f"{setup}\n{tests}\n" if setup else f"{tests}\n"
            pool.append(
                BenchmarkItem(
                    item_id=f"mbpp_test_{tid}",
                    benchmark="mbpp",
                    domain="code",
                    query=prompt,
                    answer={"entry_point": entry, "test": full_test, "prompt": prompt, "is_mbpp": True},
                    answer_type="code",
                    subject="python_function",
                    metadata={"entry_point": entry, "task_id": tid},
                )
            )
        rng = random.Random(self.seed)
        rng.shuffle(pool)
        return pool[:limit] if limit > 0 else pool
