from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from hypermas.config import HyperMASConfig
from hypermas.datasets.loaders import DatasetHub
from hypermas.embeddings import FrozenSentenceEncoder
from baselines.methods import run_baseline_benchmark
from hypermas.engine.executor import HyperMASExecutor, HyperMASPolicy
from hypermas.engine.trainer import HyperMASTrainer
from hypermas.llm.client import AsyncDeepSeekClient
from hypermas.server import run_http_server
from hypermas.skills.bank import SkillBank


def _load_domain_splits(hub: DatasetHub, domain: str, cfg: HyperMASConfig):
    n_p1 = cfg.training.phase1_steps.get(domain, 100)
    n_p2 = cfg.training.phase2_steps.get(domain, 100)
    n_val = cfg.training.val_size.get(domain, 60)
    if domain == "math":
        return hub.load_math_train_val(n_train=n_p1 + n_p2, n_val=n_val)
    if domain == "code":
        return hub.load_code_train_val(n_train=n_p1 + n_p2, n_val=n_val)
    if domain == "knowledge":
        return hub.load_mmlu_train_val(n_train=n_p1 + n_p2, n_val=n_val)
    raise ValueError(f"Unknown domain: {domain}")


def _load_benchmark(hub: DatasetHub, benchmark: str, limit: int = 0):
    b = benchmark.lower()
    if b == "gsm8k":
        return hub.load_gsm8k_test(limit=limit)
    if b == "multiarith":
        return hub.load_multiarith(limit=limit)
    if b == "svamp":
        return hub.load_svamp(limit=limit)
    if b == "aqua":
        return hub.load_aqua(limit=limit)
    if b == "mmlu":
        return hub.load_mmlu_test(limit=limit)
    if b == "humaneval":
        return hub.load_humaneval_test(limit=limit)
    if b in ("mbpp", "mbpp_ood"):
        return hub.load_mbpp_ood_test(limit=limit or 150)
    raise ValueError(f"Unknown benchmark: {benchmark}")


async def _cmd_train(args: argparse.Namespace) -> None:
    cfg = HyperMASConfig.from_yaml(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    out_dir = Path(args.output or cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hub = DatasetHub(cfg.data_dir, seed=cfg.seed)
    encoder = FrozenSentenceEncoder(cfg.embedding.model_path, dim=cfg.embedding.dim, device=cfg.embedding.device)
    async with AsyncDeepSeekClient(cfg.llm) as llm:
        for domain in args.domains:
            train_items, val_items = _load_domain_splits(hub, domain, cfg)
            trainer = HyperMASTrainer(cfg, llm, encoder)
            summary = await trainer.train_domain(
                domain=domain,
                train_items=train_items,
                val_items=val_items,
                batch_size=args.batch_size,
                phase1_override=args.phase1_steps,
                phase2_override=args.phase2_steps,
            )
            ckpt_dir = out_dir / "checkpoints" / domain
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            trainer.policy.save(ckpt_dir / "policy.pt")
            trainer.bank.save(ckpt_dir / "skill_bank.json")
            (ckpt_dir / "train_summary.json").write_text(
                json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"Saved {domain} checkpoint & skill bank to {ckpt_dir}")


async def _cmd_eval(args: argparse.Namespace) -> None:
    cfg = HyperMASConfig.from_yaml(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    out_dir = Path(args.output or cfg.output_dir)
    hub = DatasetHub(cfg.data_dir, seed=cfg.seed)
    encoder = FrozenSentenceEncoder(cfg.embedding.model_path, dim=cfg.embedding.dim, device=cfg.embedding.device)

    items = _load_benchmark(hub, args.benchmark, limit=args.limit)
    domain = items[0].domain
    ckpt_dir = out_dir / "checkpoints" / domain
    policy = HyperMASPolicy(cfg)
    policy.load(ckpt_dir / "policy.pt", map_location=cfg.device)
    bank = SkillBank.load(ckpt_dir / "skill_bank.json")

    async with AsyncDeepSeekClient(cfg.llm) as llm:
        executor = HyperMASExecutor(cfg, llm, encoder, policy)
        results = []
        for start in range(0, len(items), args.batch_size):
            batch = items[start : start + args.batch_size]
            res = await asyncio.gather(
                *[
                    executor.execute_skill_guided(
                        it,
                        bank=bank,
                        sample_policy=False,
                        enable_skills=not args.no_skills,
                        enable_verifier=not args.no_verifier,
                    )
                    for it in batch
                ]
            )
            results.extend(res)

    n = max(1, len(results))
    acc = 100.0 * sum(r.correct for r in results) / n
    avg_tok = sum(r.total_tokens for r in results) / n
    avg_edges = sum(r.explicit_hyperedges for r in results) / n
    inv = [r for r in results if r.skill_invoked]
    inv_rate = len(inv) / n
    fb_rate = 100.0 * sum(1 for r in inv if r.fallback_triggered) / max(1, len(inv)) if inv else 0.0
    print(
        json.dumps(
            {
                "benchmark": args.benchmark,
                "n": len(results),
                "accuracy": round(acc, 2),
                "avg_tokens": round(avg_tok, 1),
                "avg_explicit_edges": round(avg_edges, 2),
                "skill_invocation_rate": round(inv_rate, 3),
                "fallback_rate": round(fb_rate, 1),
            },
            indent=2,
        )
    )


async def _cmd_baseline(args: argparse.Namespace) -> None:
    cfg = HyperMASConfig.from_yaml(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    hub = DatasetHub(cfg.data_dir, seed=cfg.seed)
    encoder = FrozenSentenceEncoder(cfg.embedding.model_path, dim=cfg.embedding.dim, device=cfg.embedding.device)
    items = _load_benchmark(hub, args.benchmark, limit=args.limit)
    async with AsyncDeepSeekClient(cfg.llm) as llm:
        res = await run_baseline_benchmark(args.method, items, llm, encoder, batch_size=args.batch_size)
    res.pop("records", None)
    print(json.dumps(res, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="hypermas", description="HyperMAS CLI")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--data-dir", default="", help="Override dataset directory")
    parser.add_argument("--output", default="", help="Override output directory")

    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train HyperMAS Phase 1 + Phase 2 for specified domains")
    p_tr.add_argument("--domains", nargs="+", default=["math", "code", "knowledge"])
    p_tr.add_argument("--batch-size", type=int, default=12)
    p_tr.add_argument("--phase1-steps", type=int, default=None)
    p_tr.add_argument("--phase2-steps", type=int, default=None)

    p_ev = sub.add_parser("eval", help="Evaluate trained HyperMAS checkpoint on a benchmark")
    p_ev.add_argument("--benchmark", required=True)
    p_ev.add_argument("--limit", type=int, default=0)
    p_ev.add_argument("--batch-size", type=int, default=24)
    p_ev.add_argument("--no-skills", action="store_true")
    p_ev.add_argument("--no-verifier", action="store_true")

    p_ba = sub.add_parser("baseline", help="Run a baseline method on a benchmark")
    p_ba.add_argument("--method", required=True)
    p_ba.add_argument("--benchmark", required=True)
    p_ba.add_argument("--limit", type=int, default=0)
    p_ba.add_argument("--batch-size", type=int, default=24)

    p_sv = sub.add_parser("serve", help="Start HyperMAS HTTP inference server")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()
    if args.command == "train":
        asyncio.run(_cmd_train(args))
    elif args.command == "eval":
        asyncio.run(_cmd_eval(args))
    elif args.command == "baseline":
        asyncio.run(_cmd_baseline(args))
    elif args.command == "serve":
        cfg = HyperMASConfig.from_yaml(args.config)
        out_dir = Path(args.output or cfg.output_dir)
        run_http_server(cfg, out_dir / "checkpoints", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
