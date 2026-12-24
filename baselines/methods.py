from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from hypermas.datasets.evaluator import evaluate_answer, parse_choice, parse_number
from hypermas.datasets.loaders import BenchmarkItem
from hypermas.embeddings import FrozenSentenceEncoder
from hypermas.llm.client import AsyncDeepSeekClient, LLMResponse
from hypermas.roles import (
    RoleSpec,
    answer_format_instruction,
    get_roles_for_domain,
    maybe_augment_with_sandbox,
)


def _extract_vote_key(item: BenchmarkItem, text: str) -> Optional[str]:
    if item.answer_type == "numeric":
        v = parse_number(text)
        return None if v is None else f"{round(v, 6)}"
    if item.answer_type == "choice_abcde":
        return parse_choice(text, "ABCDE")
    if item.answer_type == "choice_abcd":
        return parse_choice(text, "ABCD")
    return None


async def _run_vanilla_one(llm: AsyncDeepSeekClient, item: BenchmarkItem) -> Dict[str, Any]:
    sys_msg = (
        "Answer the problem directly and concisely without step-by-step derivation."
        if item.answer_type != "code"
        else "Write the Python function directly inside a ```python ... ``` block."
    )
    resp = await llm.generate(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{item.query}\n\n{answer_format_instruction(item)}"},
        ],
        profile_name="flash-fast",
        temperature=0.0,
        max_tokens=256 if item.answer_type != "code" else 512,
        seed_tag=f"base_vanilla_{item.item_id}",
    )
    ok, _, info = evaluate_answer(item, resp.content)
    return {"item_id": item.item_id, "correct": ok, "tokens": resp.total_tokens, "calls": 1, "info": info}


async def _run_cot_one(llm: AsyncDeepSeekClient, item: BenchmarkItem) -> Dict[str, Any]:
    sys_msg = "Solve the problem carefully step by step before stating the final answer."
    resp = await llm.generate(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{item.query}\n\n{answer_format_instruction(item)}"},
        ],
        profile_name="flash-fast",
        temperature=0.0,
        max_tokens=768,
        seed_tag=f"base_cot_{item.item_id}",
    )
    ok, _, info = evaluate_answer(item, resp.content)
    return {"item_id": item.item_id, "correct": ok, "tokens": resp.total_tokens, "calls": 1, "info": info}


async def _run_sc_cot_one(llm: AsyncDeepSeekClient, item: BenchmarkItem, n_paths: int = 5) -> Dict[str, Any]:
    sys_msg = "Solve the problem carefully step by step before stating the final answer."
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{item.query}\n\n{answer_format_instruction(item)}"},
    ]
    resps = await asyncio.gather(
        *[
            llm.generate(
                messages=msgs,
                profile_name="flash-fast",
                temperature=0.8,
                max_tokens=768,
                seed_tag=f"base_sccot_{item.item_id}_p{p}",
            )
            for p in range(n_paths)
        ]
    )
    total_tok = sum(r.total_tokens for r in resps)

    if item.answer_type == "code":

        chosen = resps[0].content
        for r in resps:
            if "def " in r.content:
                chosen = r.content
                break
        ok, _, info = evaluate_answer(item, chosen)
    else:
        votes: Counter[str] = Counter()
        text_by_key: Dict[str, str] = {}
        for r in resps:
            k = _extract_vote_key(item, r.content)
            if k is not None:
                votes[k] += 1
                text_by_key.setdefault(k, r.content)
        chosen = text_by_key[votes.most_common(1)[0][0]] if votes else resps[0].content
        ok, _, info = evaluate_answer(item, chosen)

    return {"item_id": item.item_id, "correct": ok, "tokens": total_tok, "calls": n_paths, "info": info}


async def _run_chain_one(llm: AsyncDeepSeekClient, item: BenchmarkItem) -> Dict[str, Any]:

    roles = get_roles_for_domain(item.domain)
    pool_assign = ["flash-fast", "flash-fast", "flash-low", "flash-low", "flash-high"]
    prev_out = ""
    total_tok = 0
    for r, mod in zip(roles, pool_assign):
        user_msg = f"Problem:\n{item.query}\n"
        if prev_out:
            user_msg += f"\nPrevious agent ({r.name} input):\n{prev_out[:1200]}\n"
        user_msg += f"\n{answer_format_instruction(item)}"
        resp = await llm.generate(
            messages=[{"role": "system", "content": r.system_prompt}, {"role": "user", "content": user_msg}],
            profile_name=mod,
            seed_tag=f"base_chain_{item.item_id}_{r.name}",
        )
        total_tok += resp.total_tokens
        prev_out = resp.content
    ok, _, info = evaluate_answer(item, prev_out)
    return {"item_id": item.item_id, "correct": ok, "tokens": total_tok, "calls": len(roles), "info": info}


async def _run_complete_graph_one(llm: AsyncDeepSeekClient, item: BenchmarkItem) -> Dict[str, Any]:

    roles = get_roles_for_domain(item.domain)
    pool_assign = ["flash-fast", "flash-low", "flash-fast", "flash-low", "flash-high"]
    r1_resps = await asyncio.gather(
        *[
            llm.generate(
                messages=[
                    {"role": "system", "content": r.system_prompt},
                    {"role": "user", "content": f"Problem:\n{item.query}\n\n{answer_format_instruction(item)}"},
                ],
                profile_name=mod,
                seed_tag=f"base_complete_r1_{item.item_id}_{r.name}",
            )
            for r, mod in zip(roles, pool_assign)
        ]
    )
    total_tok = sum(r.total_tokens for r in r1_resps)
    shared = "\n\n".join(f"[{role.name}]: {resp.content[:700]}" for role, resp in zip(roles, r1_resps))


    r2_resps = await asyncio.gather(
        *[
            llm.generate(
                messages=[
                    {"role": "system", "content": f"{r.system_prompt} Refine your view using peer outputs."},
                    {"role": "user", "content": f"Problem:\n{item.query}\n\nPeer Outputs:\n{shared}\n\n{answer_format_instruction(item)}"},
                ],
                profile_name=mod,
                seed_tag=f"base_complete_r2_{item.item_id}_{r.name}",
            )
            for r, mod in zip(roles[:4], pool_assign[:4])
        ]
    )
    total_tok += sum(r.total_tokens for r in r2_resps)
    r2_joined = "\n\n".join(f"[{role.name}]: {resp.content[:700]}" for role, resp in zip(roles[:4], r2_resps))
    fin = await llm.generate(
        messages=[
            {"role": "system", "content": roles[-1].system_prompt},
            {"role": "user", "content": f"Problem:\n{item.query}\n\nRefined Peer Outputs:\n{r2_joined}\n\n{answer_format_instruction(item)}"},
        ],
        profile_name="flash-high",
        seed_tag=f"base_complete_fin_{item.item_id}",
    )
    total_tok += fin.total_tokens
    ok, _, info = evaluate_answer(item, fin.content)
    return {"item_id": item.item_id, "correct": ok, "tokens": total_tok, "calls": 10, "info": info}


async def _run_g_designer_one(
    llm: AsyncDeepSeekClient,
    encoder: FrozenSentenceEncoder,
    item: BenchmarkItem,
) -> Dict[str, Any]:

    roles = get_roles_for_domain(item.domain)
    q_emb = encoder.encode(item.query)
    role_embs = encoder.encode_batch([r.description for r in roles])
    sims = F.cosine_similarity(q_emb.unsqueeze(0), role_embs, dim=-1).tolist()

    ranked = sorted(range(len(roles) - 1), key=lambda i: sims[i], reverse=True)
    layer1 = [roles[ranked[0]], roles[ranked[1]]]
    layer2 = [roles[ranked[2]]]
    fin_role = roles[-1]

    r1 = await asyncio.gather(
        *[
            llm.generate(
                messages=[
                    {"role": "system", "content": r.system_prompt},
                    {"role": "user", "content": f"Problem:\n{item.query}\n\n{answer_format_instruction(item)}"},
                ],
                profile_name="flash-low" if idx == 0 else "flash-fast",
                seed_tag=f"base_gdes_l1_{item.item_id}_{r.name}",
            )
            for idx, r in enumerate(layer1)
        ]
    )
    total_tok = sum(x.total_tokens for x in r1)
    l1_ctx = "\n\n".join(f"[{r.name}]: {x.content[:800]}" for r, x in zip(layer1, r1))

    r2 = await llm.generate(
        messages=[
            {"role": "system", "content": layer2[0].system_prompt},
            {"role": "user", "content": f"Problem:\n{item.query}\n\nPredecessor outputs:\n{l1_ctx}\n\n{answer_format_instruction(item)}"},
        ],
        profile_name="flash-low",
        seed_tag=f"base_gdes_l2_{item.item_id}_{layer2[0].name}",
    )
    total_tok += r2.total_tokens

    fin = await llm.generate(
        messages=[
            {"role": "system", "content": fin_role.system_prompt},
            {
                "role": "user",
                "content": f"Problem:\n{item.query}\n\n{l1_ctx}\n\n[{layer2[0].name}]: {r2.content[:900]}\n\n{answer_format_instruction(item)}",
            },
        ],
        profile_name="flash-high",
        seed_tag=f"base_gdes_fin_{item.item_id}",
    )
    total_tok += fin.total_tokens
    ok, _, info = evaluate_answer(item, fin.content)
    return {"item_id": item.item_id, "correct": ok, "tokens": total_tok, "calls": 4, "info": info}


async def _run_arg_designer_one(
    llm: AsyncDeepSeekClient,
    encoder: FrozenSentenceEncoder,
    item: BenchmarkItem,
    use_sandbox: bool = True,
) -> Dict[str, Any]:

    roles = get_roles_for_domain(item.domain)
    q_emb = encoder.encode(item.query)
    role_embs = encoder.encode_batch([r.description for r in roles[:-1]])
    sims = F.cosine_similarity(q_emb.unsqueeze(0), role_embs, dim=-1).tolist()
    order = sorted(range(len(roles) - 1), key=lambda i: sims[i], reverse=True)


    root_roles = [roles[order[0]], roles[order[1]]]
    mid_roles = [roles[order[2]], roles[order[3]]]
    fin_role = roles[-1]


    root_resps = await asyncio.gather(
        *[
            llm.generate(
                messages=[
                    {"role": "system", "content": r.system_prompt},
                    {"role": "user", "content": f"Problem:\n{item.query}\n\n{answer_format_instruction(item)}"},
                ],
                profile_name="flash-low" if idx == 0 else "flash-fast",
                seed_tag=f"base_arg_r1_{item.item_id}_{r.name}",
            )
            for idx, r in enumerate(root_roles)
        ]
    )
    total_tok = sum(x.total_tokens for x in root_resps)
    root_texts = [
        maybe_augment_with_sandbox(r, item, x.content, enabled=use_sandbox)
        for r, x in zip(root_roles, root_resps)
    ]
    r1_ctx = "\n\n".join(f"[{r.name}]: {t[:850]}" for r, t in zip(root_roles, root_texts))


    mid_resps = await asyncio.gather(
        *[
            llm.generate(
                messages=[
                    {"role": "system", "content": r.system_prompt},
                    {
                        "role": "user",
                        "content": f"Problem:\n{item.query}\n\nPredecessor Agents:\n{r1_ctx}\n\n{answer_format_instruction(item)}",
                    },
                ],
                profile_name="flash-low" if idx == 0 else "flash-high",
                seed_tag=f"base_arg_r2_{item.item_id}_{r.name}",
            )
            for idx, r in enumerate(mid_roles)
        ]
    )
    total_tok += sum(x.total_tokens for x in mid_resps)
    mid_texts = [
        maybe_augment_with_sandbox(r, item, x.content, enabled=use_sandbox)
        for r, x in zip(mid_roles, mid_resps)
    ]
    r2_ctx = "\n\n".join(f"[{r.name}]: {t[:850]}" for r, t in zip(mid_roles, mid_texts))


    fin = await llm.generate(
        messages=[
            {"role": "system", "content": fin_role.system_prompt},
            {
                "role": "user",
                "content": f"Problem:\n{item.query}\n\nStage 1:\n{r1_ctx}\n\nStage 2:\n{r2_ctx}\n\n{answer_format_instruction(item)}",
            },
        ],
        profile_name="flash-high",
        seed_tag=f"base_arg_fin_{item.item_id}",
    )
    total_tok += fin.total_tokens
    ok, _, info = evaluate_answer(item, fin.content)
    return {
        "item_id": item.item_id,
        "correct": ok,
        "tokens": total_tok,
        "calls": 5,
        "explicit_edges": 4,
        "info": info,
    }


async def _run_skillrl_single_one(
    llm: AsyncDeepSeekClient,
    item: BenchmarkItem,
    single_skill_prompt: str,
) -> Dict[str, Any]:

    resp = await llm.generate(
        messages=[
            {"role": "system", "content": single_skill_prompt},
            {"role": "user", "content": f"{item.query}\n\n{answer_format_instruction(item)}"},
        ],
        profile_name="flash-low",
        seed_tag=f"base_skillrl_{item.item_id}",
    )
    ok, _, info = evaluate_answer(item, resp.content)
    return {"item_id": item.item_id, "correct": ok, "tokens": resp.total_tokens, "calls": 1, "info": info}


SINGLE_AGENT_SKILLS: Dict[str, str] = {
    "math": (
        "Reusable Single-Agent Math Policy Skill: Read all quantities and constraints carefully, "
        "formulate the step-by-step arithmetic or algebraic equations, solve cleanly, and perform "
        "a quick sanity check before reporting the final answer."
    ),
    "code": (
        "Reusable Single-Agent Code Policy Skill: Analyze input/output types and edge cases, "
        "write clean Python code matching the required signature, mentally trace 2 edge cases, "
        "and output the complete solution."
    ),
    "knowledge": (
        "Reusable Single-Agent Knowledge Policy Skill: Recall the core domain principle relevant "
        "to the prompt, eliminate clearly false distractors, and select the single best option."
    ),
}


async def run_baseline_benchmark(
    method: str,
    items: Sequence[BenchmarkItem],
    llm: AsyncDeepSeekClient,
    encoder: FrozenSentenceEncoder,
    batch_size: int = 32,
) -> Dict[str, Any]:

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        if method == "vanilla":
            coros = [_run_vanilla_one(llm, it) for it in chunk]
        elif method == "cot":
            coros = [_run_cot_one(llm, it) for it in chunk]
        elif method == "sc_cot":
            coros = [_run_sc_cot_one(llm, it) for it in chunk]
        elif method == "chain":
            coros = [_run_chain_one(llm, it) for it in chunk]
        elif method == "complete_graph":
            coros = [_run_complete_graph_one(llm, it) for it in chunk]
        elif method == "g_designer":
            coros = [_run_g_designer_one(llm, encoder, it) for it in chunk]
        elif method == "arg_designer":
            coros = [_run_arg_designer_one(llm, encoder, it) for it in chunk]
        elif method == "skillrl_single":
            coros = [
                _run_skillrl_single_one(llm, it, SINGLE_AGENT_SKILLS[it.domain])
                for it in chunk
            ]
        else:
            raise ValueError(f"Unknown baseline method: {method}")

        res = await asyncio.gather(*coros)
        records.extend(res)

    n = max(1, len(records))
    acc = 100.0 * sum(r["correct"] for r in records) / n
    avg_tokens = sum(r["tokens"] for r in records) / n
    avg_calls = sum(r["calls"] for r in records) / n
    return {
        "method": method,
        "benchmark": items[0].benchmark if items else "",
        "n": len(records),
        "correct": sum(r["correct"] for r in records),
        "accuracy": round(acc, 2),
        "avg_tokens": round(avg_tokens, 1),
        "avg_tokens_k": round(avg_tokens / 1000.0, 2),
        "avg_calls": round(avg_calls, 2),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "records": records,
    }
