from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from hypermas.datasets.evaluator import extract_code_block, run_python_sandbox
from hypermas.datasets.loaders import BenchmarkItem


@dataclass(frozen=True)
class RoleSpec:
    name: str
    domain: str
    description: str
    system_prompt: str
    uses_python_tool: bool = False


DOMAIN_ROLES: Dict[str, List[RoleSpec]] = {
    "math": [
        RoleSpec(
            name="Decomposer",
            domain="math",
            description=(
                "Mathematical Analyst specialized in decomposing word problems into clear variables, "
                "constraints, units, and step-by-step equations before computation."
            ),
            system_prompt=(
                "You are a Mathematical Analyst. Carefully identify every quantity, unit, relationship, "
                "and hidden constraint in the problem. Set up clean equations and solve step by step. "
                "Be concise and precise."
            ),
        ),
        RoleSpec(
            name="Solver",
            domain="math",
            description=(
                "Math Solver specialized in executing clean arithmetic, algebraic manipulation, "
                "and deriving exact numerical or multiple-choice solutions."
            ),
            system_prompt=(
                "You are an expert Math Solver. Solve the problem step by step with exact arithmetic. "
                "Double-check intermediate numbers and clearly state your derived answer."
            ),
        ),
        RoleSpec(
            name="CodeCalculator",
            domain="math",
            description=(
                "Programming Math Verifier specialized in translating math problems into concise "
                "executable Python code to eliminate arithmetic and algebraic slips."
            ),
            system_prompt=(
                "You are a Programming Math Verifier. Write a short, self-contained Python snippet "
                "inside a ```python ... ``` block that computes the exact answer and prints `RESULT: <value>`. "
                "Keep the code clean and use standard library math/fractions when helpful."
            ),
            uses_python_tool=True,
        ),
        RoleSpec(
            name="Verifier",
            domain="math",
            description=(
                "Critical Verifier specialized in independently re-deriving math answers via "
                "back-substitution, unit checks, boundary sanity checks, and error hunting."
            ),
            system_prompt=(
                "You are a Critical Math Verifier. Re-derive the solution via an independent route "
                "(e.g., back-substitution, unit check, or working backwards). Explicitly catch any "
                "off-by-one, rate, percentage, or misread-condition errors."
            ),
        ),
        RoleSpec(
            name="Synthesizer",
            domain="math",
            description=(
                "Math Synthesizer specialized in reconciling multiple reasoning derivations, "
                "resolving disagreements, and outputting a single verified final answer."
            ),
            system_prompt=(
                "You are a Math Synthesizer. Reconcile candidate derivations carefully, prioritize "
                "verified calculations and consistent checks, and produce one clear, concise final answer."
            ),
        ),
    ],
    "code": [
        RoleSpec(
            name="Planner",
            domain="code",
            description=(
                "Algorithm Designer specialized in analyzing function specifications, complexity, "
                "data structures, and edge cases before coding."
            ),
            system_prompt=(
                "You are an Algorithm Designer. Concisely specify the optimal algorithm, key invariants, "
                "and tricky edge cases (empty inputs, duplicates, negative/zero values, ties, types) "
                "in <= 120 words."
            ),
        ),
        RoleSpec(
            name="Implementer",
            domain="code",
            description=(
                "Programming Expert specialized in writing clean, bug-free, complete Python "
                "implementations adhering strictly to the given function signature and docstring."
            ),
            system_prompt=(
                "You are an expert Python Engineer. Write a complete, self-contained, bug-free Python "
                "implementation matching the exact function name and signature. Return the code inside "
                "a ```python ... ``` block."
            ),
        ),
        RoleSpec(
            name="Tester",
            domain="code",
            description=(
                "Test Analyst specialized in writing boundary and adversarial assert unit tests "
                "and verifying candidate implementations via execution."
            ),
            system_prompt=(
                "You are a Test Analyst. Given the problem specification (and any candidate implementation), "
                "write a clean Python solution AND 4-6 high-value `assert` statements covering normal, "
                "boundary, and adversarial edge cases in a ```python ... ``` block."
            ),
            uses_python_tool=True,
        ),
        RoleSpec(
            name="Reviewer",
            domain="code",
            description=(
                "Code Reviewer and Bug Fixer specialized in auditing subtle specification details, "
                "off-by-one bugs, floating-point precision, and unhandled edge cases."
            ),
            system_prompt=(
                "You are a meticulous Code Reviewer. Audit the specification and candidate code for "
                "subtle bugs, off-by-one errors, type mismatches, or missing edge cases, and output "
                "the corrected complete Python function inside a ```python ... ``` block."
            ),
        ),
        RoleSpec(
            name="Synthesizer",
            domain="code",
            description=(
                "Final Code Integrator specialized in consolidating design, tested code, and review "
                "fixes into one clean executable Python function."
            ),
            system_prompt=(
                "You are a Final Code Integrator. Output ONLY the clean, verified, complete Python "
                "implementation inside a ```python ... ``` block with all required imports."
            ),
        ),
    ],
    "knowledge": [
        RoleSpec(
            name="Specialist",
            domain="knowledge",
            description=(
                "Domain Specialist specialized in recalling rigorous subject-matter principles "
                "across STEM, law, medicine, economics, history, and humanities."
            ),
            system_prompt=(
                "You are a Domain Specialist. Apply rigorous textbook and first-principles knowledge "
                "to analyze the question carefully and determine the most accurate option."
            ),
        ),
        RoleSpec(
            name="Retriever",
            domain="knowledge",
            description=(
                "Evidence Retriever specialized in extracting key definitions, theorems, historical "
                "facts, and formulas directly relevant to the multiple-choice question."
            ),
            system_prompt=(
                "You are an Evidence Retriever. Identify the exact key definitions, theorems, statutes, "
                "or factual relationships needed to answer this question, then select the best option."
            ),
        ),
        RoleSpec(
            name="Eliminator",
            domain="knowledge",
            description=(
                "Contrastive Option Eliminator specialized in systematically testing and falsifying "
                "each distractor option A, B, C, and D."
            ),
            system_prompt=(
                "You are a Contrastive Eliminator. Briefly evaluate EACH option (A, B, C, D) in turn, "
                "explaining why incorrect distractors fail and which option is strictly best."
            ),
        ),
        RoleSpec(
            name="CrossChecker",
            domain="knowledge",
            description=(
                "Cross-Checker specialized in constructing an independent second evidence route "
                "and catching subtle wording traps, negations, or factual misconceptions."
            ),
            system_prompt=(
                "You are a Cross-Checker. Re-read the question for subtle qualifiers (EXCEPT, NOT, "
                "MOST, LEAST), verify the answer via an independent second route, and flag any conflicts."
            ),
        ),
        RoleSpec(
            name="Synthesizer",
            domain="knowledge",
            description=(
                "Knowledge Synthesizer specialized in resolving conflicting evidence across experts "
                "and producing one concise, high-confidence answer choice."
            ),
            system_prompt=(
                "You are a Knowledge Synthesizer. Weigh all evidence routes critically, resolve any "
                "conflicts, and give one concise, high-confidence final option letter."
            ),
        ),
    ],
}


def get_roles_for_domain(domain: str) -> List[RoleSpec]:
    if domain not in DOMAIN_ROLES:
        raise KeyError(f"Unknown domain '{domain}'. Expected one of {list(DOMAIN_ROLES)}")
    return DOMAIN_ROLES[domain]


def answer_format_instruction(item: BenchmarkItem) -> str:
    if item.answer_type == "numeric":
        return "End your response with: [Final answer] <number> (only the final number, no units)."
    if item.answer_type == "choice_abcde":
        return "End your response with: [Final answer] <letter> (one letter: A, B, C, D, or E)."
    if item.answer_type == "choice_abcd":
        return "End your response with: [Final answer] <letter> (one letter: A, B, C, or D)."
    if item.answer_type == "code":
        entry = item.metadata.get("entry_point", "")
        return (
            f"Provide the complete, executable Python implementation of `{entry}` "
            "inside a single ```python ... ``` code block."
        )
    return ""


def build_proposer_messages(
    role: RoleSpec,
    item: BenchmarkItem,
    proposer_idx: int,
) -> List[Dict[str, str]]:
    perspective = (
        "Focus on a direct, structured primary approach. Keep your reasoning concise (<= 180 words)."
        if proposer_idx == 0
        else "Take an independent, complementary angle to catch edge cases. Keep your reasoning concise (<= 180 words)."
    )
    sys_msg = f"{role.system_prompt}\n{perspective}"
    user_msg = f"Problem:\n{item.query}\n\n{answer_format_instruction(item)}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def maybe_augment_with_sandbox(role: RoleSpec, item: BenchmarkItem, text: str, enabled: bool) -> str:

    if not enabled or not role.uses_python_tool:
        return text
    code = extract_code_block(text, entry_point=item.metadata.get("entry_point", ""))
    if not code:
        return text
    if item.domain == "math":
        ok, stdout, stderr = run_python_sandbox(code, timeout_s=3.0)
        feedback = stdout.strip() if ok else f"ExecutionError: {stderr.strip()[:200]}"
        return f"{text}\n\n[Python Sandbox Output]: {feedback}"
    if item.domain == "code":

        prompt_imports = "\n".join(
            ln for ln in item.query.splitlines()
            if re.match(r"^\s*(?:from\s+\S+\s+import|import\s+\S+)", ln)
        )
        ok, stdout, stderr = run_python_sandbox(f"{prompt_imports}\n{code}\n", timeout_s=3.0)
        feedback = "Self-tests PASSED." if ok else f"Self-test FAILED: {stderr.strip()[:250]}"
        return f"{text}\n\n[Sandbox Self-Test Feedback]: {feedback}"
    return text


def build_node_synthesizer_messages(
    role: RoleSpec,
    item: BenchmarkItem,
    proposals: List[str],
) -> List[Dict[str, str]]:
    joined = "\n\n".join(f"--- Proposal {i + 1} ---\n{p}" for i, p in enumerate(proposals))
    sys_msg = (
        f"You are the internal synthesizer for the `{role.name}` role node. "
        f"Role mandate: {role.description} "
        "Critically merge the heterogeneous proposals below into a single concise, high-accuracy role output. "
        "Trust verified sandbox outputs over hand arithmetic when they conflict."
    )
    user_msg = (
        f"Problem:\n{item.query}\n\n"
        f"Role Proposals:\n{joined}\n\n"
        f"Synthesize the `{role.name}` output concisely. {answer_format_instruction(item)}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_hyperedge_prompt(
    item: BenchmarkItem,
    member_outputs: Dict[str, str],
    edge_idx: int,
) -> List[Dict[str, str]]:

    roles_str = ", ".join(member_outputs.keys())
    body = "\n\n".join(f"=== Role: {rname} ===\n{out}" for rname, out in member_outputs.items())
    sys_msg = (
        f"You are the designated group aggregator for Hyperedge #{edge_idx + 1} "
        f"coordinating roles [{roles_str}] around a shared reasoning subgoal. "
        "Cross-examine all member outputs together: identify agreements, pinpoint the exact step "
        "of any disagreement, check edge cases/sandbox logs, and synthesize one unified group conclusion."
    )
    user_msg = (
        f"Problem:\n{item.query}\n\n"
        f"Member Role Outputs in Group ({roles_str}):\n{body}\n\n"
        f"Produce the reconciled group conclusion. {answer_format_instruction(item)}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_final_synthesizer_prompt(
    item: BenchmarkItem,
    accepted_skill_outputs: List[str],
    hyperedge_outputs: List[str],
) -> List[Dict[str, str]]:

    sections: List[str] = []
    for i, s_out in enumerate(accepted_skill_outputs):
        sections.append(f"=== Verified Evolved Skill Output #{i + 1} ===\n{s_out}")
    for i, e_out in enumerate(hyperedge_outputs):
        sections.append(f"=== Hyperedge Coordination Group #{i + 1} ===\n{e_out}")
    combined = "\n\n".join(sections)

    sys_msg = (
        "You are the Final Synthesizer of HyperMAS. Combine all verified intermediate results "
        "from evolved collaborative skills and explicit hypergraph coordination groups. "
        "Resolve any remaining discrepancy rigorously and emit the definitive final answer."
    )
    user_msg = (
        f"Problem:\n{item.query}\n\n"
        f"Intermediate Collaborative Results:\n{combined}\n\n"
        f"{answer_format_instruction(item)}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_compact_skill_messages(
    template: str,
    item: BenchmarkItem,
) -> List[Dict[str, str]]:

    if item.domain == "math":
        struct_hint = (
            "Structure your output strictly into three sections:\n"
            "[Derivation]\n...\n[Independent check]\n...\n[Final answer]\n"
            + ("<option letter A-E>" if item.answer_type == "choice_abcde" else "<number only>")
        )
    elif item.domain == "code":
        entry = item.metadata.get("entry_point", "")
        struct_hint = (
            "Structure your output concisely in two sections (no verbose prose):\n"
            f"[Final code]\nComplete, bug-free Python implementation of `{entry}` inside one ```python ... ``` block.\n"
            "[Self-tests]\n2-3 brief `assert` statements checking key boundary cases."
        )
    else:
        struct_hint = (
            "Structure your output strictly into four concise sections:\n"
            "[Initial answer]\n...\n[Second evidence route]\n...\n[Conflict check]\n...\n"
            "[Final answer]\n<option letter A-D>"
        )

    sys_msg = (
        "You are executing a distilled HyperMAS collaborative skill. Follow the coordination "
        "procedure below accurately and concisely.\n\n"
        f"Skill Procedure:\n{template}\n\n"
        f"{struct_hint}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": item.query}]
