"""
Compare HumanEval complete vs instruct prompts.

Goal: illustrate that complete-mode prompts are brief function stubs with minimal
semantic information, while instruct-mode prompts carry richer natural-language
context — supporting the rebuttal argument that the alignment step contributes
less in complete tasks because prompt latents encode little semantic signal.

Usage:
    python compare_prompts.py           # prints top examples + full comparison table
    python compare_prompts.py --top 5   # show top-5 most illustrative examples
"""

import argparse
import re
import sys
import textwrap
from dataclasses import dataclass
from typing import List

# ───────────────────────────── instruction prefix ────────────────────────────
# From evalplus/codegen.py (used for HumanEval instruct evaluation)
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the "
    "following problem in a markdown code block:"
)
RESPONSE_PREFIX = "Here is the self-contained Python script that solves the problem:"


# ──────────────────────────────── helpers ────────────────────────────────────

def extract_docstring(prompt: str) -> str:
    """Extract the docstring content from a function stub."""
    m = re.search(r'"""(.*?)"""', prompt, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"'''(.*?)'''", prompt, re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


def extract_function_signature(prompt: str) -> str:
    """Extract just the def line."""
    for line in prompt.splitlines():
        line = line.strip()
        if line.startswith("def "):
            return line
    return prompt.splitlines()[0] if prompt else ""


def word_count(text: str) -> int:
    return len(text.split())


def nl_word_count(text: str) -> int:
    """Count natural-language words (non-code tokens) in text."""
    # Remove code constructs: type hints, operators, special chars
    cleaned = re.sub(r"[(){}\[\]:,<>|=#@*./\\'\"]", " ", text)
    cleaned = re.sub(r"\b(def|return|if|else|for|while|import|from|True|False|None|"
                     r"int|str|float|bool|list|List|dict|Dict|Optional|Union|Tuple|"
                     r"Any|Set|Callable|Iterator|Generator|Sequence)\b", " ", cleaned)
    cleaned = re.sub(r"\b\w+\.\w+\b", " ", cleaned)   # method calls
    cleaned = re.sub(r"\d+", " ", cleaned)             # numbers
    words = [w for w in cleaned.split() if len(w) > 1]
    return len(words)


def build_instruct_prompt(prompt: str) -> str:
    """Build the instruct-mode user message (without chat template tokens)."""
    stub = prompt.strip()
    return (
        f"{INSTRUCTION_PREFIX}\n"
        f"```\n{stub}\n```"
    )


def semantic_richness_ratio(instruct_prompt: str, complete_prompt: str) -> float:
    """
    How much MORE natural-language content does the instruct prompt have
    relative to the complete prompt, as a ratio of NL word count.
    """
    nl_instruct = nl_word_count(instruct_prompt)
    nl_complete = nl_word_count(complete_prompt)
    if nl_complete == 0:
        return float("inf")
    return nl_instruct / nl_complete


@dataclass
class PromptExample:
    task_id: str
    entry_point: str
    complete_prompt: str
    instruct_prompt: str
    docstring: str
    complete_words: int
    instruct_words: int
    docstring_words: int
    docstring_nl_words: int          # NL-only words in docstring
    instruct_nl_words: int
    richness_ratio: float            # instruct NL / complete NL


def analyze_all(dataset: dict) -> List[PromptExample]:
    results = []
    for task_id, task in dataset.items():
        prompt = task["prompt"]
        docstring = extract_docstring(prompt)
        instruct_p = build_instruct_prompt(prompt)

        complete_words = word_count(prompt)
        instruct_words = word_count(instruct_p)
        docstring_words = word_count(docstring)
        docstring_nl = nl_word_count(docstring)
        instruct_nl = nl_word_count(instruct_p)
        ratio = semantic_richness_ratio(instruct_p, prompt)

        results.append(PromptExample(
            task_id=task_id,
            entry_point=task["entry_point"],
            complete_prompt=prompt,
            instruct_prompt=instruct_p,
            docstring=docstring,
            complete_words=complete_words,
            instruct_words=instruct_words,
            docstring_words=docstring_words,
            docstring_nl_words=docstring_nl,
            instruct_nl_words=instruct_nl,
            richness_ratio=ratio,
        ))
    return results


def print_example(ex: PromptExample, show_full: bool = True):
    sep = "─" * 70
    print(f"\n{'═'*70}")
    print(f"  Task: {ex.task_id}  |  Function: {ex.entry_point}")
    print(f"{'═'*70}")

    print(f"\n[COMPLETE MODE PROMPT]  ({ex.complete_words} words total, "
          f"{ex.docstring_nl_words} NL words in docstring)")
    print(sep)
    if show_full:
        print(ex.complete_prompt)
    else:
        print(textwrap.indent(ex.complete_prompt[:400] + ("..." if len(ex.complete_prompt) > 400 else ""), "  "))

    print(f"\n[INSTRUCT MODE PROMPT]  ({ex.instruct_words} words total, "
          f"{ex.instruct_nl_words} NL words)")
    print(sep)
    if show_full:
        print(ex.instruct_prompt)
    else:
        print(textwrap.indent(ex.instruct_prompt[:500] + ("..." if len(ex.instruct_prompt) > 500 else ""), "  "))

    print(f"\n[ANALYSIS]")
    print(f"  Docstring (= complete task description): {ex.docstring_words} words")
    print(f"  Docstring NL word count:  {ex.docstring_nl_words}")
    print(f"  Instruct NL word count:   {ex.instruct_nl_words}")
    print(f"  Richness ratio (instruct/complete NL): {ex.richness_ratio:.2f}x")
    print()


def print_summary_table(examples: List[PromptExample]):
    header = f"{'Task ID':<18} {'Function':<35} {'Doc words':>9} {'Doc NL':>6} {'Instruct NL':>11} {'Ratio':>6}"
    print("\n" + "─" * len(header))
    print(header)
    print("─" * len(header))
    for ex in sorted(examples, key=lambda x: x.docstring_nl_words):
        print(f"{ex.task_id:<18} {ex.entry_point:<35} {ex.docstring_words:>9} "
              f"{ex.docstring_nl_words:>6} {ex.instruct_nl_words:>11} {ex.richness_ratio:>6.2f}x")
    print("─" * len(header))


def find_best_examples(examples: List[PromptExample], n: int = 5) -> List[PromptExample]:
    """
    Find examples that best illustrate:
    1. Complete prompt has very brief/minimal NL content (short docstring with few NL words)
    2. But describes a non-trivial task (not trivially obvious from the function name)
    3. The instruct wrapper substantially increases the NL framing

    Strategy: sort by docstring NL word count ascending, prefer tasks where
    the docstring is brief but the function name alone doesn't tell the full story.
    """
    # Score = low docstring_nl_words is good (brief complete prompt),
    #         high richness_ratio is good (instruct adds proportionally more)
    # We normalize both signals.
    max_nl = max(ex.docstring_nl_words for ex in examples) or 1
    max_ratio = max(ex.richness_ratio for ex in examples) or 1

    def score(ex: PromptExample) -> float:
        brevity = 1.0 - (ex.docstring_nl_words / max_nl)   # higher = briefer
        enrichment = ex.richness_ratio / max_ratio          # higher = more enriched by instruct
        return brevity * 0.7 + enrichment * 0.3

    return sorted(examples, key=score, reverse=True)[:n]


# ─────────────────────────────────── main ────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=5, help="Number of top examples to show")
    parser.add_argument("--full", action="store_true", help="Print all 164 examples")
    parser.add_argument("--table", action="store_true", default=True, help="Print summary table")
    args = parser.parse_args()

    # Load HumanEval+ dataset from evalplus env
    try:
        from evalplus.data import get_human_eval_plus
        dataset = get_human_eval_plus()
        print(f"Loaded HumanEval+ with {len(dataset)} tasks.")
    except ImportError:
        print("ERROR: evalplus not installed. Run with the evalplus conda env:")
        print("  /p/fzv6enresearch/anaconda3/envs/evalplus/bin/python3 compare_prompts.py")
        sys.exit(1)

    examples = analyze_all(dataset)

    # ── 1. Summary table ──────────────────────────────────────────────────
    if args.table:
        print_summary_table(examples)

    # ── 2. Global statistics ──────────────────────────────────────────────
    avg_doc_nl = sum(e.docstring_nl_words for e in examples) / len(examples)
    avg_instruct_nl = sum(e.instruct_nl_words for e in examples) / len(examples)
    avg_ratio = sum(e.richness_ratio for e in examples) / len(examples)
    print(f"\n[OVERALL STATS]")
    print(f"  Avg NL words in docstring  (complete prompt): {avg_doc_nl:.1f}")
    print(f"  Avg NL words in instruct prompt:              {avg_instruct_nl:.1f}")
    print(f"  Avg richness ratio (instruct/complete NL):    {avg_ratio:.2f}x")
    print(f"\n  → The instruct prompt adds the fixed instruction prefix")
    print(f"    (~{nl_word_count(INSTRUCTION_PREFIX)} NL words), which roughly doubles the NL content")
    print(f"    for tasks with very brief docstrings (≤10 NL words).")

    # ── 3. Best illustrative examples ────────────────────────────────────
    best = find_best_examples(examples, n=args.top)

    print(f"\n\n{'#'*70}")
    print(f"  TOP {args.top} MOST ILLUSTRATIVE EXAMPLES")
    print(f"  (brief complete prompt ↔ relatively richer instruct prompt)")
    print(f"{'#'*70}")

    for i, ex in enumerate(best):
        print(f"\n[Example {i+1}/{args.top}]")
        print_example(ex, show_full=True)

    # ── 4. Extreme: shortest docstrings ───────────────────────────────────
    print(f"\n\n{'#'*70}")
    print("  TASKS WITH SHORTEST DOCSTRINGS (fewest NL words)")
    print(f"{'#'*70}")
    shortest = sorted(examples, key=lambda x: x.docstring_nl_words)[:5]
    for ex in shortest:
        sig = extract_function_signature(ex.complete_prompt)
        print(f"\n  {ex.task_id:18s} | {ex.entry_point:35s} | {ex.docstring_nl_words:3d} NL words")
        print(f"  Signature : {sig}")
        print(f"  Docstring : {ex.docstring[:120]!r}")

    # ── 5. The single BEST example for the paper ─────────────────────────
    best1 = best[0]
    print(f"\n\n{'#'*70}")
    print("  ★ RECOMMENDED EXAMPLE FOR PAPER REBUTTAL ★")
    print(f"{'#'*70}")
    print_example(best1, show_full=True)

    print("\n[REBUTTAL FRAMING]")
    print(textwrap.fill(
        f"In the complete task setting, the model input is the raw function stub "
        f'"{best1.entry_point}" — a {best1.docstring_words}-word docstring containing '
        f"only {best1.docstring_nl_words} natural-language words. "
        f"The remaining content is Python syntax (type hints, doctest examples, etc.). "
        f"By contrast, in the instruct task setting the model receives a full natural-language "
        f"instruction (~{nl_word_count(INSTRUCTION_PREFIX)} additional NL words) framing the same problem. "
        f"Because the prompt encoder z_φ(prompt) receives so little semantic signal in complete "
        f"mode, the task-level alignment loss cannot contribute much to performance, explaining "
        f"the smaller performance drop when alignment is ablated.",
        width=80, initial_indent="  ", subsequent_indent="  "
    ))


if __name__ == "__main__":
    main()
