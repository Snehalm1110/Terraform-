#!/usr/bin/env python3
"""Evaluate KrushiMitra AI against data/test_questions.json.

Usage:
    python scripts/evaluate.py

This script requires a valid GEMINI_API_KEY and a knowledge base that has
already been indexed (run scripts/build_rag.py first).

For each test question it records:
    - the generated answer
    - the expected behavior (human-readable, from the test set)
    - the actual retrieved source sections
    - a pass/fail verdict (heuristic, see below)

It also reports aggregate metrics:
    - Retrieval hit rate       : fraction of answerable questions where at
                                  least one expected section was retrieved
    - Answerability accuracy   : fraction of questions where the model's
                                  refusal/answer behavior matched expectation
                                  (i.e. it answered when it should, and
                                  refused when it should)
    - Citation/source presence : fraction of answered (non-refused)
                                  questions where at least one source was
                                  cited
    - Unknown-question refusal rate : fraction of "not answerable" questions
                                       where the model correctly refused

IMPORTANT: This is a heuristic, keyword-based evaluation, not a perfect
judge of answer quality. It is meant to catch obvious regressions (e.g.
hallucinated prices, missing citations) -- a human should still spot-check
results, especially for nuanced or multi-section questions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError, TEST_QUESTIONS_PATH, require_api_key  # noqa: E402
from app.rag_chain import RAGChainError, answer_question  # noqa: E402

REFUSAL_PHRASES = [
    "not available in my current agricultural knowledge base",
    "not available in my knowledge base",
    "does not contain",
    "insufficient",
    "cannot provide",
    "not able to provide",
]


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def load_test_set() -> list[dict]:
    with open(TEST_QUESTIONS_PATH, encoding="utf-8") as f:
        return json.load(f)


def evaluate() -> int:
    try:
        require_api_key()
    except ConfigError as exc:
        print(f"[ERROR] {exc}")
        return 1

    test_cases = load_test_set()
    print(f"Loaded {len(test_cases)} test questions from {TEST_QUESTIONS_PATH}\n")

    results = []
    retrieval_hits = 0
    answerability_correct = 0
    citation_present = 0
    unknown_refusals = 0
    unknown_total = 0
    answerable_total = 0

    for i, case in enumerate(test_cases, start=1):
        question = case["question"]
        expected_answerable = case["answerable_from_kb"]
        expected_sections = set(case.get("expected_source_sections", []))

        print(f"[{i}/{len(test_cases)}] {question}")

        try:
            response = answer_question(question)
        except RAGChainError as exc:
            print(f"    -> ERROR: {exc}\n")
            results.append(
                {
                    "question": question,
                    "answer": f"ERROR: {exc}",
                    "expected_behavior": case["expected_behavior"],
                    "retrieved_sections": [],
                    "pass": False,
                }
            )
            continue

        retrieved_sections = {s["section"] for s in response.sources}
        refused = _looks_like_refusal(response.answer)

        if expected_answerable:
            answerable_total += 1
            if expected_sections and (retrieved_sections & expected_sections):
                retrieval_hits += 1
            elif not expected_sections:
                retrieval_hits += 1  # no specific expectation to check
            if not refused:
                answerability_correct += 1
            if response.sources:
                citation_present += 1
        else:
            unknown_total += 1
            if refused:
                unknown_refusals += 1
                answerability_correct += 1

        passed = (expected_answerable and not refused) or (
            not expected_answerable and refused
        )

        results.append(
            {
                "question": question,
                "answer": response.answer,
                "expected_behavior": case["expected_behavior"],
                "retrieved_sections": sorted(retrieved_sections),
                "pass": passed,
            }
        )
        print(f"    -> {'PASS' if passed else 'FAIL'} (refused={refused})\n")

    # ---- Aggregate metrics ----
    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    if answerable_total:
        print(
            f"Retrieval hit rate (answerable Qs): "
            f"{retrieval_hits}/{answerable_total} = {retrieval_hits / answerable_total:.1%}"
        )
        print(
            f"Citation/source presence (answerable Qs): "
            f"{citation_present}/{answerable_total} = {citation_present / answerable_total:.1%}"
        )
    if unknown_total:
        print(
            f"Unknown-question refusal rate: "
            f"{unknown_refusals}/{unknown_total} = {unknown_refusals / unknown_total:.1%}"
        )
    total = len(test_cases)
    print(
        f"Overall answerability accuracy: "
        f"{answerability_correct}/{total} = {answerability_correct / total:.1%}"
    )
    print("\nNOTE: This is a heuristic keyword-based evaluation, not a perfect")
    print("judge of answer quality or faithfulness -- please spot-check results.")

    out_path = Path(__file__).resolve().parent.parent / "data" / "evaluation_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetailed results written to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate())
