"""Measure the planner: does the LLM's plan return the same numbers as a reviewed reference plan?

Comparing results rather than plans or SQL accepts any correct route to the answer.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal


def _cell(v):
    if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool):
        return float(f"{float(v):.6g}")
    return None if v is None else str(v)[:10] if hasattr(v, "isoformat") else str(v)


def _bag(rows: list[dict]) -> Counter:
    """Rows as a multiset that ignores column names, column order and row order."""
    return Counter(tuple(sorted((_cell(v) for v in r.values()), key=repr)) for r in rows)


def evaluate(engine, cases: list[dict]) -> list[dict]:
    """cases: [{question, plan}]. A case passes when both plans return the same data."""
    out = []
    for case in cases:
        result = {"question": case["question"], "passed": False, "attempts": 0, "problem": ""}
        expected = engine.run_plan(case["plan"], question=f"[reference] {case['question']}")
        try:
            got = engine.ask(case["question"])
            result["attempts"] = got.attempts
            if got.clarification:
                result["problem"] = f"asked for clarification: {got.clarification}"
            elif _bag(got.rows) == _bag(expected.rows):
                result["passed"] = True
            else:
                result["problem"] = f"different result ({len(got.rows)} rows, expected {len(expected.rows)})"
        except Exception as e:  # one failing question must not stop the run
            result["problem"] = f"{type(e).__name__}: {e}"
        out.append(result)
    return out
