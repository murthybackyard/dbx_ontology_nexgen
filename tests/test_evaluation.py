import json
from pathlib import Path

import pytest
from conftest import ScriptedLLM

from ontoengine.evaluation import evaluate

CASES = json.loads((Path(__file__).parents[1] / "examples/insurance/questions.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["question"][:50])
def test_reference_plans_return_data(engine, case):
    assert engine.run_plan(case["plan"], case["question"]).rows


def test_evaluation_scores_results_not_wording(engine):
    cases = CASES[:3]
    relabelled = json.loads(json.dumps(cases[1]["plan"]).replace("Lapsed policies", "Gone").replace('"lapsed"', '"gone"'))
    wrong = {"metrics": ["policyCount"]}
    engine.llm = ScriptedLLM(cases[0]["plan"], relabelled, wrong)
    got = evaluate(engine, cases)
    assert [r["passed"] for r in got] == [True, True, False]
    assert engine.store.adhoc_history() and all("[reference]" not in h["question"] for h in engine.store.adhoc_history())
