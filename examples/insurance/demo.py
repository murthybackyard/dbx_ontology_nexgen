"""Local walkthrough on synthetic data. No Databricks workspace needed.

    python examples/insurance/demo.py                      reference plans, drift detection, promotion (no LLM)
    python examples/insurance/demo.py "your question"      plain language; needs ONTO_LLM_URL and ONTO_LLM_MODEL
                                                           (any OpenAI-compatible server, e.g. http://localhost:11434/v1)
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import sample_data  # noqa: E402

from ontoengine import Ontology, OntologyEngine  # noqa: E402
from ontoengine.executors import DuckDBExecutor  # noqa: E402
from ontoengine.llm import OpenAICompatibleLLM  # noqa: E402

con = sample_data.build()
engine = OntologyEngine(DuckDBExecutor(con), sample_data.SCHEMA, "onto_meta", as_of=sample_data.AS_OF)
engine.store.setup()
engine.store.publish(Ontology.parse(HERE / "insurance.ttl").graph, "demo", "Initial ontology")

if len(sys.argv) > 1:
    if not os.environ.get("ONTO_LLM_URL") or not os.environ.get("ONTO_LLM_MODEL"):
        sys.exit("Set ONTO_LLM_URL and ONTO_LLM_MODEL to ask in plain language.")
    engine.llm = OpenAICompatibleLLM(os.environ["ONTO_LLM_URL"], os.environ["ONTO_LLM_MODEL"], os.environ.get("ONTO_LLM_KEY", "none"))
    answer = engine.ask(sys.argv[1])
    print(answer, "\n\n" + answer.sql)
    sys.exit()

cases = {c["question"]: c["plan"] for c in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))}
loss = next(q for q in cases if "loss ratio" in q)
for question in (next(iter(cases)), loss, next(q for q in cases if "never had" in q)):
    print(f"\n### {question}\n{engine.run_plan(cases[question], question)}")

print("\n### The loss ratio is asked again, so the agent proposes it as a governed metric")
engine.run_plan(cases[loss], loss)
engine.learn_from_usage()
print("\n### Someone adds a 'coverage' table, and the agent notices")
sample_data.add_coverage(con)
engine.sync_catalog()
for p in engine.store.pending():
    print(f"- {p['kind']} {p['subject']}: {p['rationale']}")
print("Approved as version", engine.store.approve([p["id"] for p in engine.store.pending()], "demo steward"))
print(f"\n### {loss}\nTrust is now: {engine.run_plan({'metrics': ['lossRatio'], 'dimensions': [{'property': 'Product.lineOfBusiness'}]}).trust}")
