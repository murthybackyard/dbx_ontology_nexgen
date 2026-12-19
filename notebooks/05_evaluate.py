# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 - Measure planner accuracy
# MAGIC Asks every question in `questions.json` and compares the *numbers* with a reviewed reference plan.
# MAGIC Run it after changing the model endpoint, the ontology or the prompt.

# COMMAND ----------

# MAGIC %run ./_config

# COMMAND ----------

import json

from ontoengine.evaluation import evaluate

with open("../examples/insurance/questions.json", encoding="utf-8") as f:
    results = evaluate(engine, json.load(f))
print(f"{sum(r['passed'] for r in results)} of {len(results)} correct")
for r in results:
    print("PASS" if r["passed"] else "FAIL", "|", r["question"], "|", r["problem"])

# COMMAND ----------


