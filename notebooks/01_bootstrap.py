# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 - Create the ontology
# MAGIC `start_from`
# MAGIC * `insurance.ttl` publishes the ontology shipped in this repo, then proposes whatever your real tables add to it
# MAGIC   (for example `coverage`, whose columns were not known when it was written).
# MAGIC * `scratch` starts empty: the agent documents every table from Unity Catalog metadata.
# MAGIC
# MAGIC Review and approve the proposals in `04_steward_review`.

# COMMAND ----------

# MAGIC %run ./_config

# COMMAND ----------

from pathlib import Path

dbutils.widgets.dropdown("start_from", "insurance.ttl", ["insurance.ttl", "scratch"])

engine.store.setup()
if engine.store.version():
    print(f"Already published: version {engine.store.version()}")
else:
    seed = (Ontology.empty("urn:insurance:ont#") if dbutils.widgets.get("start_from") == "scratch"
            else Ontology.parse(Path("../examples/insurance/insurance.ttl").resolve()))
    print("Published version", engine.store.publish(seed.graph, ME, "Initial ontology"))

# COMMAND ----------

ids, skipped = engine.sync_catalog(skip=("ontology_glossary",))
print(f"{len(ids)} proposals are waiting for review")
for s in skipped:
    print("NEEDS ATTENTION:", s)
