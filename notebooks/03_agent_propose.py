# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 - Agent: propose ontology changes
# MAGIC Runs on a schedule. It only fills the review queue; nothing changes until someone approves it.

# COMMAND ----------

# MAGIC %run ./_config

# COMMAND ----------

dbutils.widgets.text("document", "", "Business text to learn from (optional)")

ids, skipped = engine.sync_catalog(skip=("ontology_glossary",))
print(f"Catalog changes: {len(ids)} proposals")

used, more = engine.learn_from_usage(min_uses=2)
print(f"Metrics people keep composing: {len(used)} proposals")

if dbutils.widgets.get("document").strip():
    print(f"From the document: {len(engine.learn_from_text(dbutils.widgets.get('document')))} proposals")

for s in skipped + more:
    print("NEEDS ATTENTION:", s)

# COMMAND ----------

# MAGIC %md ## Does the data still satisfy the SHACL constraints?

# COMMAND ----------

from ontoengine.validation import run_data_checks

checks = run_data_checks(engine.store.current()[1], engine.ex, engine.data_schema)
bad = [c for c in checks if c["violations"]]
print(f"{len(checks)} constraints checked, {len(bad)} violated")
for c in bad:
    print(f"  {c['subject']}: {c['constraint']} ({c['violations']} rows)")
