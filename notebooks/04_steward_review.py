# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 - Review proposals
# MAGIC List the queue, read the Turtle, then set `approve` to a comma-separated list of ids (or `all`).
# MAGIC An approval is validated again and published as one new ontology version.

# COMMAND ----------

# MAGIC %run ./_config

# COMMAND ----------

dbutils.widgets.text("approve", "", "Ids to approve")

pending = engine.store.pending()
for p in pending:
    print(f"=== {p['id']}  {p['kind']}  {p['subject']}  (from {p['source']})\n{p['rationale']}\n{p['ttl']}\n")
print(f"{len(pending)} pending")

# COMMAND ----------

choice = dbutils.widgets.get("approve").strip()
if choice:
    ids = [p["id"] for p in pending] if choice == "all" else [x.strip() for x in choice.split(",")]
    print("Published version", engine.store.approve(ids, reviewer=ME))
