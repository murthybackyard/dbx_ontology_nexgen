# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 - Ask anything
# MAGIC No metric view, domain or page is involved. If the metric does not exist, it is composed, validated with SHACL and
# MAGIC labelled **composed** so readers know it is not an approved definition yet.

# COMMAND ----------

# MAGIC %run ./_config

# COMMAND ----------

dbutils.widgets.text("question", "What is the loss ratio by line of business?")
answer = engine.ask(dbutils.widgets.get("question"))
print(answer)

# COMMAND ----------

# MAGIC %md ## How it was calculated

# COMMAND ----------

print(answer.lineage, "\n")
print(answer.sql)
