# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC Shared setup. Every notebook runs this first. Change the widget defaults once here.

# COMMAND ----------

# MAGIC %pip install -q "rdflib>=7.0" "pyshacl>=0.26" "sqlglot>=25"

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

dbutils.widgets.text("catalog", "genie_ontology_nexgen")
dbutils.widgets.text("schema", "insurance_demo")
dbutils.widgets.text("meta_schema", "ontology_meta")
dbutils.widgets.text("llm_endpoint", "databricks-qwen35-122b-a10b")

from ontoengine import Ontology, OntologyEngine
from ontoengine.executors import SparkExecutor
from ontoengine.llm import DatabricksLLM

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ME = spark.sql("SELECT current_user() AS u").first()["u"]

engine = OntologyEngine(
    SparkExecutor(spark),
    data_schema=f"{CATALOG}.{dbutils.widgets.get('schema')}",
    meta_schema=f"{CATALOG}.{dbutils.widgets.get('meta_schema')}",
    llm=DatabricksLLM(dbutils.widgets.get("llm_endpoint")),
)
