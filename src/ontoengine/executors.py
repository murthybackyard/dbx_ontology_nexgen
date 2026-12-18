"""Thin execution adapters. Parameters use :name syntax everywhere."""
from __future__ import annotations

import re


class SparkExecutor:
    dialect = "databricks"

    def __init__(self, spark):
        self.spark = spark

    def run(self, sql: str, /, **params) -> list[dict]:
        df = self.spark.sql(sql, args=params) if params else self.spark.sql(sql)
        return [r.asDict() for r in df.collect()]

    def check(self, sql: str) -> None:
        self.spark.sql(sql).schema  # forces analysis, also on Spark Connect, without running the query


class DuckDBExecutor:
    """Local stand-in for a warehouse, used by the tests and the offline demo."""
    dialect = "duckdb"

    def __init__(self, con):
        self.con = con

    def run(self, sql: str, /, **params) -> list[dict]:
        if params:
            cur = self.con.execute(re.sub(r"(?<!:):([a-z_]+)\b", r"$\1", sql), params)
        else:
            cur = self.con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def check(self, sql: str) -> None:
        self.con.execute("EXPLAIN " + sql)
