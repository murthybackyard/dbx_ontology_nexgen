"""Read physical metadata (Unity Catalog or DuckDB) into one neutral snapshot."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot

from .compiler import q

MAX_VALUES = 30


@dataclass
class Column:
    name: str
    type: str
    comment: str = ""
    nulls: int = 0
    values: list[str] = field(default_factory=list)


@dataclass
class Table:
    name: str
    comment: str = ""
    rows: int = 0
    columns: dict[str, Column] = field(default_factory=dict)
    key: list[str] = field(default_factory=list)
    key_declared: bool = True
    fks: list[tuple[list[str], str, list[str]]] = field(default_factory=list)  # (columns, table, referenced columns)


def xsd_type(sql_type: str) -> str:
    for pattern, xsd in (("bool", "boolean"), ("timestamp", "dateTime"), ("date", "date"), ("double|float|real", "double"),
                         ("decimal|numeric", "decimal"), (r"u?(big|small|tiny|huge)?int(eger)?\b|long\b|short\b", "integer")):
        if re.match(pattern, sql_type.lower()):
            return xsd
    return "string"


class CatalogReader:
    def __init__(self, executor, schema: str, skip: tuple[str, ...] = ()):
        self.ex, self.schema, self.skip = executor, schema, skip

    def snapshot(self) -> dict[str, Table]:
        tables = self._duckdb() if self.ex.dialect == "duckdb" else self._unity()
        for t in tables.values():
            self._profile(t)
        self._infer_keys(tables)
        self._infer_fks(tables)
        return tables

    # ------------------------------------------------------------ declared metadata
    def _unity(self) -> dict[str, Table]:
        catalog, schema = self.schema.split(".")
        info = f"{q(catalog)}.information_schema"

        def run(sql):
            return self.ex.run(sql, schema=schema)

        tables = {r["table_name"]: Table(r["table_name"], r["comment"] or "") for r in run(
            f"SELECT table_name, comment FROM {info}.tables WHERE table_schema = :schema "
            f"AND table_type IN ('MANAGED', 'EXTERNAL') ORDER BY table_name") if r["table_name"] not in self.skip}
        for r in run(f"SELECT table_name, column_name, full_data_type, comment FROM {info}.columns "
                     f"WHERE table_schema = :schema ORDER BY table_name, ordinal_position"):
            if r["table_name"] in tables:
                tables[r["table_name"]].columns[r["column_name"]] = Column(
                    r["column_name"], r["full_data_type"], r["comment"] or "")
        for r in run(f"SELECT k.table_name, k.column_name FROM {info}.table_constraints c "
                     f"JOIN {info}.key_column_usage k ON c.constraint_schema = k.constraint_schema "
                     f"AND c.constraint_name = k.constraint_name AND c.table_name = k.table_name "
                     f"WHERE c.table_schema = :schema AND c.constraint_type = 'PRIMARY KEY' "
                     f"ORDER BY k.table_name, k.ordinal_position"):
            if r["table_name"] in tables:
                tables[r["table_name"]].key.append(r["column_name"])
        fks: dict[tuple, list] = {}
        for r in run(f"SELECT f.constraint_name, f.table_name, f.column_name, "
                     f"p.table_name AS ref_table, p.column_name AS ref_column "
                     f"FROM {info}.referential_constraints r "
                     f"JOIN {info}.key_column_usage f ON r.constraint_schema = f.constraint_schema "
                     f"AND r.constraint_name = f.constraint_name "
                     f"JOIN {info}.key_column_usage p ON r.unique_constraint_schema = p.constraint_schema "
                     f"AND r.unique_constraint_name = p.constraint_name "
                     f"AND f.position_in_unique_constraint = p.ordinal_position "
                     f"WHERE f.table_schema = :schema ORDER BY f.constraint_name, f.ordinal_position"):
            fks.setdefault((r["table_name"], r["constraint_name"], r["ref_table"]), []).append(
                (r["column_name"], r["ref_column"]))
        for (t, _, ref), pairs in fks.items():
            if t in tables and ref in tables:
                tables[t].fks.append(([a for a, _ in pairs], ref, [b for _, b in pairs]))
        return tables

    def _duckdb(self) -> dict[str, Table]:
        def run(sql):
            return self.ex.run(sql, schema=self.schema)

        tables = {r["table_name"]: Table(r["table_name"], r["comment"] or "") for r in run(
            "SELECT table_name, comment FROM duckdb_tables() WHERE schema_name = :schema ORDER BY table_name")
            if r["table_name"] not in self.skip}
        for r in run("SELECT table_name, column_name, data_type, comment FROM duckdb_columns() "
                     "WHERE schema_name = :schema ORDER BY table_name, column_index"):
            if r["table_name"] in tables:
                tables[r["table_name"]].columns[r["column_name"]] = Column(
                    r["column_name"], r["data_type"], r["comment"] or "")
        for r in run("SELECT * FROM duckdb_constraints() WHERE schema_name = :schema"):
            t = tables.get(r["table_name"])
            if t and r["constraint_type"] == "PRIMARY KEY":
                t.key = list(r["constraint_column_names"])
            elif t and r["constraint_type"] == "FOREIGN KEY" and r["referenced_table"] in tables:
                t.fks.append((list(r["constraint_column_names"]), r["referenced_table"],
                              list(r["referenced_column_names"])))
        return tables

    # ------------------------------------------------------------ profiling
    def _fq(self, t: str) -> str:
        return ".".join(q(p) for p in [*self.schema.split("."), t])

    def _run(self, sql: str) -> list[dict]:
        return self.ex.run(sqlglot.transpile(sql, read="databricks", write=self.ex.dialect)[0])

    def _profile(self, t: Table) -> None:
        cols = list(t.columns.values())
        parts = ["COUNT(*) AS n"]
        for i, c in enumerate(cols):
            parts += [f"COUNT({q(c.name)}) AS nn{i}", f"APPROX_COUNT_DISTINCT({q(c.name)}) AS d{i}"]
        r = self._run(f"SELECT {', '.join(parts)} FROM {self._fq(t.name)}")[0]
        t.rows = r["n"]
        for i, c in enumerate(cols):
            c.nulls = t.rows - r[f"nn{i}"]
            # Only code-like columns: few distinct values, each used repeatedly. Unique names and IDs never qualify.
            if xsd_type(c.type) == "string" and 0 < r[f"d{i}"] <= MAX_VALUES and r[f"d{i}"] * 2 < t.rows:
                c.values = sorted(str(v["v"]) for v in self._run(
                    f"SELECT DISTINCT {q(c.name)} AS v FROM {self._fq(t.name)} WHERE {q(c.name)} IS NOT NULL"))

    def _infer_keys(self, tables: dict[str, Table]) -> None:
        for t in tables.values():
            if t.key or not t.rows:
                continue
            for c in t.columns.values():
                if c.name.lower().endswith("_id") and not c.nulls:
                    n = self._run(f"SELECT COUNT(DISTINCT {q(c.name)}) AS n FROM {self._fq(t.name)}")[0]["n"]
                    if n == t.rows:
                        t.key, t.key_declared = [c.name], False
                        break

    def _infer_fks(self, tables: dict[str, Table]) -> None:
        """An undeclared FK is proposed only if names match and every value exists in the parent."""
        owners = {t.key[0]: t.name for t in tables.values() if len(t.key) == 1}
        for t in tables.values():
            known = {c for cols, _, _ in t.fks for c in cols}
            for c in t.columns.values():
                parent = owners.get(c.name)
                if c.name in known or parent in (None, t.name) or not t.rows:
                    continue
                orphans = self._run(
                    f"SELECT COUNT(*) AS n FROM {self._fq(t.name)} AS a WHERE a.{q(c.name)} IS NOT NULL AND NOT EXISTS "
                    f"(SELECT 1 FROM {self._fq(parent)} AS b WHERE b.{q(c.name)} = a.{q(c.name)})")[0]["n"]
                if orphans == 0:
                    t.fks.append(([c.name], parent, [c.name]))
