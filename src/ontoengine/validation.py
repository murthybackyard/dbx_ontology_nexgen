"""Validation gate.

1. SHACL over the ontology graph (structure), with pySHACL.
2. Semantic lint: every metric, segment and computed property must actually compile.
3. SHACL data shapes compiled to SQL, so constraints run on billions of rows in the warehouse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pyshacl
from rdflib import Graph, Literal
from rdflib.collection import Collection
from sqlglot import exp

from .compiler import Compiler, q
from .errors import SemanticError, ValidationFailed
from .expressions import literal
from .model import Ontology
from .plan import Plan
from .vocab import RDF, SH, local

RESOURCES = Path(__file__).parent / "resources"


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)

    @property
    def conforms(self) -> bool:
        return not self.problems

    def raise_if_failed(self) -> None:
        if self.problems:
            raise ValidationFailed("\n".join(self.problems))


@lru_cache
def _meta_shapes() -> Graph:
    return Graph().parse(RESOURCES / "meta_shapes.ttl", format="turtle")


def shacl(graph: Graph) -> Report:
    ok, results, _ = pyshacl.validate(graph, shacl_graph=_meta_shapes(), inference="none")
    if ok:
        return Report()
    out = []
    for r in results.subjects(RDF.type, SH.ValidationResult):
        path = results.value(r, SH.resultPath)
        msg = results.value(r, SH.resultMessage)
        where = local(results.value(r, SH.focusNode)) + (f" [{local(path)}]" if path is not None and "#" in str(path) else "")
        out.append(f"{where}: {msg}")
    return Report(sorted(set(out)))


def lint(onto: Ontology) -> Report:
    out = []

    def attempt(name, fn):
        try:
            fn()
        except SemanticError as e:
            out.append(f"{name}: {e}")

    compiler = Compiler(onto)
    for e in onto.entities.values():
        for k in e.key:
            attempt(e.name, lambda k=k: onto.prop(k))
        for p in e.props.values():
            if p.derived:
                attempt(p.name, lambda p=p: compiler.compile(Plan(subject=p.cls, dimensions=[{"property": p.name}])))
    for m in onto.metrics.values():
        attempt(m.name, lambda m=m: compiler.compile(Plan(metrics=[m.name])))
    for s in onto.segments.values():
        attempt(s.name, lambda s=s: compiler.compile(Plan(
            subject=s.base, dimensions=[{"property": onto.entity(s.base).key[0]}], filters=[{"segment": s.name}])))
    return Report(out)


def validate(graph: Graph) -> Report:
    """Full gate. Lint only runs on a structurally valid graph, where its messages make sense."""
    report = shacl(graph)
    return report if not report.conforms else lint(Ontology(graph))


# ------------------------------------------------------------------ SHACL on warehouse data
def data_checks(onto: Ontology, schema: str = "", dialect: str = "databricks") -> list[dict]:
    """Compile keys, relationships and SHACL property shapes to one violation-count query each."""
    import sqlglot

    g, c = onto.graph, Compiler(onto, schema=schema)
    c._n, c.used_tables, c.used_props = 0, set(), set()
    checks = []

    def add(subject, constraint, sql):
        checks.append({"subject": subject, "constraint": constraint,
                       "sql": sqlglot.transpile(sql, read="databricks", write=dialect)[0]})

    for e in onto.entities.values():
        cols = ", ".join(q(onto.prop(k).column) for k in e.key)
        add(e.name, "unique key", f"SELECT COUNT(*) AS violations FROM "
                                  f"(SELECT {cols} FROM {c.table(e.name)} GROUP BY {cols} HAVING COUNT(*) > 1) AS d")
    for r in onto.rels.values():
        child, parent = c.table(r.source), c.table(r.target)
        on = " AND ".join(f"c.{q(a)} = p.{q(b)}" for a, b in r.joins)
        present = " AND ".join(f"c.{q(a)} IS NOT NULL" for a, _ in r.joins)
        add(r.name, "target exists", f"SELECT COUNT(*) AS violations FROM {child} AS c "
                                     f"WHERE {present} AND NOT EXISTS (SELECT 1 FROM {parent} AS p WHERE {on})")
    for e in onto.entities.values():
        for p in e.props.values():
            if not p.column:
                continue
            col = q(p.column)
            for shape in g.subjects(SH.path, p.iri):
                rules = []
                if int(g.value(shape, SH.minCount) or 0) > 0:
                    rules.append(("required", f"{col} IS NULL"))
                lst = g.value(shape, SH["in"])
                if lst is not None:
                    vals = ", ".join(exp.Literal.string(str(v)).sql("databricks") for v in Collection(g, lst))
                    rules.append(("allowed values", f"{col} NOT IN ({vals})"))
                for pred, op in ((SH.minInclusive, "<"), (SH.maxInclusive, ">"), (SH.minExclusive, "<="), (SH.maxExclusive, ">=")):
                    v = g.value(shape, pred)
                    if v is not None:
                        rules.append((f"{local(pred)} {v}", f"{col} {op} {literal(p, v.toPython() if isinstance(v, Literal) else v)}"))
                pattern = g.value(shape, SH.pattern)
                if pattern is not None:
                    rules.append((f"pattern {pattern}", f"NOT REGEXP_LIKE({col}, {exp.Literal.string(str(pattern)).sql('databricks')})"))
                for other in g.objects(shape, SH.lessThanOrEquals):
                    o = onto.prop(local(other))
                    rules.append((f"not after {o.label}", f"{col} > {q(o.column)}"))
                for name, cond in rules:
                    add(p.name, name, f"SELECT COUNT(*) AS violations FROM {c.table(e.name)} WHERE {cond}")
    return checks


def run_data_checks(onto: Ontology, executor, schema: str = "") -> list[dict]:
    return [{**c, "violations": executor.run(c["sql"])[0]["violations"]}
            for c in data_checks(onto, schema, executor.dialect)]
