"""Deterministic compiler: semantic plan + ontology -> SQL.

Correctness rules enforced here, independent of what the LLM asked for:
  * every metric is aggregated at its own grain in its own block, then blocks are aligned on the
    dimensions, so combining e.g. claims and premium can never multiply rows;
  * a dimension across a one-to-many relationship is de-duplicated on the grain's key first;
  * a filter across a one-to-many relationship becomes EXISTS instead of a join;
  * ambiguous join paths, unknown values and meaningless aggregates are errors, not guesses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import sqlglot
from rdflib import BNode, URIRef
from rdflib.collection import Collection
from sqlglot import exp

from .errors import SemanticError
from .expressions import literal, parse_formula, parse_row, render_prop, render_row
from .model import TEMPORAL, Metric, Ontology, Step, snake
from .plan import GRAINS, OPS, Plan, resolve_range
from .vocab import OWL, local

MAX_ROWS = 10_000
_ZERO_IF_EMPTY = {"count", "count_distinct", "sum"}


@dataclass
class Compiled:
    sql: str
    columns: list[str]
    warnings: list[str]
    tables: list[str]
    properties: list[str]
    metrics: list[str]


@dataclass(frozen=True)
class Atom:
    metric: str
    filter: str | None
    period: tuple[date, date] | None


@dataclass
class Block:
    grain: str
    time_property: str | None
    period: tuple[date, date] | None
    atoms: list[Atom] = field(default_factory=list)


def q(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def _and(*parts: str | None) -> str | None:
    parts = [p for p in parts if p]
    return " AND ".join(f"({p})" for p in parts) if len(parts) > 1 else (parts[0] if parts else None)


class Scope:
    """FROM clause of one SELECT. Aliases are keyed by join path, so two routes to the same class coexist."""

    def __init__(self, c: "Compiler", root: str):
        self.c, self.root = c, root
        self.aliases: dict[tuple[Step, ...], str] = {(): c.new_alias(root)}
        self.joins: list[str] = []

    def alias(self, path: tuple[Step, ...]) -> str:
        for i in range(1, len(path) + 1):
            p = path[:i]
            if p not in self.aliases:
                target = self.c.target(p[-1])
                a = self.aliases[p] = self.c.new_alias(target)
                kind = "LEFT JOIN" if p[-1].forward else "INNER JOIN"
                self.joins.append(f"{kind} {self.c.table(target)} AS {a} "
                                  f"ON {self.c.on(p[-1], self.aliases[p[:-1]], a)}")
        return self.aliases[path]

    def column(self, prefix: tuple[Step, ...], cls: str):
        """Resolver for properties referenced by an expression anchored at `cls`, reached through `prefix`."""
        def resolve(p):
            self.c.used_props.add(p.name)
            return f"{self.alias(prefix + self.c.onto.path(cls, p.cls, functional=True))}.{q(p.column)}"
        return resolve

    def from_sql(self) -> str:
        return " ".join([f"{self.c.table(self.root)} AS {self.aliases[()]}", *self.joins])


class Compiler:
    def __init__(self, onto: Ontology, *, schema: str = "", dialect: str = "databricks", as_of: date | None = None):
        self.onto, self.schema, self.dialect = onto, schema, dialect
        self.as_of = as_of or date.today()

    # ------------------------------------------------------------ physical names
    def table(self, cls: str) -> str:
        self.used_tables.add(cls)
        name = self.onto.entity(cls).table
        parts = name.split(".")
        if len(parts) < 3 and self.schema:
            parts = self.schema.split(".") + parts[-1:]
        return ".".join(q(p) for p in parts)

    def new_alias(self, cls: str) -> str:
        self._n += 1
        return f"{snake(cls)}_{self._n}"

    def target(self, step: Step) -> str:
        r = self.onto.rels[step.rel]
        return r.target if step.forward else r.source

    def on(self, step: Step, left: str, right: str) -> str:
        r = self.onto.rels[step.rel]
        pairs = [(c, p) if step.forward else (p, c) for c, p in r.joins]
        return " AND ".join(f"{left}.{q(a)} = {right}.{q(b)}" for a, b in pairs)

    # ------------------------------------------------------------ entry point
    def compile(self, plan: Plan) -> Compiled:
        self._n = 0
        self.used_tables, self.used_props, self.warnings = set(), set(), []
        if plan.adhoc_metrics:
            clash = [m.name for m in plan.adhoc_metrics if m.name in self.onto.metrics]
            if clash:
                raise SemanticError(f"Ad-hoc metric reuses the governed name(s) {', '.join(clash)}. "
                                    f"Use the governed metric, or choose another name")
            base, self.onto = self.onto, self.onto.with_metrics(plan.adhoc_metrics)
            try:
                return self._compile(plan)
            finally:
                self.onto = base
        return self._compile(plan)

    def _compile(self, plan: Plan) -> Compiled:
        onto = self.onto
        self.plan = plan
        self._check_dimensions()
        atoms: dict[Atom, str] = {}
        finals = [(name, self._expand(self._metric(name), None, None, atoms, ())) for name in plan.metrics]
        having = []
        for h in plan.having:
            if h.get("op") not in ("=", "!=", ">", ">=", "<", "<=") or not isinstance(h.get("value"), (int, float)):
                raise SemanticError("'having' needs metric, a comparison op and a numeric value")
            tree = self._expand(self._metric(h.get("metric")), None, None, atoms, ())
            having.append(f"({tree.sql('databricks')}) {h['op']} {h['value']!r}")

        blocks = self._blocks(atoms)
        if len({b.period for b in blocks}) > 1 and any(d.get("time_grain") for d in plan.dimensions):
            raise SemanticError("Metrics with different time ranges cannot be shown by day/week/month/quarter/year. "
                                "Drop the time dimension, or use one shared 'time' range")

        dims = [f"d{i}" for i in range(len(plan.dimensions))]
        arms = [self._block_sql(b, atoms, dims) for b in blocks]
        group = f" GROUP BY {', '.join(dims)}" if dims else ""
        merged = []
        for atom, col in atoms.items():
            agg = onto.metrics[atom.metric].aggregation
            merged.append(f"COALESCE(MAX({col}), 0) AS {col}" if agg in _ZERO_IF_EMPTY else f"MAX({col}) AS {col}")
        inner = f"SELECT {', '.join(dims + merged)} FROM ({' UNION ALL '.join(arms)}) AS u{group}"

        labels = self._labels(plan)
        select = [f"{d} AS {q(l)}" for d, l in zip(dims, labels)]
        select += [f"{t.sql('databricks')} AS {q(l)}" for (_, t), l in zip(finals, labels[len(dims):])]
        sql = f"SELECT {', '.join(select)} FROM ({inner}) AS g"
        if having:
            sql += " WHERE " + " AND ".join(having)
        sql += self._order(plan, dims, finals) + f" LIMIT {min(plan.limit or MAX_ROWS, MAX_ROWS)}"

        return Compiled(
            sql=sqlglot.transpile(sql, read="databricks", write=self.dialect, pretty=True)[0],
            columns=labels, warnings=list(dict.fromkeys(self.warnings)),
            tables=sorted(onto.entity(c).table for c in self.used_tables),
            properties=sorted(self.used_props), metrics=sorted({a.metric for a in atoms}))

    # ------------------------------------------------------------ metrics
    def _metric(self, name: str) -> Metric:
        if name not in self.onto.metrics:
            raise SemanticError(f"Unknown metric '{name}'. Define it in adhoc_metrics, or use one of: "
                                f"{', '.join(self.onto.metrics) or '(no governed metrics yet)'}")
        return self.onto.metrics[name]

    def _expand(self, m: Metric, filt, period, atoms: dict, stack: tuple) -> exp.Expression:
        """Rewrite a metric as arithmetic over atoms (single aggregations)."""
        if m.name in stack:
            raise SemanticError(f"Metric {m.name} is defined in terms of itself")
        period = period or resolve_range(m.time_range, self.as_of)
        if m.kind == "atomic":
            self.check_atomic(m)
            col = atoms.setdefault(Atom(m.name, filt, period), f"m{len(atoms)}")
            return exp.column(col)
        if m.kind == "restricted":
            if not m.base or not (m.filter or m.time_range):
                raise SemanticError(f"Restricted metric {m.name} needs 'base' plus a 'filter' or 'time_range'")
            return self._expand(self._metric(m.base), _and(filt, m.filter), period, atoms, stack + (m.name,))
        if not m.formula:
            raise SemanticError(f"Derived metric {m.name} needs a 'formula'")
        tree, names = parse_formula(m.formula)
        parts = {n: self._expand(self._metric(n), filt, period, atoms, stack + (m.name,)) for n in names}
        return tree.transform(lambda n: exp.paren(parts[n.name].copy()) if isinstance(n, exp.Column) else n)

    def check_atomic(self, m: Metric) -> None:
        """Semantic checks SHACL cannot express, because they need the expression parsed."""
        self.onto.entity(m.grain)
        refs = []
        if m.expression:
            refs = parse_row(m.expression, self.onto, m.grain, f"expression of {m.name}")[1]
        elif m.aggregation != "count":
            raise SemanticError(f"Metric {m.name}: '{m.aggregation}' needs an expression")
        used = {p.name for p in refs}
        if m.filter:
            used |= {p.name for p in parse_row(m.filter, self.onto, m.grain, f"filter of {m.name}")[1]}
        if m.time_property:
            self._time_prop(m.time_property, m.grain)
        if m.aggregation in ("count", "count_distinct"):
            return
        plan = getattr(self, "plan", None)
        if plan:
            used |= {f["property"] for f in plan.filters if f.get("property") and f.get("op") in ("=", "in")}
            used |= {d["property"] for d in plan.dimensions if d.get("property")}
        for p in refs:
            if missing := [x for x in p.qualified_by if x not in used]:
                raise SemanticError(
                    f"Metric {m.name}: {m.aggregation}({p.name}) is meaningless without {', '.join(missing)}. "
                    f"{p.note or 'Filter on or use those properties.'}")

    def _time_prop(self, ref: str, grain: str) -> str:
        p = self.onto.prop(ref)
        if p.datatype not in TEMPORAL:
            raise SemanticError(f"{ref} is not a date")
        self.onto.path(grain, p.cls, functional=True)
        return ref

    # ------------------------------------------------------------ blocks
    def _blocks(self, atoms: dict[Atom, str]) -> list[Block]:
        plan, t = self.plan, self.plan.time or {}
        shared = resolve_range(t, self.as_of)
        blocks: dict[tuple, Block] = {}
        for grain, own_time, atom in ([(self.onto.metrics[a.metric].grain, self.onto.metrics[a.metric].time_property, a)
                                       for a in atoms] or [(plan.subject, None, None)]):
            period = (atom.period if atom else None) or shared
            tp = None
            if period or any(d.get("property") is None for d in plan.dimensions):
                tp = own_time or t.get("property") or self.onto.entity(grain).time_property
                if not tp:
                    raise SemanticError(f"{grain} has no default date. Set time.property or remove the time filter")
                try:
                    self._time_prop(tp, grain)
                except SemanticError as e:
                    raise SemanticError(f"Date {tp} cannot be applied to a metric at {grain} grain ({e}). "
                                        f"Omit time.property to use each metric's own date") from None
            b = blocks.setdefault((grain, tp, period), Block(grain, tp, period))
            if atom:
                b.atoms.append(atom)
        return list(blocks.values())

    def _block_sql(self, b: Block, atoms: dict[Atom, str], dims: list[str]) -> str:
        onto, scope = self.onto, Scope(self, b.grain)
        base = scope.column((), b.grain)
        fanout = False
        cols, where = [], []
        for name, d in zip(dims, self.plan.dimensions):
            ref = d.get("property") or b.time_property
            p = onto.prop(ref)
            path = onto.path(b.grain, p.cls, d.get("via"))
            if any(not s.forward for s in path):
                fanout = True
                g, t = onto.entity(b.grain).label, onto.entity(p.cls).label
                self.warnings.append(f"One {g} can belong to several {t} values. It is counted once under each, so rows "
                                     f"may add up to more than the total. Any {g} with no {t} is left out.")
            sql = render_prop(p, onto, self.as_of, scope.column(path, p.cls))
            if d.get("time_grain"):
                sql = f"CAST(DATE_TRUNC('{d['time_grain'].upper()}', {sql}) AS DATE)"
            cols.append(f"{sql} AS {name}")

        where += self._filters(scope, b.grain)
        if b.period:
            p = onto.prop(b.time_property)
            c = render_prop(p, onto, self.as_of, scope.column(onto.path(b.grain, p.cls, functional=True), p.cls))
            where.append(f"{c} >= DATE '{b.period[0]}' AND {c} < DATE '{b.period[1]}'")

        aggs = []
        for a in b.atoms:
            m, col = onto.metrics[a.metric], atoms[a]
            value = "1"
            if m.expression:
                value = render_row(parse_row(m.expression, onto, b.grain)[0], onto, b.grain, self.as_of, base)
            if f := _and(m.filter, a.filter):
                cond = render_row(parse_row(f, onto, b.grain, f"filter of {m.name}")[0], onto, b.grain, self.as_of, base)
                value = f"CASE WHEN {cond} THEN {value} END"
            cols.append(f"{value} AS v{col}")
            fn = {"count_distinct": "COUNT(DISTINCT {})", "stddev": "STDDEV_SAMP({})"}.get(
                m.aggregation, m.aggregation.upper() + "({})")
            aggs.append(f"{fn.format('v' + col)} AS {col}")

        if fanout:  # keep each grain row once per dimension value before aggregating
            for i, k in enumerate(onto.entity(b.grain).key):
                cols.append(f"{base(onto.prop(k))} AS k{i}")
        rows = f"SELECT {'DISTINCT ' if fanout else ''}{', '.join(cols)} FROM {scope.from_sql()}"
        if where:
            rows += " WHERE " + " AND ".join(where)

        mine = {atoms[a] for a in b.atoms}
        by_col = dict(zip([atoms[a] for a in b.atoms], aggs))
        out = dims + [by_col[c] if c in mine else f"NULL AS {c}" for c in atoms.values()]
        group = f" GROUP BY {', '.join(dims)}" if dims else ""
        return f"SELECT {', '.join(out)} FROM ({rows}) AS r{group}"

    # ------------------------------------------------------------ filters
    def _filters(self, scope: Scope, grain: str) -> list[str]:
        onto, out = self.onto, []
        pending: dict[tuple[Step, ...], list] = {}

        def place(cls: str, via, predicate, negate=False):
            path = onto.path(grain, cls, via)
            if all(s.forward for s in path) or path in scope.aliases:
                out.append(self._join_predicates(predicate(scope, path), negate))
            else:
                pending.setdefault(path, []).append((predicate, negate))

        for f in self.plan.filters:
            if f.get("segment"):
                if f["segment"] not in onto.segments:
                    raise SemanticError(f"Unknown segment '{f['segment']}'. Available: {', '.join(onto.segments) or 'none'}")
                seg = onto.segments[f["segment"]]
                place(seg.base, f.get("via"), lambda s, p, seg=seg: self._segment(seg, s, p), bool(f.get("negate")))
            elif f.get("exists"):
                of = f.get("of") or grain
                prefix = onto.path(grain, of, functional=True)

                def where(s, p, f=f):
                    if not f.get("where"):
                        return []
                    tree, _ = parse_row(f["where"], onto, f["exists"], "where")
                    return [(render_row(tree, onto, f["exists"], self.as_of, s.column(p, f["exists"])), False)]
                out.append(self._exists(scope, prefix, onto.path(of, f["exists"], f.get("via")), where, f.get("negate")))
            elif f.get("property"):
                p = onto.prop(f["property"])
                place(p.cls, f.get("via"), lambda s, path, p=p, f=f: [(self._compare(
                    render_prop(p, onto, self.as_of, s.column(path, p.cls)), p, f), False)])
            else:
                raise SemanticError("Each filter needs 'property', 'segment' or 'exists'")

        for path, items in pending.items():
            target = onto.entity(self.target(path[-1])).label
            self.warnings.append(f"The {target} filter keeps every {onto.entity(grain).label} "
                                 f"linked to at least one matching {target}.")
            # Conditions on the same related class must hold on the same related row.
            positive = [p for p, neg in items if not neg]
            if positive:
                out.append(self._exists(scope, (), path, lambda s, p: [x for f in positive for x in f(s, p)], False))
            out += [self._exists(scope, (), path, p, True) for p, neg in items if neg]
        return out

    @staticmethod
    def _join_predicates(preds: list[tuple[str, bool]], negate: bool) -> str:
        if not negate:
            return "(" + (" AND ".join(p for p, _ in preds) or "TRUE") + ")"
        # A row with an unknown value is "not in the segment", hence the COALESCE.
        return "(" + " OR ".join(f"NOT {p}" if ex else f"NOT COALESCE({p}, FALSE)" for p, ex in preds) + ")"

    def _exists(self, scope: Scope, prefix, path, predicate, negate) -> str:
        if not path:
            raise SemanticError("'exists' must name a different class than the one being filtered")
        sub = Scope(self, self.target(path[0]))
        cond = [self.on(path[0], scope.alias(prefix), sub.aliases[()])]
        sub.alias(path[1:])
        cond += [p for p, _ in predicate(sub, path[1:])]
        return f"{'NOT ' if negate else ''}EXISTS (SELECT 1 FROM {sub.from_sql()} WHERE {' AND '.join(cond)})"

    def _compare(self, col: str, p, f: dict) -> str:
        op, v = f.get("op", "="), f.get("value")
        if op not in OPS:
            raise SemanticError(f"Unknown operator '{op}'. Use one of {', '.join(sorted(OPS))}")
        if op == "is_null":
            return f"{col} IS NULL"
        if op == "not_null":
            return f"{col} IS NOT NULL"
        if op in ("in", "not_in", "between"):
            if not isinstance(v, list) or not v or (op == "between" and len(v) != 2):
                raise SemanticError(f"'{op}' on {p.name} needs a list value")
            vals = [literal(p, x) for x in v]
            if op == "between":
                return f"{col} BETWEEN {vals[0]} AND {vals[1]}"
            return f"{col} {'NOT ' if op == 'not_in' else ''}IN ({', '.join(vals)})"
        if v is None or isinstance(v, (list, dict)):
            raise SemanticError(f"Filter on {p.name} needs a single value")
        if op in ("contains", "starts_with"):
            if p.datatype != "string":
                raise SemanticError(f"'{op}' only works on text; {p.name} is {p.datatype}")
            fn = "CONTAINS" if op == "contains" else "STARTSWITH"
            return f"{fn}(LOWER({col}), {exp.Literal.string(str(v).lower()).sql('databricks')})"
        return f"{col} {op} {literal(p, v)}"

    def _segment(self, seg, scope: Scope, path, stack: tuple = ()) -> list[tuple[str, bool]]:
        """Compile an OWL defined class: intersections of hasValue / oneOf / someValuesFrom restrictions."""
        g, onto = self.onto.graph, self.onto
        if seg.name in stack:
            raise SemanticError(f"Segment {seg.name} is defined in terms of itself")
        lst = g.value(seg.node, OWL.intersectionOf)
        out = []
        for m in (list(Collection(g, lst)) if lst is not None else [seg.node]):
            if isinstance(m, URIRef):
                if local(m) in onto.segments:
                    out += self._segment(onto.segments[local(m)], scope, path, stack + (seg.name,))
                elif local(m) != seg.base:
                    raise SemanticError(f"Segment {seg.name} intersects the unrelated class {local(m)}")
                continue
            on, value = g.value(m, OWL.onProperty), g.value(m, OWL.hasValue)
            some = g.value(m, OWL.someValuesFrom)
            one_of = g.value(some, OWL.oneOf) if some is not None else None
            if value is not None or one_of is not None:
                p = onto.prop(local(on))
                vals = [str(v) for v in (Collection(g, one_of) if one_of is not None else [value])]
                col = render_prop(p, onto, self.as_of, scope.column(path, p.cls))
                out.append((f"{col} IN ({', '.join(literal(p, v) for v in vals)})", False))
            elif some is not None:
                step = Step(local(g.value(on, OWL.inverseOf)), False) if isinstance(on, BNode) else Step(local(on), True)
                if step.rel not in onto.rels:
                    raise SemanticError(f"Segment {seg.name} uses the unknown relationship {step.rel}")
                inner = onto.segments.get(local(some))
                out.append((self._exists(scope, path, (step,), lambda s, p: self._segment(
                    inner, s, p, stack + (seg.name,)) if inner else [], False), True))
            else:
                raise SemanticError(f"Segment {seg.name} uses an unsupported OWL restriction")
        return out

    # ------------------------------------------------------------ presentation
    def _check_dimensions(self) -> None:
        for d in self.plan.dimensions:
            if d.get("time_grain") and d["time_grain"] not in GRAINS:
                raise SemanticError(f"time_grain must be one of {', '.join(sorted(GRAINS))}")
            if d.get("property") is None and not d.get("time_grain"):
                raise SemanticError("A dimension needs 'property', or 'time_grain' to group by date")
            if d.get("property"):
                p = self.onto.prop(d["property"])
                if d.get("time_grain") and p.datatype not in TEMPORAL:
                    raise SemanticError(f"{p.name} is not a date, so time_grain does not apply")

    def _labels(self, plan: Plan) -> list[str]:
        names = []
        for d in plan.dimensions:
            p = self.onto.prop(d["property"]) if d.get("property") else None
            grain = (d.get("time_grain") or "").capitalize()
            names.append((f"{p.label} ({grain.lower()})" if grain else p.label) if p else grain)
        names += [self.onto.metrics[m].label for m in plan.metrics]
        out = []
        for i, n in enumerate(names):
            if names.count(n) > 1 and i < len(plan.dimensions) and plan.dimensions[i].get("property"):
                n = f"{self.onto.entity(plan.dimensions[i]['property'].split('.')[0]).label} {n.lower()}"
            while n in out:
                n += " (2)"
            out.append(n)
        return out

    def _order(self, plan: Plan, dims: list[str], finals: list) -> str:
        targets = {name: t.sql("databricks") for name, t in finals}
        for d, spec in zip(dims, plan.dimensions):
            targets.setdefault(spec.get("property") or "time", d)
            if spec.get("time_grain"):
                targets.setdefault("time", d)
        items = []
        for o in plan.order_by:
            if o.get("by") not in targets:
                raise SemanticError(f"Cannot order by '{o.get('by')}'. Use one of: {', '.join(targets)}")
            items.append(f"{targets[o['by']]} {'DESC' if o.get('desc') else 'ASC'} NULLS LAST")
        if not items and "time" in targets:
            items = [f"{targets['time']} ASC"]
        elif not items and dims and finals:
            items = [f"{finals[0][1].sql('databricks')} DESC NULLS LAST"]
        items += [d for d in dims if not any(i.split(" ")[0] == d for i in items)]
        return f" ORDER BY {', '.join(items)}" if items else ""
