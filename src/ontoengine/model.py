"""In-memory, typed view over the RDF graph. The graph stays the source of truth."""
from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.collection import Collection

from .errors import SemanticError
from .vocab import OWL, RDF, RDFS, RR, SEM, SH, SKOS, local, new_graph

NUMERIC = {"integer", "decimal", "double"}
TEMPORAL = {"date", "dateTime"}


@dataclass
class Term:
    name: str
    iri: URIRef
    label: str
    definition: str = ""
    synonyms: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class Prop(Term):
    cls: str = ""
    datatype: str = "string"
    column: str | None = None
    derived: str | None = None
    qualified_by: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)


@dataclass
class Rel(Term):
    """Functional (many-to-one) relationship from `source` to `target`."""
    source: str = ""
    target: str = ""
    joins: list[tuple[str, str]] = field(default_factory=list)  # (child column, parent column)


@dataclass
class Entity(Term):
    table: str = ""
    key: list[str] = field(default_factory=list)
    time_property: str | None = None
    props: dict[str, Prop] = field(default_factory=dict)


@dataclass
class Segment(Term):
    base: str = ""
    node: object = None


@dataclass
class Metric(Term):
    kind: str = "atomic"  # atomic | derived | restricted (restricted exists only inside a query plan)
    grain: str | None = None
    aggregation: str | None = None
    expression: str | None = None
    filter: str | None = None
    time_property: str | None = None
    formula: str | None = None
    unit: str = ""
    status: str = "approved"
    base: str | None = None
    time_range: dict | None = None


@dataclass(frozen=True)
class Step:
    """One hop of a join path. `forward` hops are many-to-one, the others multiply rows."""
    rel: str
    forward: bool


class Ontology:
    def __init__(self, graph: Graph):
        self.graph = graph
        self.base = self._base()
        self.entities: dict[str, Entity] = {}
        self.rels: dict[str, Rel] = {}
        self.segments: dict[str, Segment] = {}
        self.metrics: dict[str, Metric] = {}
        self._load()

    # ---------------------------------------------------------------- loading
    @classmethod
    def parse(cls, *sources: str | Path) -> "Ontology":
        g = Graph()
        for s in sources:
            if isinstance(s, Path):
                g.parse(s, format="turtle")
            else:
                g.parse(data=s, format="turtle")
        return cls(g)

    @classmethod
    def empty(cls, base: str) -> "Ontology":
        g = new_graph(base)
        g.add((URIRef(base.rstrip("#")), RDF.type, OWL.Ontology))
        return cls(g)

    def _base(self) -> str:
        for s in self.graph.subjects(RDF.type, OWL.Ontology):
            return str(s) + "#"
        raise SemanticError("The graph declares no owl:Ontology")

    def _term(self, iri) -> dict:
        g = self.graph
        return dict(
            name=local(iri), iri=iri,
            label=str(g.value(iri, RDFS.label) or local(iri)),
            definition=str(g.value(iri, SKOS.definition) or ""),
            synonyms=sorted(str(o) for o in g.objects(iri, SKOS.altLabel)),
            note=str(g.value(iri, SKOS.scopeNote) or ""),
        )

    def _str(self, s, p) -> str | None:
        v = self.graph.value(s, p)
        return None if v is None else str(v)

    def _ref(self, s, p) -> str | None:
        v = self.graph.value(s, p)
        return None if v is None else local(v)

    def _load(self) -> None:
        g = self.graph

        def live(type_):
            return (s for s in sorted(g.subjects(RDF.type, type_))
                    if isinstance(s, URIRef) and not g.value(s, OWL.deprecated))

        for c in live(SEM.Entity):
            e = Entity(**self._term(c), time_property=self._ref(c, SEM.timeProperty))
            key = g.value(c, OWL.hasKey)
            e.key = [local(k) for k in Collection(g, key)] if key is not None else []
            for sm in g.subjects(RR["class"], c):
                tm = g.value(None, RR.subjectMap, sm)
                e.table = str(g.value(g.value(tm, RR.logicalTable), RR.tableName))
            self.entities[e.name] = e

        for p in live(OWL.DatatypeProperty):
            dom = self._ref(p, RDFS.domain)
            if dom not in self.entities:
                continue
            pom = g.value(None, RR.predicate, p)
            col = g.value(g.value(pom, RR.objectMap), RR.column) if pom is not None else None
            values = []
            for shape in g.subjects(SH.path, p):
                lst = g.value(shape, SH["in"])
                if lst is not None:
                    values = [str(v) for v in Collection(g, lst)]
            self.entities[dom].props[local(p)] = Prop(
                **self._term(p), cls=dom, datatype=self._ref(p, RDFS.range) or "string",
                column=None if col is None else str(col), derived=self._str(p, SEM.derivedAs),
                qualified_by=sorted(local(q) for q in g.objects(p, SEM.qualifiedBy)), values=values)

        for p in live(OWL.ObjectProperty):
            src, dst = self._ref(p, RDFS.domain), self._ref(p, RDFS.range)
            if src not in self.entities or dst not in self.entities:
                continue
            om = g.value(g.value(None, RR.predicate, p), RR.objectMap)
            joins = sorted((str(g.value(j, RR.child)), str(g.value(j, RR.parent)))
                           for j in g.objects(om, RR.joinCondition))
            self.rels[local(p)] = Rel(**self._term(p), source=src, target=dst, joins=joins)

        for s in live(SEM.Segment):
            self.segments[local(s)] = Segment(
                **self._term(s), base=self._ref(s, RDFS.subClassOf), node=g.value(s, OWL.equivalentClass))

        for type_, kind in ((SEM.AtomicMetric, "atomic"), (SEM.DerivedMetric, "derived")):
            for m in live(type_):
                self.metrics[local(m)] = Metric(
                    **self._term(m), kind=kind, grain=self._ref(m, SEM.grain),
                    aggregation=self._str(m, SEM.aggregation), expression=self._str(m, SEM.expression),
                    filter=self._str(m, SEM.filter), formula=self._str(m, SEM.formula),
                    time_property=self._ref(m, SEM.timeProperty), unit=self._str(m, SEM.unit) or "",
                    status=self._str(m, SEM.status) or "approved")

    # ---------------------------------------------------------------- lookups
    def entity(self, name: str) -> Entity:
        if name not in self.entities:
            raise SemanticError(f"Unknown class '{name}'. Available classes: {', '.join(self.entities)}")
        return self.entities[name]

    def prop(self, ref: str, default_cls: str | None = None) -> Prop:
        if "." not in ref and default_cls:
            ref = f"{default_cls}.{ref}"
        cls = ref.split(".", 1)[0]
        props = self.entity(cls).props
        if ref not in props:
            raise SemanticError(f"Unknown property '{ref}'. {cls} has: {', '.join(props)}")
        return props[ref]

    def join_columns(self, cls: str) -> set[str]:
        """Foreign-key columns, which are plumbing rather than business vocabulary."""
        return {c for r in self.rels.values() if r.source == cls for c, _ in r.joins}

    # ---------------------------------------------------------------- join paths
    def path(self, src: str, dst: str, via: list[str] | None = None, functional: bool = False) -> tuple[Step, ...]:
        """Cheapest join path, strongly preferring many-to-one hops.

        Raises rather than guessing if two different paths are equally good.
        """
        self.entity(src), self.entity(dst)
        need = frozenset(via or ())
        for v in need - self.rels.keys():
            raise SemanticError(f"Unknown relationship '{v}' in via. Available: {', '.join(self.rels)}")
        if src == dst and not need:
            return ()
        edges: dict[str, list] = {}
        for r in self.rels.values():
            edges.setdefault(r.source, []).append((1, Step(r.name, True), r.target))
            if not functional:
                edges.setdefault(r.target, []).append((10, Step(r.name, False), r.source))
        tick = itertools.count()
        heap = [(0, next(tick), src, (), frozenset([src]))]
        found, best = [], None
        while heap:
            cost, _, node, steps, seen = heapq.heappop(heap)
            if best is not None and cost > best:
                break
            if node == dst and steps and need <= {s.rel for s in steps}:
                found.append(steps)
                best = cost
                continue
            for c, step, nxt in edges.get(node, ()):
                if nxt not in seen:
                    heapq.heappush(heap, (cost + c, next(tick), nxt, steps + (step,), seen | {nxt}))
        if not found:
            how = "many-to-one relationships" if functional else "any relationship"
            raise SemanticError(f"{src} is not connected to {dst} through {how}")
        if len(found) > 1:
            options = "; ".join(" -> ".join(s.rel for s in p) for p in found)
            raise SemanticError(f"Ambiguous: {src} reaches {dst} in {len(found)} ways ({options}). "
                                f"Choose one by listing its relationship in 'via'.")
        return found[0]

    # ---------------------------------------------------------------- variants
    def with_metrics(self, metrics: list[Metric]) -> "Ontology":
        clone = object.__new__(Ontology)
        clone.__dict__.update(self.__dict__)
        clone.metrics = {**self.metrics, **{m.name: replace(m) for m in metrics}}
        return clone


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


__all__ = ["Ontology", "Entity", "Prop", "Rel", "Segment", "Metric", "Step", "NUMERIC", "TEMPORAL", "snake"]
