"""Build and merge RDF fragments. Every ontology change, human or AI, goes through here."""
from __future__ import annotations

import re

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection

from .errors import SemanticError
from .model import Metric, Ontology
from .vocab import OWL, PROV, RDF, RDFS, RR, SEM, SH, SKOS, XSD, new_graph

# Predicates with one value: merging a new value replaces the old one.
_SINGLE = {RDFS.label, SKOS.definition, SKOS.scopeNote, SEM.status, SEM.expression, SEM.filter, SEM.formula, SEM.unit,
           SEM.aggregation, SEM.grain, SEM.timeProperty, SEM.derivedAs, SH["in"], OWL.equivalentClass, OWL.deprecated}


def merge(graph: Graph, change: Graph) -> Graph:
    out = Graph()
    for prefix, ns in graph.namespaces():
        out.bind(prefix, ns, replace=True)
    for t in graph:
        out.add(t)
    for s, p in {(s, p) for s, p, _ in change if p in _SINGLE}:
        for old in list(out.objects(s, p)):
            _drop(out, old)
            out.remove((s, p, old))
    for t in change:
        out.add(t)
    return out


def _drop(g: Graph, node) -> None:
    """Remove a blank-node tree (RDF lists, OWL restrictions) that is being replaced."""
    if isinstance(node, BNode):
        for _, p, o in list(g.triples((node, None, None))):
            g.remove((node, p, o))
            _drop(g, o)


def turtle(g: Graph) -> str:
    return g.serialize(format="turtle")


def _iri(onto: Ontology, name: str) -> URIRef:
    if not re.fullmatch(r"[A-Za-z]\w*(\.[A-Za-z]\w*)?", str(name)):
        raise SemanticError(f"'{name}' is not a valid ontology name")
    return URIRef(onto.base + name)


def describe_term(g: Graph, iri, info: dict) -> None:
    for key, pred in (("label", RDFS.label), ("definition", SKOS.definition), ("note", SKOS.scopeNote)):
        if info.get(key):
            g.add((iri, pred, Literal(str(info[key]).strip())))
    label = str(info.get("label", "")).lower()
    for s in info.get("synonyms") or []:
        if s.strip() and s.strip().lower() != label:
            g.add((iri, SKOS.altLabel, Literal(s.strip())))


def entity_graph(onto: Ontology, name: str, table: str, key: list[str], key_columns: list[str], info: dict) -> Graph:
    g, c = new_graph(onto.base), _iri(onto, name)
    g.add((c, RDF.type, OWL.Class))
    g.add((c, RDF.type, SEM.Entity))
    describe_term(g, c, info)
    if key:
        lst = BNode()
        Collection(g, lst, [_iri(onto, k) for k in key])
        g.add((c, OWL.hasKey, lst))
    if info.get("time_property"):
        g.add((c, SEM.timeProperty, _iri(onto, info["time_property"])))
    tm, lt, sm = URIRef(onto.base + f"{name}_map"), BNode(), URIRef(onto.base + f"{name}_subject")
    g.add((tm, RDF.type, RR.TriplesMap))
    g.add((tm, RR.logicalTable, lt))
    g.add((lt, RR.tableName, Literal(table)))
    g.add((tm, RR.subjectMap, sm))
    g.add((sm, RR["class"], c))
    g.add((sm, RR.template, Literal(onto.base.rstrip("#") + f":{name}/" + "/".join("{%s}" % k for k in key_columns))))
    return g


def property_graph(onto: Ontology, ref: str, datatype: str, info: dict, *, column: str | None = None,
                   expression: str | None = None, values: list[str] | None = None, required: bool = False) -> Graph:
    g, p = new_graph(onto.base), _iri(onto, ref)
    cls = ref.split(".")[0]
    if p in {x.iri for e in onto.entities.values() for x in e.props.values()} | {r.iri for r in onto.rels.values()}:
        raise SemanticError(f"{ref} already exists")
    g.add((p, RDF.type, OWL.DatatypeProperty))
    g.add((p, RDFS.domain, _iri(onto, cls)))
    g.add((p, RDFS.range, URIRef(str(XSD) + datatype)))
    describe_term(g, p, info)
    for qref in info.get("qualified_by") or []:
        g.add((p, SEM.qualifiedBy, _iri(onto, qref)))
    if column:
        pom, om = URIRef(onto.base + ref.replace(".", "_") + "_map"), BNode()
        g.add((URIRef(onto.base + f"{cls}_map"), RR.predicateObjectMap, pom))
        g.add((pom, RR.predicate, p))
        g.add((pom, RR.objectMap, om))
        g.add((om, RR.column, Literal(column)))
    else:
        g.add((p, SEM.derivedAs, Literal(expression)))
    if values or required:
        g += values_graph(onto, ref, values or [], required)
    return g


def values_graph(onto: Ontology, ref: str, values: list[str], required: bool = False) -> Graph:
    """SHACL data shape. It validates the data and tells the planner which literals exist."""
    g, cls = new_graph(onto.base), ref.split(".")[0]
    node, shape = URIRef(onto.base + f"{cls}_shape"), URIRef(onto.base + ref.replace(".", "_") + "_shape")
    g.add((node, RDF.type, SH.NodeShape))
    g.add((node, SH.targetClass, _iri(onto, cls)))
    g.add((node, SH.property, shape))
    g.add((shape, RDF.type, SH.PropertyShape))
    g.add((shape, SH.path, _iri(onto, ref)))
    if values:
        lst = BNode()
        Collection(g, lst, [Literal(v) for v in values])
        g.add((shape, SH["in"], lst))
    if required:
        g.add((shape, SH.minCount, Literal(1)))
    return g


def relationship_graph(onto: Ontology, ref: str, target: str, joins: list[tuple[str, str]], label: str) -> Graph:
    g, p, cls = new_graph(onto.base), _iri(onto, ref), ref.split(".")[0]
    g.add((p, RDF.type, OWL.ObjectProperty))
    g.add((p, RDF.type, OWL.FunctionalProperty))
    g.add((p, RDFS.label, Literal(label)))
    g.add((p, RDFS.domain, _iri(onto, cls)))
    g.add((p, RDFS.range, _iri(onto, target)))
    pom, om = URIRef(onto.base + ref.replace(".", "_") + "_map"), BNode()
    g.add((URIRef(onto.base + f"{cls}_map"), RR.predicateObjectMap, pom))
    g.add((pom, RR.predicate, p))
    g.add((pom, RR.objectMap, om))
    g.add((om, RR.parentTriplesMap, URIRef(onto.base + f"{target}_map")))
    for child, parent in joins:
        j = BNode()
        g.add((om, RR.joinCondition, j))
        g.add((j, RR.child, Literal(child)))
        g.add((j, RR.parent, Literal(parent)))
    return g


def metric_graph(m: Metric, onto: Ontology, status: str = "candidate", source: str = "") -> Graph:
    g, iri = new_graph(onto.base), _iri(onto, m.name)
    if iri in {t.iri for t in (*onto.entities.values(), *onto.segments.values())}:
        raise SemanticError(f"'{m.name}' is already the name of a class")
    g.add((iri, RDF.type, SEM.AtomicMetric if m.kind == "atomic" else SEM.DerivedMetric))
    describe_term(g, iri, vars(m))
    for value, pred in ((m.aggregation, SEM.aggregation), (m.expression, SEM.expression), (m.filter, SEM.filter),
                        (m.formula, SEM.formula), (m.unit, SEM.unit), (status, SEM.status)):
        if value:
            g.add((iri, pred, Literal(value)))
    for ref, pred in ((m.grain, SEM.grain), (m.time_property, SEM.timeProperty)):
        if ref:
            g.add((iri, pred, _iri(onto, ref)))
    if source:
        g.add((iri, PROV.value, Literal(source)))
    return g


def segment_graph(onto: Ontology, info: dict) -> Graph:
    """Build an OWL defined class from {name, base, all: [{property, in} | {has: Class|Segment, via: relationship}]}."""
    missing = [k for k in ("name", "label", "definition", "base", "all") if not info.get(k)]
    if missing:
        raise SemanticError(f"Segment {info.get('name', '?')} is missing: {', '.join(missing)}")
    g, s = new_graph(onto.base), _iri(onto, info["name"])
    if info["name"] in onto.entities:
        raise SemanticError(f"'{info['name']}' is already the name of a class")
    g.add((s, RDF.type, OWL.Class))
    g.add((s, RDF.type, SEM.Segment))
    g.add((s, RDFS.subClassOf, _iri(onto, info["base"])))
    describe_term(g, s, info)
    members = [_iri(onto, info["base"])]
    for cond in info["all"]:
        r = BNode()
        g.add((r, RDF.type, OWL.Restriction))
        if cond.get("property") and cond.get("in"):
            g.add((r, OWL.onProperty, _iri(onto, cond["property"])))
            dt, lst = BNode(), BNode()
            g.add((dt, RDF.type, RDFS.Datatype))
            Collection(g, lst, [Literal(v) for v in cond["in"]])
            g.add((dt, OWL.oneOf, lst))
            g.add((r, OWL.someValuesFrom, dt))
        elif cond.get("has") and cond.get("via"):
            rel = onto.rels.get(cond["via"])
            if rel is None:
                raise SemanticError(f"Unknown relationship '{cond['via']}'. Available: {', '.join(onto.rels)}")
            if rel.source == info["base"]:
                g.add((r, OWL.onProperty, rel.iri))
            else:
                inv = BNode()
                g.add((inv, OWL.inverseOf, rel.iri))
                g.add((r, OWL.onProperty, inv))
            g.add((r, OWL.someValuesFrom, _iri(onto, cond["has"])))
        else:
            raise SemanticError("Each segment condition needs {property, in} or {has, via}")
        members.append(r)
    eq, lst = BNode(), BNode()
    Collection(g, lst, members)
    g.add((eq, RDF.type, OWL.Class))
    g.add((eq, OWL.intersectionOf, lst))
    g.add((s, OWL.equivalentClass, eq))
    return g


def deprecation_graph(onto: Ontology, ref: str) -> Graph:
    g = new_graph(onto.base)
    g.add((_iri(onto, ref), OWL.deprecated, Literal(True)))
    return g
