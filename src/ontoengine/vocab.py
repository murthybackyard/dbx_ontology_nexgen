"""Namespaces. Everything that has a W3C vocabulary uses it; `sem:` only fills the gaps (metrics)."""
from rdflib import Graph, Namespace
from rdflib.namespace import OWL, PROV, RDF, RDFS, SH, SKOS, XSD

SEM = Namespace("urn:ontoengine:sem#")
RR = Namespace("http://www.w3.org/ns/r2rml#")

__all__ = ["SEM", "RR", "OWL", "PROV", "RDF", "RDFS", "SH", "SKOS", "XSD", "new_graph", "AGGREGATIONS"]

AGGREGATIONS = {"count", "count_distinct", "sum", "avg", "min", "max", "median", "stddev"}


def new_graph(base: str) -> Graph:
    g = Graph()
    for prefix, ns in dict(ont=Namespace(base), sem=SEM, rr=RR, owl=OWL, sh=SH, skos=SKOS, prov=PROV).items():
        g.bind(prefix, ns, replace=True)
    return g


def local(iri) -> str:
    return str(iri).rsplit("#", 1)[-1]
