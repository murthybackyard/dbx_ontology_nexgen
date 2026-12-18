"""Generate insurance.ttl from catalog metadata plus knowledge.json, through the normal authoring pipeline."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import sample_data  # noqa: E402

from ontoengine import Ontology  # noqa: E402
from ontoengine.authoring import Author  # noqa: E402
from ontoengine.catalog import CatalogReader  # noqa: E402
from ontoengine.executors import DuckDBExecutor  # noqa: E402
from ontoengine.graphs import turtle  # noqa: E402

BASE = "urn:insurance:ont#"


def build(con) -> Ontology:
    knowledge = json.loads((HERE / "knowledge.json").read_text(encoding="utf-8"))
    author = Author(Ontology.empty(BASE))
    author.sync(CatalogReader(DuckDBExecutor(con), sample_data.SCHEMA).snapshot(), knowledge["tables"])
    assert not author.skipped, author.skipped
    author.from_knowledge(knowledge)
    return author.onto


if __name__ == "__main__":
    onto = build(sample_data.build())
    (HERE / "insurance.ttl").write_text(turtle(onto.graph), encoding="utf-8")
    print(f"insurance.ttl: {len(onto.entities)} classes, {len(onto.rels)} relationships, "
          f"{len(onto.segments)} segments, {len(onto.metrics)} metrics, {len(onto.graph)} triples")
