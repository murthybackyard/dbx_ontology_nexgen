import json
import shutil
from pathlib import Path

import duckdb
import pytest
import sample_data

from ontoengine import Ontology, OntologyEngine
from ontoengine.executors import DuckDBExecutor

TTL = Path(__file__).parents[1] / "examples/insurance/insurance.ttl"


class ScriptedLLM:
    """Stands in for a model: returns queued replies and records what it was shown."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, system, messages):
        self.calls.append([dict(m) for m in messages])
        r = self.replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r)


@pytest.fixture(scope="session")
def data_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "sample.duckdb"
    sample_data.build(str(path)).close()
    return path


@pytest.fixture
def con(data_file, tmp_path):
    copy = shutil.copy(data_file, tmp_path / "db.duckdb")
    with duckdb.connect(str(copy)) as c:
        yield c


@pytest.fixture
def onto():
    return Ontology.parse(TTL)


@pytest.fixture
def engine(con, onto):
    e = OntologyEngine(DuckDBExecutor(con), sample_data.SCHEMA, "onto_meta", as_of=sample_data.AS_OF)
    e.store.setup()
    e.store.publish(onto.graph, "tester", "initial")
    return e
