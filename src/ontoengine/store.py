"""Versioned ontology store, proposal queue and query log, kept in plain (Delta) tables.

Only approve() and publish() create a version, both need a named person, and both re-validate.
"""
from __future__ import annotations

import json
import uuid

from rdflib import Graph

from .authoring import Draft
from .compiler import q
from .errors import SemanticError
from .graphs import merge, turtle
from .model import Ontology
from .validation import validate

_TABLES = {
    "ontology_versions": "version BIGINT, ttl STRING, author STRING, note STRING, created_at TIMESTAMP",
    "ontology_proposals": "id STRING, seq BIGINT, kind STRING, subject STRING, ttl STRING, rationale STRING, source STRING, "
                          "status STRING, reviewer STRING, review_note STRING, created_at TIMESTAMP, reviewed_at TIMESTAMP",
    "semantic_query_log": "id STRING, asked_at TIMESTAMP, question STRING, plan STRING, adhoc STRING, sql_text STRING, "
                          "trust STRING, ontology_version BIGINT, attempts BIGINT, error STRING",
}


class OntologyStore:
    def __init__(self, executor, schema: str):
        self.ex, self.schema = executor, schema
        self._cache: tuple[int, Ontology] | None = None

    def _t(self, name: str) -> str:
        sql = ".".join(q(p) for p in [*self.schema.split("."), name])
        return sql if self.ex.dialect == "databricks" else sql.replace("`", '"')

    def setup(self) -> None:
        schema = ".".join(q(p) for p in self.schema.split("."))
        self.ex.run(f"CREATE SCHEMA IF NOT EXISTS {schema if self.ex.dialect == 'databricks' else schema.replace('`', chr(34))}")
        for name, cols in _TABLES.items():
            self.ex.run(f"CREATE TABLE IF NOT EXISTS {self._t(name)} ({cols})")

    # ------------------------------------------------------------ versions
    def version(self) -> int:
        return self.ex.run(f"SELECT COALESCE(MAX(version), 0) AS v FROM {self._t('ontology_versions')}")[0]["v"]

    def current(self) -> tuple[int, Ontology]:
        v = self.version()
        if v == 0:
            raise SemanticError("No ontology has been published yet")
        if not self._cache or self._cache[0] != v:
            self._cache = (v, self.at(v))
        return self._cache

    def at(self, version: int) -> Ontology:
        rows = self.ex.run(f"SELECT ttl FROM {self._t('ontology_versions')} WHERE version = :v", v=version)
        if not rows:
            raise SemanticError(f"Ontology version {version} does not exist")
        return Ontology.parse(rows[0]["ttl"])

    def publish(self, graph: Graph, author: str, note: str) -> int:
        """Also the way to roll back: publish(store.at(n).graph, ...)."""
        if not (author or "").strip():
            raise SemanticError("Publishing needs the name of the responsible person")
        validate(graph).raise_if_failed()
        v = self.version() + 1
        self.ex.run(f"INSERT INTO {self._t('ontology_versions')} VALUES (:v, :ttl, :author, :note, CURRENT_TIMESTAMP)",
                    v=v, ttl=turtle(graph), author=author, note=note)
        return v

    # ------------------------------------------------------------ proposals
    def propose(self, drafts: list[Draft]) -> list[str]:
        """Queue drafts for review. A draft identical to one already pending or rejected is not queued again."""
        known = {(r["kind"], r["subject"], r["rationale"]) for r in self.ex.run(
            f"SELECT kind, subject, rationale FROM {self._t('ontology_proposals')} WHERE status IN ('pending', 'rejected')")}
        seq = self.ex.run(f"SELECT COALESCE(MAX(seq), 0) AS s FROM {self._t('ontology_proposals')}")[0]["s"]
        ids = []
        for d in drafts:
            if (d.kind, d.subject, d.rationale) in known:
                continue
            seq += 1
            pid = uuid.uuid4().hex[:10]
            self.ex.run(f"INSERT INTO {self._t('ontology_proposals')} VALUES (:id, :seq, :kind, :subject, :ttl, :why, "
                        f":source, 'pending', NULL, NULL, CURRENT_TIMESTAMP, NULL)",
                        id=pid, seq=seq, kind=d.kind, subject=d.subject, ttl=d.ttl, why=d.rationale, source=d.source)
            ids.append(pid)
        return ids

    def pending(self) -> list[dict]:
        return self.ex.run(f"SELECT id, kind, subject, rationale, source, ttl, created_at "
                           f"FROM {self._t('ontology_proposals')} WHERE status = 'pending' ORDER BY seq")

    def approve(self, ids: list[str], reviewer: str, note: str = "") -> int:
        """Apply proposals as one new version. All or nothing."""
        chosen = [p for p in self.pending() if p["id"] in set(ids)]
        if missing := set(ids) - {p["id"] for p in chosen}:
            raise SemanticError(f"Not pending: {', '.join(sorted(missing))}")
        if not chosen:
            raise SemanticError("Nothing to approve")
        graph = self.current()[1].graph
        for p in chosen:
            graph = merge(graph, Graph().parse(data=p["ttl"], format="turtle"))
        subjects = ", ".join(p["subject"] for p in chosen)
        v = self.publish(graph, reviewer, note or f"Approved: {subjects}")
        for p in chosen:
            self._review(p["id"], "approved", reviewer, note)
        return v

    def reject(self, proposal_id: str, reviewer: str, note: str) -> None:
        self._review(proposal_id, "rejected", reviewer, note)

    def _review(self, pid, status, reviewer, note) -> None:
        self.ex.run(f"UPDATE {self._t('ontology_proposals')} SET status = :status, reviewer = :reviewer, "
                    f"review_note = :note, reviewed_at = CURRENT_TIMESTAMP WHERE id = :id",
                    status=status, reviewer=reviewer, note=note, id=pid)

    # ------------------------------------------------------------ query log
    def log(self, *, question, plan, adhoc, sql, trust, version, attempts, error) -> None:
        self.ex.run(f"INSERT INTO {self._t('semantic_query_log')} VALUES (:id, CURRENT_TIMESTAMP, :question, :plan, :adhoc, "
                    f":sql, :trust, :version, :attempts, :error)",
                    id=uuid.uuid4().hex, question=question, plan=json.dumps(plan, default=str), adhoc=json.dumps(adhoc),
                    sql=sql or "", trust=trust, version=version, attempts=attempts, error=error or "")

    def adhoc_history(self) -> list[dict]:
        rows = self.ex.run(f"SELECT question, adhoc FROM {self._t('semantic_query_log')} "
                           f"WHERE adhoc <> '[]' AND error = '' AND question NOT LIKE '[reference]%' ORDER BY asked_at")
        return [{"question": r["question"], "adhoc": json.loads(r["adhoc"])} for r in rows]
