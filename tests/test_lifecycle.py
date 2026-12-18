"""Planner loop, SHACL gate, drift detection, agent authoring and promotion."""
import json

import pytest
import sample_data
from conftest import ScriptedLLM
from rdflib import RDFS, Graph, Literal, URIRef

from ontoengine import Ontology
from ontoengine.authoring import class_name
from ontoengine.catalog import CatalogReader, Column, Table, xsd_type
from ontoengine.errors import SemanticError, ValidationFailed
from ontoengine.graphs import merge
from ontoengine.planner import describe, relevant_entities
from ontoengine.validation import run_data_checks, validate

LOSS_RATIO_PLAN = {
    "metrics": ["lossRatio"], "dimensions": [{"property": "Product.lineOfBusiness"}],
    "adhoc_metrics": [{"name": "lossRatio", "label": "Loss ratio", "definition": "Paid claims divided by annualized premium.",
                       "kind": "derived", "formula": "paidClaimAmount / annualizedPremium"}]}


# ---------------------------------------------------------------- planner
def test_planner_repairs_its_mistake_from_the_error(engine):
    bad = {"metrics": ["claimCount"], "filters": [{"property": "Claim.claimStatus", "op": "=", "value": "Rejected"}]}
    good = {"metrics": ["claimCount"], "filters": [{"property": "Claim.claimStatus", "op": "=", "value": "Denied"}]}
    engine.llm = ScriptedLLM(bad, "```json\n" + json.dumps(good) + "\n```")
    a = engine.ask("How many claims were rejected?")
    assert a.attempts == 2 and a.rows[0]["Claims"] > 0
    assert "Allowed values: Approved, Denied, Paid, Pending" in engine.llm.calls[1][-1]["content"]


def test_planner_gives_up_and_logs(engine):
    engine.llm = ScriptedLLM("no idea", "still no idea", "nope")
    with pytest.raises(SemanticError, match="after 3 attempts"):
        engine.ask("?")
    assert "after 3 attempts" in engine.ex.run("SELECT error FROM onto_meta.semantic_query_log")[0]["error"]


def test_clarification_is_passed_through(engine):
    engine.llm = ScriptedLLM({"clarification": "There is no policy status history. Do you want today's status?"})
    assert "status history" in engine.ask("How many policies were active last year?").clarification


def test_prompt_shows_business_terms_and_hides_physical_names(onto):
    text = describe(onto)
    assert "Policy.annualizedPremium" in text and "policyholder" in text and "values: Active, Lapsed, Terminated" in text
    assert "premium_amount" not in text and "Policy.customerId" not in text


def test_large_ontologies_are_narrowed_to_relevant_connected_classes(onto):
    got = relevant_entities(onto, "claim denial rate by line of business", 5)
    assert {"Claim", "Product", "Policy"} <= got and len(got) <= 5


# ---------------------------------------------------------------- SHACL gate
def test_seed_ontology_conforms(onto):
    assert validate(onto.graph).problems == []


@pytest.mark.parametrize("ttl, message", [
    ("ont:Ghost a owl:Class, sem:Entity ; rdfs:label 'Ghost' ; skos:definition 'A class with no table.' .", "TriplesMap"),
    ("ont:m a sem:AtomicMetric ; rdfs:label 'Policies' ; skos:definition 'Duplicate of another name.' ; sem:grain ont:Policy ; sem:aggregation 'count' ; sem:status 'approved' .", "shares the name"),
    ("ont:m a sem:AtomicMetric ; rdfs:label 'Mode' ; skos:definition 'Unsupported aggregation.' ; sem:grain ont:Policy ; sem:aggregation 'mode' ; sem:expression 'faceAmount' ; sem:status 'approved' .", "aggregation"),
    ("ont:m a sem:DerivedMetric ; rdfs:label 'Loop' ; skos:definition 'Refers to itself forever.' ; sem:formula 'm / claimCount' ; sem:status 'approved' .", "in terms of itself"),
])
def test_invalid_changes_are_rejected(engine, ttl, message):
    prefixes = "".join(f"@prefix {p}: <{n}> .\n" for p, n in engine.store.current()[1].graph.namespaces())
    change = Graph().parse(data=prefixes + ttl, format="turtle")
    with pytest.raises(ValidationFailed, match=message):
        engine.store.publish(merge(engine.store.current()[1].graph, change), "tester", "bad")
    assert engine.store.version() == 1


def test_merge_replaces_single_values(onto):
    iri = onto.entities["Policy"].iri
    change = Graph()
    change.add((iri, RDFS.label, Literal("Contract")))
    assert Ontology(merge(onto.graph, change)).entities["Policy"].label == "Contract"


def test_shacl_shapes_run_as_sql_on_the_data(engine, con):
    onto = engine.store.current()[1]
    assert all(c["violations"] == 0 for c in run_data_checks(onto, engine.ex, "insurance_demo"))
    con.execute("UPDATE insurance_demo.claims SET claim_status = 'Lost' WHERE claim_id IN ('CL00001', 'CL00002')")
    bad = [c for c in run_data_checks(onto, engine.ex, "insurance_demo") if c["violations"]]
    assert [(c["subject"], c["constraint"], c["violations"]) for c in bad] == [("Claim.claimStatus", "allowed values", 2)]


# ---------------------------------------------------------------- catalog drift
def test_new_table_is_discovered_and_queryable_after_approval(engine, con):
    assert engine.sync_catalog() == ([], [])
    sample_data.add_coverage(con)
    con.execute("ALTER TABLE insurance_demo.agents ADD COLUMN license_level VARCHAR")
    ids, skipped = engine.sync_catalog()
    assert not skipped
    assert {(p["kind"], p["subject"]) for p in engine.store.pending()} == {("class", "Coverage"), ("property", "Agent.licenseLevel")}
    assert engine.sync_catalog()[0] == []  # not queued twice
    assert "Coverage" not in engine.store.current()[1].entities  # proposals change nothing by themselves
    engine.store.approve(ids, "steward")
    a = engine.run_plan({"metrics": ["annualizedPremium", "avgDeductible"], "dimensions": [{"property": "Coverage.coverageType"}], "adhoc_metrics": [
        {"name": "avgDeductible", "label": "Average deductible", "definition": "Average deductible per coverage.", "kind": "atomic", "grain": "Coverage",
         "aggregation": "avg", "expression": "Coverage.deductibleAmount"}]})
    assert {r["Coverage type"] for r in a.rows} == {"Base", "Rider"} and all(r["Average deductible"] > 0 for r in a.rows)


def test_new_values_and_dropped_columns(engine, con):
    con.execute("UPDATE insurance_demo.policies SET policy_status = 'Suspended' WHERE policy_id = 'PL00001'")
    con.execute("ALTER TABLE insurance_demo.interactions DROP COLUMN sentiment")
    ids, _ = engine.sync_catalog()
    engine.store.approve(ids, "steward")
    onto = engine.store.current()[1]
    assert "Suspended" in onto.prop("Policy.policyStatus").values
    assert "Interaction.sentiment" not in onto.entity("Interaction").props


def test_dropped_column_in_use_is_reported_not_silently_removed(engine, con):
    con.execute("ALTER TABLE insurance_demo.interactions DROP COLUMN handle_time_minutes")
    ids, skipped = engine.sync_catalog()
    assert ids == [] and "averageHandleTime" in skipped[0]


def test_catalog_inference(con):
    t = CatalogReader(engine_executor(con), "insurance_demo").snapshot()
    assert t["claims"].key == ["claim_id"] and not t["claims"].key_declared and t["policies"].key_declared
    assert t["claims"].columns["claim_status"].values == ["Approved", "Denied", "Paid", "Pending"]
    assert t["agents"].columns["agent_name"].values == []
    assert [class_name(x) for x in ("policies", "addresses", "coverage", "group_policy_map", "status")] == [
        "Policy", "Address", "Coverage", "GroupPolicyMap", "Status"]
    assert [xsd_type(x) for x in ("BIGINT", "decimal(10,2)", "TIMESTAMP_NTZ", "interval day", "INT")] == [
        "integer", "decimal", "dateTime", "string", "integer"]


def engine_executor(con):
    from ontoengine.executors import DuckDBExecutor
    return DuckDBExecutor(con)


# ---------------------------------------------------------------- agent authoring
def test_llm_documents_a_new_table(engine, con):
    sample_data.add_coverage(con)
    wrong = {"label": "Coverage", "definition": "A benefit included in a policy.", "properties": {"deductable": {"label": "x"}}}
    right = {"label": "Coverage", "definition": "A benefit included in a policy.", "synonyms": ["benefit"],
             "properties": {"deductible_amount": {"label": "Deductible", "definition": "Amount the customer pays first.", "synonyms": ["excess"]}}}
    engine.llm = ScriptedLLM(wrong, right)
    ids, _ = engine.sync_catalog()
    engine.store.approve(ids, "steward")
    assert engine.store.current()[1].prop("Coverage.deductibleAmount").synonyms == ["excess"]
    assert "PL00001" not in json.dumps(engine.llm.calls)  # row identifiers never reach the model


def test_knowledge_from_a_document(engine):
    engine.llm = ScriptedLLM({"metrics": [
        {"name": "escalatedCount", "label": "Escalated interactions", "definition": "Interactions that were escalated.", "kind": "atomic",
         "grain": "Interaction", "aggregation": "count", "filter": "Interaction.resolutionStatus = 'Escalated'"},
        {"name": "escalationRate", "label": "Escalation rate", "definition": "Share of interactions escalated.", "kind": "derived",
         "formula": "escalatedCount / interactionCount"}]})
    ids = engine.learn_from_text("Escalation rate is the share of interactions that were escalated.")
    assert "escalationRate" not in engine.store.current()[1].metrics
    engine.store.approve(ids, "steward")
    assert 0 < engine.run_plan({"metrics": ["escalationRate"]}).rows[0]["Escalation rate"] < 1


def test_repeated_adhoc_metric_is_promoted(engine):
    engine.llm = ScriptedLLM(LOSS_RATIO_PLAN, {**LOSS_RATIO_PLAN, "adhoc_metrics": [{**LOSS_RATIO_PLAN["adhoc_metrics"][0], "name": "lr"}], "metrics": ["lr"]})
    before = engine.ask("Loss ratio by line of business?")
    assert before.trust == "composed"
    assert engine.learn_from_usage() == ([], [])  # asked once: not yet worth a steward's time
    engine.ask("What is our loss ratio per LOB?")  # other name, same meaning
    ids, _ = engine.learn_from_usage()
    assert [p["subject"] for p in engine.store.pending()] == ["lossRatio"]
    engine.store.approve(ids, "steward")
    after = engine.run_plan({"metrics": ["lossRatio"], "dimensions": [{"property": "Product.lineOfBusiness"}]})
    assert after.trust == "governed" and after.rows == before.rows


def test_publishing_needs_a_person_and_can_be_rolled_back(engine):
    v1 = engine.store.at(1)
    with pytest.raises(SemanticError, match="responsible person"):
        engine.store.publish(v1.graph, " ", "x")
    assert engine.store.publish(v1.graph, "steward", "roll back") == 2
    assert isinstance(engine.store.current()[1].entities["Policy"].iri, URIRef)


def test_table_without_key_is_reported(onto):
    from ontoengine.authoring import Author
    a = Author(Ontology.empty("urn:x:ont#"))
    assert a.sync({"logs": Table("logs", rows=2, columns={"msg": Column("msg", "STRING")})}) == []
    assert "no primary key" in a.skipped[0]
