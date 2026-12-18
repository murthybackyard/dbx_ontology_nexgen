"""Compiled plans must return the same numbers as independent hand-written SQL."""
import pytest
from rdflib import RDF

from ontoengine import Ontology
from ontoengine.compiler import Compiler
from ontoengine.errors import SemanticError
from ontoengine.plan import Plan
from ontoengine.vocab import SEM

S = "insurance_demo"
ANNUAL = "premium_amount * CASE premium_frequency WHEN 'Monthly' THEN 12 WHEN 'Quarterly' THEN 4 ELSE 1 END"


def norm(rows):
    return sorted(([round(v, 6) if isinstance(v, float) else v for v in r] for r in rows), key=repr)


def same(engine, plan, sql):
    got = engine.run_plan(plan)
    expected = engine.ex.con.execute(sql).fetchall()
    assert expected, "the hand-written query must return rows for the test to mean anything"
    assert norm(r.values() for r in got.rows) == norm(expected), got.sql
    return got


LOSS_RATIO = [
    {"name": "lossRatio", "label": "Loss ratio", "definition": "Paid claims divided by annualized premium.", "kind": "derived",
     "formula": "paidClaimAmount / annualizedPremium"}]


def test_annualized_premium_by_lob_this_year(engine):
    a = same(engine, {"metrics": ["annualizedPremium"], "dimensions": [{"property": "Product.lineOfBusiness"}], "time": {"range": "this_year"}},
             f"SELECT line_of_business, SUM({ANNUAL}) FROM {S}.policies JOIN {S}.products USING (product_id) "
             f"WHERE issue_date >= '2026-01-01' GROUP BY 1")
    assert a.trust == "governed"


def test_denial_rate_by_product_last_quarter(engine):
    same(engine, {"metrics": ["claimDenialRate"], "dimensions": [{"property": "Product.productName"}], "time": {"range": "last_quarter"}},
         f"SELECT product_name, AVG(CASE WHEN claim_status = 'Denied' THEN 1.0 ELSE 0 END) FROM {S}.claims JOIN {S}.policies USING (policy_id) "
         f"JOIN {S}.products USING (product_id) WHERE claim_received_date BETWEEN '2026-07-01' AND '2026-09-30' GROUP BY 1")


def test_new_metric_across_grains_does_not_fan_out(engine):
    """Loss ratio is in no metric view. A naive join would multiply premium by the number of claims."""
    a = same(engine, {"metrics": ["lossRatio"], "adhoc_metrics": LOSS_RATIO, "dimensions": [{"property": "Product.lineOfBusiness"}]},
             f"WITH c AS (SELECT line_of_business l, SUM(paid_amount) paid FROM {S}.claims JOIN {S}.policies USING (policy_id) JOIN {S}.products USING (product_id) GROUP BY 1), "
             f"p AS (SELECT line_of_business l, SUM({ANNUAL}) prem FROM {S}.policies JOIN {S}.products USING (product_id) GROUP BY 1) "
             f"SELECT l, COALESCE(paid, 0) / prem FROM p LEFT JOIN c USING (l)")
    assert a.trust == "composed" and a.composed[0]["name"] == "lossRatio"


def test_works_with_no_metrics_defined_at_all(engine, onto):
    g = onto.graph
    for t in (SEM.AtomicMetric, SEM.DerivedMetric):
        for m in list(g.subjects(RDF.type, t)):
            g.remove((m, None, None))
    assert not Ontology(g).metrics
    engine.store.publish(g, "tester", "no metrics")
    same(engine, {"metrics": ["medianLag"], "dimensions": [{"property": "Claim.claimType"}], "adhoc_metrics": [
        {"name": "medianLag", "label": "Median reporting lag", "definition": "Median days from loss to receipt.", "kind": "atomic",
         "grain": "Claim", "aggregation": "median", "expression": "Claim.reportingLagDays"}]},
         f"SELECT claim_type, MEDIAN(claim_received_date - date_of_loss) FROM {S}.claims GROUP BY 1")


def test_many_to_many_bridge(engine):
    a = same(engine, {"metrics": ["policyCount", "annualizedPremium"], "dimensions": [{"property": "EmployerGroup.industry"}]},
             f"SELECT industry, COUNT(*), SUM({ANNUAL}) FROM (SELECT DISTINCT industry, policy_id FROM {S}.group_policy_map "
             f"JOIN {S}.employer_groups USING (group_id)) JOIN {S}.policies USING (policy_id) GROUP BY 1")
    assert any("counted once under each" in w for w in a.warnings)


def test_received_vs_loss_date_in_november(engine):
    nov = {"start": "2026-11-01", "end": "2026-11-30"}
    same(engine, {"metrics": ["claimCount", "lossCount"], "time": nov, "adhoc_metrics": [
        {"name": "lossCount", "label": "Losses", "definition": "Claims counted by date of loss.", "kind": "atomic", "grain": "Claim",
         "aggregation": "count", "time_property": "Claim.dateOfLoss"}]},
         f"SELECT (SELECT COUNT(*) FROM {S}.claims WHERE month(claim_received_date) = 11 AND year(claim_received_date) = 2026), "
         f"(SELECT COUNT(*) FROM {S}.claims WHERE month(date_of_loss) = 11 AND year(date_of_loss) = 2026)")


def test_period_comparison(engine):
    a = same(engine, {"metrics": ["growth"], "adhoc_metrics": [
        {"name": "nowP", "label": "This year", "definition": "Receipts this year.", "kind": "restricted", "base": "postedPremiumReceipts", "time_range": {"range": "this_year"}},
        {"name": "prevP", "label": "Last year", "definition": "Receipts last year.", "kind": "restricted", "base": "postedPremiumReceipts", "time_range": {"range": "last_year"}},
        {"name": "growth", "label": "Growth", "definition": "Change in receipts year over year.", "kind": "derived", "formula": "(nowP - prevP) / prevP"}]},
        f"WITH r AS (SELECT year(payment_date) y, SUM(payment_amount) a FROM {S}.payments WHERE payment_type = 'Premium' AND payment_status = 'Posted' GROUP BY 1) "
        f"SELECT (SELECT a FROM r WHERE y = 2026) / (SELECT a FROM r WHERE y = 2025) - 1")
    assert a.trust == "composed"


def test_customers_without_claims(engine):
    same(engine, {"metrics": ["customerCount"], "dimensions": [{"property": "Customer.state"}], "filters": [{"exists": "Claim", "negate": True}]},
         f"SELECT state, COUNT(*) FROM {S}.customers WHERE customer_id NOT IN "
         f"(SELECT customer_id FROM {S}.policies JOIN {S}.claims USING (policy_id)) GROUP BY 1")


def test_owl_segment_with_inverse_relationship(engine):
    active = f"(SELECT customer_id FROM {S}.policies WHERE policy_status = 'Active')"
    same(engine, {"metrics": ["customerCount"], "filters": [{"segment": "ActiveCustomer"}]},
         f"SELECT COUNT(*) FROM {S}.customers WHERE customer_id IN {active}")
    same(engine, {"metrics": ["customerCount"], "filters": [{"segment": "ActiveCustomer", "negate": True}]},
         f"SELECT COUNT(*) FROM {S}.customers WHERE customer_id NOT IN {active}")


def test_filters_across_one_to_many_must_hold_on_the_same_row(engine):
    same(engine, {"metrics": ["annualizedPremium"], "filters": [
        {"property": "Claim.claimStatus", "op": "=", "value": "denied"}, {"property": "Claim.claimType", "op": "=", "value": "Medical"}]},
         f"SELECT SUM({ANNUAL}) FROM {S}.policies WHERE policy_id IN (SELECT policy_id FROM {S}.claims WHERE claim_status = 'Denied' AND claim_type = 'Medical')")


def test_monthly_trend_uses_each_metrics_own_date(engine):
    same(engine, {"metrics": ["claimCount", "policyCount"], "dimensions": [{"property": None, "time_grain": "month"}], "time": {"range": "last_3_months"}},
         f"SELECT m, (SELECT COUNT(*) FROM {S}.claims WHERE date_trunc('month', claim_received_date) = m), "
         f"(SELECT COUNT(*) FROM {S}.policies WHERE date_trunc('month', issue_date) = m) "
         f"FROM (VALUES (DATE '2026-09-01'), (DATE '2026-10-01'), (DATE '2026-11-01')) v(m)")


def test_top_n_having_and_listing(engine):
    a = engine.run_plan({"metrics": ["policyCount", "annualizedPremium"], "dimensions": [{"property": "Agent.agentName"}],
                         "having": [{"metric": "policyCount", "op": ">", "value": 30}], "order_by": [{"by": "policyCount", "desc": True}], "limit": 5})
    counts = [r["Policies"] for r in a.rows]
    assert len(counts) == 5 and counts == sorted(counts, reverse=True) and min(counts) > 30
    same(engine, {"subject": "Product", "dimensions": [{"property": "Product.productName"}], "filters": [{"property": "Product.lineOfBusiness", "op": "=", "value": "Life"}]},
         f"SELECT product_name FROM {S}.products WHERE line_of_business = 'Life'")


def test_sql_is_valid_databricks_dialect(onto):
    sql = Compiler(onto, schema="genie_ontology.insurance_demo").compile(Plan(
        metrics=["claimDenialRate"], dimensions=[{"property": "Customer.state"}, {"property": None, "time_grain": "month"}])).sql
    assert "`genie_ontology`.`insurance_demo`.`claims`" in sql and "DATE_TRUNC('MONTH'" in sql


def adhoc(**kw):
    return {"metrics": ["x"], "adhoc_metrics": [{"name": "x", "label": "Extra", "definition": "A metric for testing.", "kind": "atomic", "grain": "Policy", **kw}]}


@pytest.mark.parametrize("plan, message", [
    (adhoc(aggregation="sum", expression="Policy.premiumAmount"), "meaningless without Policy.premiumFrequency"),
    ({**adhoc(aggregation="sum", expression="Payment.paymentAmount"), "x": 1}, "Unknown plan fields"),
    (adhoc(aggregation="sum", expression="Claim.paidAmount"), "not connected"),  # one-to-many: would multiply rows
    (adhoc(aggregation="count", filter="Policy.policyStatus = 'Cancelled'"), "Allowed values: Active, Lapsed, Terminated"),
    (adhoc(aggregation="sum", expression="(SELECT MAX(salary) FROM hr.employees)"), "unsupported syntax"),
    (adhoc(aggregation="sum", expression="current_user()"), "unsupported syntax"),
    (adhoc(aggregation="sum"), "needs sem:expression"),
    (adhoc(aggregation="count", label=""), "missing: label"),
    ({"metrics": ["profit"]}, "Unknown metric 'profit'"),
    ({"metrics": ["policyCount"], "dimensions": [{"property": "Policy.colour"}]}, "Unknown property"),
    ({"metrics": ["claimCount"], "filters": [{"property": "Claim.claimReceivedDate", "op": ">", "value": "soon"}]}, "YYYY-MM-DD"),
])
def test_unsafe_or_meaningless_plans_are_rejected(engine, plan, message):
    with pytest.raises(SemanticError, match=message):
        engine.run_plan(plan)


def test_filter_values_cannot_inject_sql(engine):
    a = engine.run_plan({"metrics": ["customerCount"], "filters": [{"property": "Customer.customerId", "op": "=", "value": "x' OR '1'='1"}]})
    assert a.rows[0]["Customers"] == 0


def test_ambiguous_join_is_an_error_until_resolved():
    ttl = """@prefix ont: <urn:t:ont#> . @prefix sem: <urn:ontoengine:sem#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix rr: <http://www.w3.org/ns/r2rml#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    <urn:t:ont> a owl:Ontology . ont:Flight a sem:Entity ; owl:hasKey (ont:Flight.id) . ont:Airport a sem:Entity ; owl:hasKey (ont:Airport.id) .
    [] rr:logicalTable [rr:tableName "flights"] ; rr:subjectMap [rr:class ont:Flight] . [] rr:logicalTable [rr:tableName "airports"] ; rr:subjectMap [rr:class ont:Airport] .
    ont:Flight.id a owl:DatatypeProperty ; rdfs:domain ont:Flight ; rdfs:range xsd:string . [] rr:predicate ont:Flight.id ; rr:objectMap [rr:column "id"] .
    ont:Airport.id a owl:DatatypeProperty ; rdfs:domain ont:Airport ; rdfs:range xsd:string . [] rr:predicate ont:Airport.id ; rr:objectMap [rr:column "id"] .
    ont:Flight.origin a owl:ObjectProperty ; rdfs:domain ont:Flight ; rdfs:range ont:Airport . [] rr:predicate ont:Flight.origin ; rr:objectMap [rr:joinCondition [rr:child "o"; rr:parent "id"]] .
    ont:Flight.destination a owl:ObjectProperty ; rdfs:domain ont:Flight ; rdfs:range ont:Airport . [] rr:predicate ont:Flight.destination ; rr:objectMap [rr:joinCondition [rr:child "d"; rr:parent "id"]] ."""
    c = Compiler(Ontology.parse(ttl))
    with pytest.raises(SemanticError, match="Ambiguous.*via"):
        c.compile(Plan(subject="Flight", dimensions=[{"property": "Airport.id"}]))
    sql = c.compile(Plan(subject="Flight", dimensions=[{"property": "Airport.id", "via": ["Flight.origin"]},
                                                       {"property": "Airport.id", "via": ["Flight.destination"]}])).sql
    assert sql.count("JOIN `airports`") == 2
