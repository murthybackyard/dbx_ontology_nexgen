"""Synthetic insurance data for local runs. Columns match those used by the original repo's metric views.

Not your real data: values and volumes are made up, so only the mechanics can be judged from it.
"""
import random
from datetime import date, timedelta

import duckdb

SCHEMA = "insurance_demo"
AS_OF = date(2026, 12, 15)

_DDL = {
    "customers": "customer_id VARCHAR PRIMARY KEY, customer_segment VARCHAR, state VARCHAR, city VARCHAR, preferred_channel VARCHAR, customer_since DATE",
    "products": "product_id VARCHAR PRIMARY KEY, product_name VARCHAR, line_of_business VARCHAR",
    "agents": "agent_id VARCHAR PRIMARY KEY, agent_name VARCHAR, agency_id VARCHAR, state VARCHAR, channel VARCHAR",
    "employer_groups": "group_id VARCHAR PRIMARY KEY, group_name VARCHAR, industry VARCHAR, employee_count INTEGER, state VARCHAR, group_status VARCHAR",
    "policies": "policy_id VARCHAR PRIMARY KEY, customer_id VARCHAR REFERENCES insurance_demo.customers, product_id VARCHAR REFERENCES insurance_demo.products, "
                "agent_id VARCHAR REFERENCES insurance_demo.agents, policy_status VARCHAR, issue_date DATE, premium_amount DOUBLE, premium_frequency VARCHAR, face_amount DOUBLE",
    "group_policy_map": "group_id VARCHAR REFERENCES insurance_demo.employer_groups, policy_id VARCHAR REFERENCES insurance_demo.policies, PRIMARY KEY (group_id, policy_id)",
    # As in the original repo, these fact tables declare no primary key; it has to be inferred.
    "claims": "claim_id VARCHAR, policy_id VARCHAR REFERENCES insurance_demo.policies, claim_type VARCHAR, claim_status VARCHAR, claim_received_date DATE, "
              "date_of_loss DATE, denial_reason VARCHAR, submitted_amount DOUBLE, approved_amount DOUBLE, paid_amount DOUBLE",
    "payments": "payment_id VARCHAR, policy_id VARCHAR REFERENCES insurance_demo.policies, payment_date DATE, payment_amount DOUBLE, payment_type VARCHAR, payment_status VARCHAR, payment_method VARCHAR",
    "interactions": "interaction_id VARCHAR, customer_id VARCHAR REFERENCES insurance_demo.customers, interaction_date DATE, interaction_type VARCHAR, topic VARCHAR, channel VARCHAR, "
                    "resolution_status VARCHAR, sentiment VARCHAR, handle_time_minutes DOUBLE",
}


def build(path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    rnd = random.Random(7)
    con = duckdb.connect(path)
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for t in reversed(_DDL):
        con.execute(f"DROP TABLE IF EXISTS {SCHEMA}.{t}")
    for t, cols in _DDL.items():
        con.execute(f"CREATE TABLE {SCHEMA}.{t} ({cols})")

    def day(back: int) -> date:
        return AS_OF - timedelta(days=rnd.randrange(back))

    def load(table: str, rows: list[tuple]) -> None:
        def sql(v):
            return "NULL" if v is None else str(v) if isinstance(v, (int, float)) else f"'{v}'"
        values = ", ".join(f"({', '.join(map(sql, r))})" for r in rows)  # one statement: far faster than executemany
        con.execute(f"INSERT INTO {SCHEMA}.{table} VALUES {values}")

    states = ["CA", "TX", "NY", "FL", "IL"]
    customers = [(f"C{i:04}", rnd.choice(["Retail", "Affluent", "Senior", "Small Business"]), rnd.choice(states),
                  rnd.choice(["Springfield", "Riverton", "Lakeside", "Fairview"]), rnd.choice(["Phone", "Email", "Web"]), day(3000)) for i in range(400)]
    load("customers", customers)
    names = [("Term Life 20", "Life"), ("Whole Life", "Life"), ("Short Term Disability", "Disability"), ("Long Term Disability", "Disability"),
             ("Dental PPO", "Dental"), ("Vision Plus", "Vision"), ("Critical Illness", "Supplemental"), ("Accident Shield", "Supplemental")]
    load("products", [(f"P{i}", n, lob) for i, (n, lob) in enumerate(names)])
    load("agents", [(f"A{i:02}", f"Agent {i:02}", f"AG{i % 5}", rnd.choice(states), rnd.choice(["Broker", "Direct", "Captive"])) for i in range(25)])
    load("employer_groups", [(f"G{i:02}", f"Employer {i:02}", rnd.choice(["Manufacturing", "Healthcare", "Retail", "Technology"]),
                              rnd.randrange(50, 5000), rnd.choice(states), rnd.choice(["Active", "Active", "Inactive"])) for i in range(20)])
    policies = []
    for i in range(1000):
        freq = rnd.choice(["Monthly", "Quarterly", "Annual"])
        base = rnd.uniform(300, 4000)
        policies.append((f"PL{i:05}", rnd.choice(customers[:360])[0], f"P{rnd.randrange(8)}", f"A{rnd.randrange(23):02}",
                         rnd.choices(["Active", "Lapsed", "Terminated"], [7, 2, 1])[0], day(730),
                         round(base / {"Monthly": 12, "Quarterly": 4, "Annual": 1}[freq], 2), freq, rnd.choice([10, 50, 100, 250]) * 1000.0))
    load("policies", policies)
    links = {(f"G{rnd.randrange(20):02}", rnd.choice(policies)[0]) for _ in range(260)}
    load("group_policy_map", sorted(links))
    claims = []
    for i in range(1500):
        received, status, asked = day(700), rnd.choices(["Paid", "Denied", "Pending", "Approved"], [6, 2, 1, 1])[0], round(rnd.uniform(100, 6000), 2)
        approved = round(asked * rnd.uniform(0.6, 1), 2) if status in ("Paid", "Approved") else 0.0
        claims.append((f"CL{i:05}", rnd.choice(policies)[0], rnd.choice(["Medical", "Death", "Disability", "Dental"]), status, received,
                       received - timedelta(days=rnd.randrange(1, 60)), rnd.choice(["Not covered", "Late filing", "Missing documents"]) if status == "Denied" else None,
                       asked, approved, approved if status == "Paid" else 0.0))
    load("claims", claims)
    load("payments", [(f"PY{i:05}", rnd.choice(policies)[0], day(730), round(rnd.uniform(20, 900), 2),
                       rnd.choices(["Premium", "Refund", "Adjustment"], [8, 1, 1])[0], rnd.choices(["Posted", "Pending", "Returned"], [8, 1, 1])[0],
                       rnd.choice(["ACH", "Card", "Check"])) for i in range(5000)])
    load("interactions", [(f"I{i:05}", rnd.choice(customers)[0], day(365), rnd.choice(["Inbound", "Outbound"]), rnd.choice(["Billing", "Claims", "Coverage", "Enrollment"]),
                           rnd.choice(["Phone", "Chat", "Email"]), rnd.choices(["Resolved", "Escalated", "Open"], [7, 2, 1])[0],
                           rnd.choices(["Positive", "Neutral", "Negative"], [3, 5, 2])[0], round(rnd.uniform(2, 45), 1)) for i in range(2000)])
    return con


def add_coverage(con) -> None:
    """A table the ontology has never seen, to demonstrate drift detection."""
    con.execute(f"CREATE TABLE {SCHEMA}.coverage (coverage_id VARCHAR, policy_id VARCHAR, coverage_type VARCHAR, deductible_amount DOUBLE)")
    con.execute(f"INSERT INTO {SCHEMA}.coverage SELECT 'CV' || row_number() OVER (ORDER BY policy_id), policy_id, "
                f"CASE WHEN hash(policy_id) % 2 = 0 THEN 'Base' ELSE 'Rider' END, 100 + (hash(policy_id) % 10) * 50 FROM {SCHEMA}.policies")
