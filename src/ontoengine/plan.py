"""The semantic query plan: the only thing the LLM is allowed to produce for a question."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from datetime import date, timedelta

from .errors import SemanticError
from .model import Metric

PLAN_FORMAT = """{
  "metrics": ["metricName", ...],              // existing metrics and/or names from adhoc_metrics
  "adhoc_metrics": [                            // only when no existing metric fits
    {"name": "camelCase", "label": "...", "definition": "one sentence", "kind": "atomic",
     "grain": "Class", "aggregation": "count|count_distinct|sum|avg|min|max|median|stddev",
     "expression": "row-level expression over Class.property (omit for count)",
     "filter": "optional boolean expression over Class.property",
     "time_property": "optional Class.dateProperty"},
    {"name": "...", "label": "...", "definition": "...", "kind": "derived",
     "formula": "arithmetic over metric names, e.g. paidAmount / annualizedPremium"},
    {"name": "...", "label": "...", "definition": "...", "kind": "restricted", "base": "metricName",
     "filter": "optional extra condition", "time_range": {"range": "last_year"}}   // same metric, other slice or period
  ],
  "subject": "Class",                           // only for listing questions that need no metric
  "dimensions": [
    {"property": "Class.property", "time_grain": null, "via": []},
    {"property": null, "time_grain": "day|week|month|quarter|year"}   // null = each metric's own date
  ],
  "filters": [                                  // all are ANDed
    {"property": "Class.property", "op": "=|!=|>|>=|<|<=|in|not_in|between|contains|starts_with|is_null|not_null", "value": ...},
    {"segment": "SegmentName", "negate": false},
    {"exists": "Class", "where": "optional condition on that class", "of": "Class", "negate": true}  // e.g. customers with no claims
  ],
  "time": {"range": "today|yesterday|this_week|last_week|this_month|last_month|this_quarter|last_quarter|this_year|last_year|last_N_days|last_N_months|custom",
           "start": "YYYY-MM-DD", "end": "YYYY-MM-DD (inclusive)",
           "property": "only if the user names a specific date, else omit"},
  "having": [{"metric": "metricName", "op": ">", "value": 10}],
  "order_by": [{"by": "metricName or Class.property or time", "desc": true}],
  "limit": 10,
  "assumptions": ["how you interpreted anything vague"],
  "clarification": null                          // a question for the user, ONLY if the ontology cannot answer
}"""

OPS = {"=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "contains", "starts_with", "is_null", "not_null"}
GRAINS = {"day", "week", "month", "quarter", "year"}
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass
class Plan:
    metrics: list[str] = field(default_factory=list)
    adhoc_metrics: list[Metric] = field(default_factory=list)
    subject: str | None = None
    dimensions: list[dict] = field(default_factory=list)
    filters: list[dict] = field(default_factory=list)
    time: dict | None = None
    having: list[dict] = field(default_factory=list)
    order_by: list[dict] = field(default_factory=list)
    limit: int | None = None
    assumptions: list[str] = field(default_factory=list)
    clarification: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        known = {f.name for f in fields(cls)}
        if unknown := set(d) - known:
            raise SemanticError(f"Unknown plan fields: {', '.join(sorted(unknown))}")
        d = {k: v for k, v in d.items() if v is not None}
        for k in ("metrics", "adhoc_metrics", "dimensions", "filters", "having", "order_by", "assumptions"):
            if not isinstance(d.get(k, []), list):
                raise SemanticError(f"'{k}' must be a list")
        for k in ("adhoc_metrics", "dimensions", "filters", "having", "order_by"):
            if not all(isinstance(x, dict) for x in d.get(k, [])):
                raise SemanticError(f"every item of '{k}' must be an object")
        d["adhoc_metrics"] = [metric_from_dict(m) for m in d.get("adhoc_metrics", [])]
        if not d.get("time"):
            d.pop("time", None)
        if "limit" in d and (not isinstance(d["limit"], int) or d["limit"] < 1):
            raise SemanticError("'limit' must be a positive integer")
        plan = cls(**d)
        if not plan.clarification and not plan.metrics and not (plan.subject and plan.dimensions):
            raise SemanticError("A plan needs 'metrics', or 'subject' plus 'dimensions' for a listing")
        return plan


def metric_from_dict(d: dict) -> Metric:
    missing = [k for k in ("name", "label", "definition", "kind") if not d.get(k)]
    if missing:
        raise SemanticError(f"Metric {d.get('name', '?')} is missing: {', '.join(missing)}")
    if not _NAME.match(d["name"]):
        raise SemanticError(f"Metric name '{d['name']}' must be camelCase letters and digits")
    if d["kind"] not in ("atomic", "derived", "restricted"):
        raise SemanticError(f"Metric kind '{d['kind']}' must be atomic, derived or restricted")
    allowed = {f.name for f in fields(Metric)} - {"iri", "status"}
    if unknown := set(d) - allowed:
        raise SemanticError(f"Metric {d['name']} has unknown fields: {', '.join(sorted(unknown))}")
    clean = {k: v for k, v in d.items() if v not in (None, "", [])}
    return Metric(iri=None, status="candidate", **clean)


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, 1)


def resolve_range(t: dict | None, as_of: date) -> tuple[date, date] | None:
    """Turn a named period into a half-open [start, end) pair of dates."""
    if not t or not (t.get("range") or t.get("start") or t.get("end")):
        return None
    name = t.get("range") or "custom"
    month = as_of.replace(day=1)
    quarter = date(as_of.year, 3 * ((as_of.month - 1) // 3) + 1, 1)
    week = as_of - timedelta(days=as_of.weekday())
    year = date(as_of.year, 1, 1)
    tomorrow = as_of + timedelta(days=1)
    named = {
        "today": (as_of, tomorrow), "yesterday": (as_of - timedelta(days=1), as_of),
        "this_week": (week, week + timedelta(days=7)), "last_week": (week - timedelta(days=7), week),
        "this_month": (month, _add_months(month, 1)), "last_month": (_add_months(month, -1), month),
        "this_quarter": (quarter, _add_months(quarter, 3)), "last_quarter": (_add_months(quarter, -3), quarter),
        "this_year": (year, _add_months(year, 12)), "last_year": (_add_months(year, -12), year),
    }
    if name in named:
        return named[name]
    if m := re.fullmatch(r"last_(\d{1,4})_(days|months)", name):
        n = int(m[1])
        return (tomorrow - timedelta(days=n), tomorrow) if m[2] == "days" else (_add_months(month, -n), month)
    if name == "custom":
        try:
            start = date.fromisoformat(t["start"]) if t.get("start") else date(1900, 1, 1)
            end = date.fromisoformat(t["end"]) + timedelta(days=1) if t.get("end") else date(9999, 1, 1)
        except ValueError:
            raise SemanticError("time.start and time.end must be YYYY-MM-DD") from None
        if start >= end:
            raise SemanticError("time.start is after time.end")
        return start, end
    raise SemanticError(f"Unknown time range '{name}'. Use one of {', '.join(named)}, last_N_days, last_N_months, custom")
