"""Expressions written over ontology terms.

An expression is parsed into an AST and only whitelisted node types survive, so text produced
by an LLM can never introduce tables, columns, subqueries or arbitrary functions.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

import sqlglot
from sqlglot import exp

from .errors import SemanticError
from .model import NUMERIC, TEMPORAL, Ontology, Prop

_ARITH = (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Paren, exp.Neg, exp.Literal, exp.Column, exp.Identifier,
          exp.Coalesce, exp.Abs, exp.Round, exp.Nullif)
_ROW = _ARITH + (
    exp.Mod, exp.Case, exp.If, exp.And, exp.Or, exp.Not, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
    exp.In, exp.Between, exp.Is, exp.Like, exp.Null, exp.Boolean, exp.Upper, exp.Lower, exp.Year, exp.Month,
    exp.Greatest, exp.Least, exp.DateDiff, exp.TsOrDsToDate, exp.CurrentDate, exp.Var, exp.Cast, exp.DataType)


def _parse(text: str, allowed: tuple, what: str) -> exp.Expression:
    try:
        tree = sqlglot.parse_one(text, read="databricks")
    except sqlglot.errors.SqlglotError as e:
        raise SemanticError(f"Cannot parse {what} '{text}': {str(e).splitlines()[0]}") from None
    for node in tree.walk():
        if type(node) not in allowed:
            raise SemanticError(f"{what} '{text}' uses unsupported syntax: {type(node).__name__} "
                                f"('{node.sql('databricks')[:60]}')")
        # sqlglot adds DATE casts around DATEDIFF arguments; no other cast is needed or allowed.
        if isinstance(node, exp.Cast) and node.to.this not in (exp.DataType.Type.DATE, exp.DataType.Type.TIMESTAMP):
            raise SemanticError(f"{what} '{text}': only casts to DATE or TIMESTAMP are supported")
    return tree


def canonical_value(prop: Prop, value: str) -> str:
    """Match a literal to the property's allowed values, so 'denied' cannot silently match nothing."""
    if not prop.values or value in prop.values:
        return value
    for v in prop.values:
        if v.lower() == value.lower():
            return v
    raise SemanticError(f"'{value}' is not a value of {prop.name}. Allowed values: {', '.join(prop.values)}")


def parse_row(text: str, onto: Ontology, grain: str, what: str = "expression") -> tuple[exp.Expression, list[Prop]]:
    """Parse a row-level expression at `grain`. Columns come back fully qualified as Class.property."""
    tree = _parse(text, _ROW, what)
    used: dict[str, Prop] = {}

    def resolve(col: exp.Column) -> Prop:
        if col.args.get("db"):
            raise SemanticError(f"'{col.sql()}' in {what}: write properties as Class.property")
        p = onto.prop(f"{col.table}.{col.name}" if col.table else col.name, grain)
        onto.path(grain, p.cls, functional=True)  # must be many-to-one, or rows would multiply
        used[p.name] = p
        return p

    for col in list(tree.find_all(exp.Column)):
        resolve(col)
    for node in list(tree.walk()):
        col, literals = None, []
        if isinstance(node, (exp.EQ, exp.NEQ)):
            sides = [node.this, node.expression]
            col = next((s for s in sides if isinstance(s, exp.Column)), None)
            literals = [s for s in sides if isinstance(s, exp.Literal)]
        elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
            col, literals = node.this, [e for e in node.expressions if isinstance(e, exp.Literal)]
        elif isinstance(node, exp.Case) and isinstance(node.this, exp.Column):
            col, literals = node.this, [i.this for i in node.args["ifs"] if isinstance(i.this, exp.Literal)]
        if col is not None:
            p = resolve(col)
            for lit in literals:
                if lit.is_string:
                    lit.set("this", canonical_value(p, lit.this))
    return tree, list(used.values())


def render_row(tree: exp.Expression, onto: Ontology, grain: str, as_of: date,
               column: Callable[[Prop], str], _stack: tuple = ()) -> str:
    """Replace ontology properties with physical columns, expanding computed properties."""

    def swap(node):
        if isinstance(node, exp.CurrentDate):
            return exp.cast(exp.Literal.string(as_of.isoformat()), "date")
        if isinstance(node, exp.Column):
            p = onto.prop(f"{node.table}.{node.name}" if node.table else node.name, grain)
            return sqlglot.parse_one(render_prop(p, onto, as_of, column, _stack), read="databricks")
        return node

    return tree.copy().transform(swap).sql("databricks")


def render_prop(p: Prop, onto: Ontology, as_of: date, column: Callable[[Prop], str], _stack: tuple = ()) -> str:
    if p.column:
        return column(p)
    if p.name in _stack:
        raise SemanticError(f"{p.name} is defined in terms of itself")
    tree, _ = parse_row(p.derived, onto, p.cls, f"definition of {p.name}")
    return "(" + render_row(tree, onto, p.cls, as_of, column, _stack + (p.name,)) + ")"


def parse_formula(text: str) -> tuple[exp.Expression, list[str]]:
    """Parse arithmetic over metric names. Every division is guarded against zero."""
    tree = _parse(text, _ARITH, "formula")
    names = []
    for col in tree.find_all(exp.Column):
        if col.table:
            raise SemanticError(f"Formula '{text}' may only use metric names, not '{col.sql()}'")
        names.append(col.name)
    if not names:
        raise SemanticError(f"Formula '{text}' uses no metric")

    def guard(node):
        if isinstance(node, exp.Div) and not isinstance(node.expression, (exp.Literal, exp.Nullif)):
            node.set("expression", exp.Nullif(this=node.expression.copy(), expression=exp.Literal.number(0)))
        return node

    return tree.transform(guard), list(dict.fromkeys(names))


def literal(prop: Prop, value) -> str:
    """Render a filter value as a SQL literal of the property's type."""
    if prop.datatype in NUMERIC:
        try:
            return repr(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else str(float(value))
        except (TypeError, ValueError):
            raise SemanticError(f"{prop.name} is numeric; '{value}' is not a number") from None
    if prop.datatype in TEMPORAL:
        try:
            return f"DATE '{date.fromisoformat(str(value)[:10]).isoformat()}'"
        except ValueError:
            raise SemanticError(f"{prop.name} is a date; write '{value}' as YYYY-MM-DD") from None
    if prop.datatype == "boolean":
        return "TRUE" if str(value).lower() in ("true", "1", "yes") else "FALSE"
    return exp.Literal.string(canonical_value(prop, str(value))).sql("databricks")
