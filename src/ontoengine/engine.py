"""Facade: ask questions, evolve the ontology."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

from .authoring import Author, signature
from .catalog import CatalogReader
from .compiler import Compiler
from .errors import SemanticError
from .plan import Plan
from .planner import Planner, check_adhoc
from .store import OntologyStore


@dataclass
class Answer:
    question: str
    rows: list[dict] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    sql: str = ""
    trust: str = ""                 # governed | composed | none
    composed: list[dict] = field(default_factory=list)   # definitions of metrics created for this question
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    lineage: dict = field(default_factory=dict)
    clarification: str | None = None
    attempts: int = 0

    def __str__(self) -> str:
        if self.clarification:
            return f"Needs clarification: {self.clarification}"
        widths = [max([len(c), *(len(_fmt(r[c])) for r in self.rows[:20])]) for c in self.columns]
        out = [" | ".join(c.ljust(w) for c, w in zip(self.columns, widths)), "-+-".join("-" * w for w in widths)]
        out += [" | ".join(_fmt(r[c]).ljust(w) for c, w in zip(self.columns, widths)) for r in self.rows[:20]]
        if len(self.rows) > 20:
            out.append(f"... {len(self.rows) - 20} more rows")
        out.append(f"\nTrust: {self.trust}")
        out += [f"Composed metric: {m['label']} = {m.get('formula') or m.get('expression') or m.get('aggregation') or m.get('base')}"
                f" ({m['definition']})" for m in self.composed]
        out += [f"Assumption: {a}" for a in self.assumptions] + [f"Note: {w}" for w in self.warnings]
        return "\n".join(out)


def _fmt(v) -> str:
    return "" if v is None else f"{v:,.4g}" if isinstance(v, float) and abs(v) < 10 else f"{v:,.2f}" if isinstance(v, float) else str(v)


class OntologyEngine:
    """
    data_schema: where the business tables live ("catalog.schema").
    meta_schema: where versions, proposals and the query log are kept.
    """

    def __init__(self, executor, data_schema: str, meta_schema: str, llm=None, as_of: date | None = None, max_entities: int = 25):
        self.ex, self.data_schema, self.llm, self.as_of = executor, data_schema, llm, as_of
        self.store = OntologyStore(executor, meta_schema)
        self.max_entities = max_entities

    # ------------------------------------------------------------ asking
    def ask(self, question: str) -> Answer:
        """Plan, validate, compile and run. Failures raise SemanticError and are logged."""
        if not self.llm:
            raise SemanticError("ask() needs an LLM. Use run_plan() to execute a plan directly")
        version, onto = self.store.current()
        compiler = self._compiler(onto)
        try:
            plan, compiled, tries = Planner(self.llm, max_entities=self.max_entities).plan(question, onto, compiler, self._check)
            answer = self._execute(question, plan, compiled, onto, version, tries)
        except Exception as e:
            self.store.log(question=question, plan={}, adhoc=[], sql="", trust="none", version=version, attempts=0,
                           error=f"{type(e).__name__}: {e}"[:2000])
            raise
        return answer

    def run_plan(self, plan: Plan | dict, question: str = "") -> Answer:
        """Execute a semantic plan without an LLM. The same validation applies."""
        version, onto = self.store.current()
        plan = plan if isinstance(plan, Plan) else Plan.from_dict(plan)
        compiled = None
        if not plan.clarification:
            check_adhoc(plan, onto)
            compiled = self._compiler(onto).compile(plan)
        return self._execute(question, plan, compiled, onto, version, 0)

    def _compiler(self, onto) -> Compiler:
        return Compiler(onto, schema=self.data_schema, dialect=self.ex.dialect, as_of=self.as_of)

    def _check(self, sql: str) -> None:
        """Let the warehouse analyse the query, so type errors go back to the planner instead of the user."""
        try:
            self.ex.check(sql)
        except Exception as e:
            raise SemanticError(f"The warehouse rejected the generated query: {str(e).splitlines()[0][:400]}") from None

    def _execute(self, question, plan: Plan, compiled, onto, version, tries) -> Answer:
        adhoc = [{k: v for k, v in asdict(m).items() if v not in (None, "", []) and k not in ("iri", "status")}
                 for m in plan.adhoc_metrics]
        if plan.clarification:
            answer = Answer(question, clarification=plan.clarification, trust="none", attempts=tries)
        else:
            rows = self.ex.run(compiled.sql)
            new = self._really_new(plan, onto)
            warnings = list(compiled.warnings)
            if not rows:
                warnings.append("No rows matched. Check the filters and the time range")
            answer = Answer(
                question, rows, compiled.columns, compiled.sql, "composed" if new else "governed",
                [a for a in adhoc if a["name"] in new], plan.assumptions, warnings,
                {"ontology_version": version, "tables": compiled.tables, "properties": compiled.properties,
                 "metrics": compiled.metrics}, attempts=tries)
        self.store.log(question=question, plan=asdict(plan), adhoc=adhoc, sql=answer.sql, trust=answer.trust,
                       version=version, attempts=tries, error="")
        return answer

    @staticmethod
    def _really_new(plan: Plan, onto) -> set[str]:
        """Ad-hoc metrics that are neither equivalent to a governed one nor just a slice of one."""
        scope = onto.with_metrics(plan.adhoc_metrics)
        governed = {signature(m, onto) for m in onto.metrics.values()}
        new = set()
        for m in plan.adhoc_metrics:
            if m.kind == "restricted" or signature_or_none(m, scope) in governed:
                continue
            new.add(m.name)
        return new

    # ------------------------------------------------------------ evolving the ontology
    def author(self) -> Author:
        return Author(self.store.current()[1], self.llm)

    def sync_catalog(self, skip: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """Propose ontology changes for whatever changed in the catalog. Returns (proposal ids, skipped)."""
        a = self.author()
        ids = self.store.propose(a.sync(CatalogReader(self.ex, self.data_schema, skip).snapshot()))
        return ids, a.skipped

    def learn_from_text(self, text: str) -> list[str]:
        return self.store.propose(self.author().from_text(text))

    def learn_from_usage(self, min_uses: int = 2) -> tuple[list[str], list[str]]:
        a = self.author()
        return self.store.propose(a.from_usage(self.store.adhoc_history(), min_uses)), a.skipped


def signature_or_none(m, scope) -> str | None:
    try:
        return signature(m, scope)
    except SemanticError:
        return None
