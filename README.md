# Ontology engineering framework for Databricks

Ask a business question in plain language and get an answer computed from your tables, even when nobody has defined the
metric yet. There are no metric views, domains or pages to maintain. The knowledge lives in one W3C-standard graph that
agents help to grow and people approve.

## How a question is answered

```
question
  -> planner (LLM)      writes a small JSON plan using business terms only; it never writes SQL
  -> validator          checks any new metric with SHACL, plus values, properties and grain
  -> compiler           finds tables and joins in the ontology graph and generates the SQL
  -> warehouse          analyses the SQL first, then runs it
  -> answer             rows + trust label + definitions used + lineage + SQL
       any rejection goes back to the planner with the reason, up to 3 attempts
```

Every answer carries a trust label. **governed** means it uses only approved definitions. **composed** means at least one
metric was created for this question, and its definition is shown.

### Compared with the metric-view approach

| | Metric views, domains, pages | This framework |
|---|---|---|
| New metric | Edit a view, a page and tags | Composed when asked; promoted if people keep asking |
| Metric across subject areas, such as loss ratio | Needs a purpose-built view | Each part is aggregated at its own grain, then combined |
| New table or column | Edit the views and the agent setup | Detected from the catalog, documented by the agent, approved once |
| "Never SUM premium_amount" | Text the model may ignore | A rule that rejects the query |

## Where each standard is used

| Need | Standard |
|---|---|
| Classes, properties, keys, segments such as *Active customer* | OWL 2 |
| Class to table, property to column, joins | R2RML |
| Synonyms, definitions, usage notes | SKOS |
| Ontology rules ([meta_shapes.ttl](src/ontoengine/resources/meta_shapes.ttl)) and data rules | SHACL |
| The question a promoted metric came from | PROV-O |
| Metrics | [A small custom vocabulary](src/ontoengine/resources/sem.ttl), because W3C has no standard for them |

SHACL works in three places: on every ontology version before it is published, on every composed metric before it runs, and
on the data itself, where the shapes are compiled to SQL so they can check large tables.

## Run it locally

Uses DuckDB and synthetic data. No workspace or LLM is needed.

```powershell
uv venv --python 3.11 .venv
```
```powershell
uv pip install --python .venv -e ".[local]"
```
```powershell
.venv\Scripts\python.exe examples\insurance\demo.py
```
```powershell
.venv\Scripts\python.exe -m pytest -q -n 4
```

To ask in plain language locally, set `ONTO_LLM_URL` and `ONTO_LLM_MODEL` to an OpenAI-compatible server and pass the
question as an argument to `demo.py`.

## Run it on Databricks

Import this folder as a Git folder, or deploy it with `databricks bundle deploy`. Set the catalog, schema and model endpoint
in the widgets of [_config.py](notebooks/_config.py), then run:

1. [01_bootstrap](notebooks/01_bootstrap.py) publishes the insurance ontology and proposes whatever your real tables add.
   Choose `scratch` to have the agent build one from Unity Catalog metadata instead.
2. [04_steward_review](notebooks/04_steward_review.py) to approve the proposals.
3. [05_evaluate](notebooks/05_evaluate.py) to measure accuracy on 16 questions before anyone relies on it.
4. [02_ask](notebooks/02_ask.py) to ask questions.

[03_agent_propose](notebooks/03_agent_propose.py) is also a daily job in [databricks.yml](databricks.yml). It is deployed paused.

You need `SELECT` on the business tables, permission to create the `ontology_meta` schema, and `CAN QUERY` on the endpoint.
Queries run as the user, so Unity Catalog permissions, row filters and masks apply as usual.

## How the ontology grows

Agents only create proposals, and each one has already passed validation. A named person approves it, which publishes a new
version. Any earlier version can be published again to roll back.

| Source | What gets proposed |
|---|---|
| Unity Catalog | New tables, columns, relationships and code values; deprecation of dropped ones |
| Documents and glossaries (`learn_from_text`) | Metrics, segments, computed properties, better definitions |
| Question history (`learn_from_usage`) | Metrics composed at least twice, matched by meaning rather than name |

The model sees table metadata and the distinct values of code-like columns (30 or fewer values). It never sees rows.

## Limits

- Not supported in one question: share of total, running totals and top N per group.
- Groups with no matching rows are missing from a breakdown instead of shown as zero.
- "As of" questions need history tables. Policy status, for example, is only a snapshot.
- Property names come from column names, so a column rename appears as one deprecation and one new property.
- Approvals assume one steward publishes at a time.

## Layout

| Path | Contents |
|---|---|
| [compiler.py](src/ontoengine/compiler.py) | Plan to SQL, including the rules against double counting |
| [planner.py](src/ontoengine/planner.py), [plan.py](src/ontoengine/plan.py) | Prompt, relevance search and plan format |
| [validation.py](src/ontoengine/validation.py) | SHACL gate, compile checks, data checks |
| [authoring.py](src/ontoengine/authoring.py), [catalog.py](src/ontoengine/catalog.py) | Agents, drift detection, promotion |
| [store.py](src/ontoengine/store.py) | Versions, proposals and query log in Delta tables |
| [examples/insurance](examples/insurance) | Ontology, source knowledge, evaluation questions, demo |
