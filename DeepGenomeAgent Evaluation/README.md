# DeepGenomeAgent Evaluation

This directory contains evaluation notebooks, not figure-rendering targets.
Commands below run from the repository root. For rendering existing results,
use the [repository guide](../README.md), [Fig. 2 input guide](<../Fig. 2/README.md>),
or [ranking-data guide](<../Supplementary Fig. 12-15/PhytoBench-Gene-for_plot/README.md>).

## Public ranking data and numerical recomputation

The [anonymized scoring table](supplementary/Supplementary_Data_Expert_Rankings.tsv)
contains 600 expert–gene assignments from 120 experts and 200 genes. Each row
is one complete, no-tie R1–R5 ranking of five models. The
[codebook](supplementary/Supplementary_Data_Expert_Rankings_Codebook.tsv) defines
the fields; the [public category map](supplementary/expert_panel_category_map.tsv)
describes privacy-reviewed demographic aggregation, not row-level demographics.

For a 100-replicate preview or a separately authorized full comparison, use
the [public recomputation command](<../Supplementary Fig. 12-15/PhytoBench-Gene-for_plot/README.md#recompute-public-ranking-statistics>).
It writes independent results from public inputs without a model service.
Public recomputation cannot reconstruct individual demographics or replace
the [author-only publication refresh](<../Supplementary Fig. 12-15/PhytoBench-Gene-for_plot/README.md#author-only-publication-refresh>).

## Plackett–Luce scoring notebook

For a quick offline check, activate the [reference Python environment](../README.md#reference-environment)
and run the tests. This does not execute the full notebook.

```bash
python -m pytest tests/test_deepgenome_scoring_notebooks.py -q
```

**Running the notebook without overrides starts 10,000 successful bootstrap
replicates**, even without private inputs. It fits the public rankings, estimates
Elo-like scores and pairwise win probabilities, and computes agreement statistics.
Only the private panel composition is skipped when `DEEPGENOME_EXPERT_METADATA`
is unset. Full runs require separate authorization.

The optional notebook preview below limits resampling to 100 replicates.
Its intervals are provisional. It clears inherited private inputs and aggregate
exports for this command and saves an executed copy in a new temporary directory.

```bash
preview_dir=$(mktemp -d) &&
DEEPGENOME_SCORE_TSV= DEEPGENOME_EXPERT_METADATA= DEEPGENOME_EXPORT_DIR= \
DEEPGENOME_BOOTSTRAP_REPLICATES=100 \
  python -m nbconvert --to notebook --execute --output-dir="$preview_dir" \
  "DeepGenomeAgent Evaluation/score_plackett_luce.ipynb"
```

The notebook defaults to the linked anonymous table. `DEEPGENOME_SCORE_TSV`
can select another release with the same columns, anonymous IDs and cohort,
not the private `score.tsv` with raw `Expert` identifiers. The likelihood
functions support two or more models, but this notebook and the manuscript
CLI require the five published columns: `Gemini`, `Grok`, `OpenAI`, `Phytomni`
and `Claude`. For a separately managed export, set `DEEPGENOME_EXPORT_DIR`
to a private directory outside the publication snapshot.

## Cross-response hallucination scoring

`score_hallucination.ipynb` measures cross-response inconsistency. For each
gene and model, it compares three repeated responses over every ordered pair,
records window-level entailment judgments, and clusters mutually entailing
responses to calculate normalized semantic entropy. Structurally complete logs
are summarized with the primary `mean_directional_contradiction_ratio` and
inclusive-threshold `high_contradiction_gene_fraction`.

Neither cross-response consistency nor semantic entropy directly verifies
factual truth: a false claim repeated consistently across all three responses
can score as consistent. Exact numerical reproduction requires the recorded
judgment logs. Rerunning a drifting external judge alias can change entailment
labels and therefore does not guarantee the same results. The private query
workbook, response corpus, and judgment logs are not shipped. Compact frozen
Claude metrics used by the figures are documented in the
[Fig. 2 input guide](<../Fig. 2/README.md#gene-metric-data-ownership>).

### Prepare the evaluation environment

In a separate shell at the repository root, create and activate a dedicated
environment for the optional packages. Keep the figure environment separate:
an exact base sync can remove extras. Use this shell for the log, BERTScore
and live evaluation examples, not for the base sync.

```bash
eval_env="$HOME/.venvs/phytomni-deepgenome-eval"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --frozen --python 3.12.13 --extra deepgenome-eval
source "$eval_env/bin/activate"
```

### Aggregate recorded judgment logs

Replace the log path with the directory containing your recorded judgments.
This example requests all five models and disables live calls regardless of
earlier shell settings. No API key is needed. Each run saves a separate notebook
copy. For a subset, set the model list to the IDs present in your logs.

```bash
offline_dir=$(mktemp -d) &&
DEEPGENOME_RUN_LIVE_JUDGING=0 \
DEEPGENOME_MODEL_IDS=phytomni,gemini,claude,openai,grok \
DEEPGENOME_JUDGMENT_DIR=/absolute/path/to/frozen/judgment-logs \
  python -m nbconvert --to notebook --execute --output-dir="$offline_dir" \
  "DeepGenomeAgent Evaluation/score_hallucination.ipynb"
```

Missing or invalid logs are counted. With no valid logs, the notebook reports
`SKIPPED`; the printed prior-run reference values are not new measurements.

### Run a new live evaluation

This optional, potentially billable step requires authorization. Use the
evaluation environment above, replace the example paths and judge settings,
and supply `DEEPGENOME_API_KEY` through a private environment or secret manager.
Never paste a key into a tracked file. Install the tokenizer before the run:

```bash
python -m nltk.downloader punkt_tab
```

With `DEEPGENOME_MODEL_IDS` unset the notebook selects all five models.
Claude Research requires `DEEPGENOME_RESPONSE_ARCHIVE` (a ZIP); the other
models require `DEEPGENOME_RESPONSE_ROOT` (a directory). The example selects
the complete cohort explicitly. Use `DEEPGENOME_MODEL_IDS=claude` for a
Claude-only run without the response root, or a comma-separated subset of
the other IDs without the ZIP. A subset is not a five-model evaluation.

```bash
mkdir -p /absolute/path/to/private/new-judgments &&
judgment_dir=$(mktemp -d /absolute/path/to/private/new-judgments/run-XXXXXXXX) &&
live_dir=$(mktemp -d) &&
DEEPGENOME_MODEL_IDS=phytomni,gemini,claude,openai,grok \
DEEPGENOME_QUERY_WORKBOOK=/absolute/path/to/queries.xlsx \
DEEPGENOME_RESPONSE_ROOT=/absolute/path/to/response-corpus \
DEEPGENOME_RESPONSE_ARCHIVE=/absolute/path/to/Claude.zip \
DEEPGENOME_JUDGMENT_DIR="$judgment_dir" \
DEEPGENOME_API_BASE_URL=https://judge.example/v1 \
DEEPGENOME_API_KEY="${DEEPGENOME_API_KEY:?Supply a private judge key}" \
DEEPGENOME_JUDGE_MODEL=replace-with-pinned-model \
DEEPGENOME_RUN_LIVE_JUDGING=1 \
  python -m nbconvert --to notebook --execute --output-dir="$live_dir" \
  "DeepGenomeAgent Evaluation/score_hallucination.ipynb"
```

Keep the new `$judgment_dir` for this run. Never point live judging at archived
logs. To resume an interrupted evaluation, reuse only that run's private
directory with the same inputs and settings. The notebook reuses matching
judgments but can replace incompatible logs and updates `progress.json`.
Use the offline command above to inspect existing results without replacing them.

Missing required inputs, API settings or NLTK `punkt_tab` cause the live
preflight to fail before constructing the judge client. Record the actual
model, endpoint and `DEEPGENOME_MAX_CONCURRENT` (default 32) for later log
validation. Logs include sanitized endpoint metadata, version and checksum
information, response text and judge outputs. Keep logs and executed notebooks
private; the examples never execute a tracked notebook in place.
