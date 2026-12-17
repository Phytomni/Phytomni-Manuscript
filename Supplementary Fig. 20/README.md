# Supplementary Fig. 20: external benchmark inputs

The notebook renders the four SeedBench task summaries (panel a) and the
AA-Omniscience hallucination-rate comparison (panel b). The existing
`output/supplementary_fig.20.pdf` basename, four task facets, eight-model colors
and order, 0-1 axis, and 14 x 8 inch size are preserved. Panel b is written to
`output/supplementary_fig.20b.pdf`. Display spellings use `o3` and
`Claude-Opus-4.1`.

## Reproduce the figure

Prepare the locked Python and R environments following the repository
[README](../README.md#reference-environment), activate Python, and set `R_LIBS_USER` to the prepared
R library. Then run from the repository root:

```bash
./reproduce.sh run --target supp-20 --timeout 600
```

The safe runner reads the frozen files below and writes fresh PDFs to
`output/`. It does not need an API key or an evaluator.
Tracked notebooks retain no executed outputs. The executable input/output
contract is [reproduce.manifest.yaml](../reproduce.manifest.yaml).

## Frozen data dictionary

`SeedBench-for_plot.tsv` has 32 rows: four tasks by eight models. Each
(`Task`, `Model`) pair is unique, and every task contains the same eight models.

| Field | Definition |
|---|---|
| `Task` | QA-1, QA-2, QA-3, or QA-4 |
| `Metric` | Accuracy, Macro-F1, or ROUGE-L F1, as specified below |
| `Model` | Canonical model identifier and figure label |
| `Score` | Task-specific summary on the 0-1 scale, at the existing four-decimal precision |
| `N` | Number of questions: 235, 218, 269, and 277 for QA-1 through QA-4 |

QA-1 and QA-2 retain the supplied summary values exactly. QA-1 is single-choice
accuracy. The retained QA-2 definition first averages per-sample precision and
recall and then takes their harmonic mean; it is not the average of per-item
F1. This refresh does not redefine that metric or alter either summary row.

For QA-3 and QA-4, the author confirmed the full 269- and 277-question cohorts
and their existing per-item ROUGE-L F1 scores as final. The summaries are the
equal-weight arithmetic means of every stored score, including zeros, with
no filtering or special weights. Rounding to four decimal places occurs only
after averaging, preserving the original summary and plot precision. These
are aggregates of recorded scores, not a new ROUGE implementation or a repeat
of model inference. Different task metrics must not be averaged together.

`SeedBench-for_plot-provenance.json` records source-file and output hashes,
row counts, source-column mappings, aggregation rules, and unrounded QA-3/4
means and zero counts. It contains no raw prompts, responses, question IDs,
private source paths, or credentials. The private reviewed Data 21 workbook
and author-only correction audit remain outside Git.

## Author-only SeedBench source refresh (panel a)

This command updates only SeedBench. It does not read or write the
AA-Omniscience inputs for panel b. Only after an explicitly approved data
revision, run:

```bash
python -m scripts.freeze_seedbench_metrics \
  --mode legacy \
  --source /path/to/reviewed-source.xlsx \
  --output-dir "Supplementary Fig. 20"
```

The freezer validates the current source schema, task counts, identifiers,
scores, and QA-3/4 agreement between per-item means and the reviewed summary.
It does not repair the workbook. Missing or inconsistent inputs fail rather
than silently changing cohorts or falling back to historical inline values.
Future source changes require both the workbook summary and frozen publication
inputs to be reconciled before figure regeneration.

## Pre-freeze answer audit and recompute gate (panel a)

Before freezing any newly recomputed SeedBench summary, run the pre-freeze
answer audit gate or invoke the freezer in `--mode recompute`. Both entrypoints
align raw full answers, final answer texts, tool/retrieval logs, display
previews, and SHA-256 digests by `(task, question_id, model, run_id)` and write
only to a fresh isolated output directory (outside the repository or under
`local_exports/seedbench-audit/<run-id>`), never overwriting frozen figure
inputs:

```bash
python -m scripts.seedbench_answer_audit \
  --records /path/to/aligned-answer-records.jsonl \
  --output-dir local_exports/seedbench-audit/run-01

python -m scripts.freeze_seedbench_metrics \
  --mode recompute \
  --source /path/to/reviewed-source.xlsx \
  --audit-records /path/to/aligned-answer-records.jsonl \
  --output-dir local_exports/seedbench-audit/run-02
```

The audit gate enforces the shared status contract in `scripts/audit_common.py`:

- Scorable statuses (`measured`, `measured_zero`): verified clean full answers
  matching their SHA-256 digest and display preview, including explicit empty
  answers (`measured_zero`, recorded as empty string with a matching digest).
- Blocked statuses (`NON_SCORABLE_STATUSES`: `truncated`, `log_contaminated`,
  `unverified`, `not_measured`, `invalid_format`, `unadjudicated`, `unmatched`):
  truncated previews (ellipsis, truncation marker, or length mismatch against
  the raw full answer), tool/search/retrieval log blocks mixed into answer text,
  digest or content mismatches, and missing full answers.
- Summary recomputation scores only verified scorable items, preserves the
  retained QA-2 definition (harmonic mean of sample-averaged precision and
  sample-averaged recall, never the mean of per-item F1), never back-fills or
  recovers truncated tails from aggregate numbers, and emits
  `answer_audit.tsv`, `excluded_items.tsv`, and a sanitized provenance sidecar.

## AA-Omniscience frozen data dictionary

The historical provenance refers to Supplementary Fig. 19b. The same
frozen data now appear in Supplementary Fig. 20b in revision 31329C.

`AA-Omniscience-for_plot.tsv` contains one row per evaluated model and the
aggregate counts used to derive panel b. The hallucination rate is
`Incorrect / (Incorrect + Partial + Not_attempted)`, matching the manuscript
definition. Both bar lengths and labels use `Hallucination_rate_percent`,
rounded to the nearest whole percent. The table retains the unrounded
`Hallucination_rate`, `Total`, `Attempted` and all three outcome counts
so the denominator is auditable.

`AA-Omniscience-for_plot-provenance.json` records the author-supplied source
workbook name, SHA-256, source sheet, derivation formula, and frozen-table
hash. The source workbook (Supplementary Data 24) is outside Git; no prompts,
responses or credentials are copied into this repository. The repository has
no panel b import command. Any change requires separate review of the source
counts, derived percentages, frozen table and provenance before rendering.
