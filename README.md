# Phytomni Manuscript Code

Figure-reproduction, scoring, and evaluation materials for "An agentic AI for scientific discovery and design in plant research".

The application and agent runtime live in the separate [Phytomni-Bot repository](https://github.com/Phytomni/Phytomni-Bot). This repository is not an application or a deployable package. Figure directories are self-contained; [reproduce.manifest.yaml](reproduce.manifest.yaml) is the authoritative target, input, and artifact registry.

## Choose your workflow

### 1. Reproduce figures from public frozen inputs

No private workbook, model download, API key, or live model call is needed.
Prepare and activate the [reference environment](#reference-environment).
From the repository root, inspect the available targets and check the inputs:

```bash
./reproduce.sh list
./reproduce.sh validate
```

`list` reports declarations and input availability. `validate` checks registered
sources, notebook schemas and kernels, required input paths and the generated
README matrix. Neither checks the runtime, verifies scientific results or
executes notebooks.

Choose **one** of the following runs. The first renders the complete Fig. 2
panel set using Python. The second renders all available figures. Run it in
the same shell as the [R library setup](#locked-r-library) and
[R runtime checks](#r-runtime-checks).

```bash
./reproduce.sh run --target fig-2 --target fig-2def --timeout 600
```

```bash
./reproduce.sh run --timeout 600
```

`fig-2` alone covers a–c and the right halves of g–h. Add `fig-2def` for d–f
and the left halves of g–h. Repeated `--target ID` options select several
targets; shared notebooks execute once. For each source, `run` executes an
isolated copy, validates its selected PDFs and PNGs and writes only those
declared outputs to the owning figure's `output/`. A later source can fail
after earlier results have been saved.

No arguments show help. Invalid commands/targets return 2. Missing required data,
runtime failures, invalid artifacts, or zero executed sources return nonzero.
Declared pending data is reported separately; explicitly selecting an unavailable
target fails. Evaluation availability does not mask figure failures.

[Fig. 2's guide](<Fig. 2/README.md>) explains the left and right halves of panels
g-h. [The ranking-data guide](<Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md>)
covers Fig. 2d-f,g-h (left) and Supplementary Figs. 13-16.
[The Supplementary Fig. 20 guide](<Supplementary Fig. 20/README.md>) covers
SeedBench task summaries (a) and AA-Omniscience hallucination rates (b).
The [Extended Data Fig. 6c guide](<Extended Data Fig. 6 and Supplementary Fig. 8/README.md>)
documents the reconstructed task-level accuracy heatmap.

### 2. Recompute public ranking statistics independently

Use the public anonymous ranking table and gene categories to recompute
statistics without private demographics or new model evaluations. Follow the
[ranking recomputation guide](<Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md#recompute-public-ranking-statistics>)
to create a 100-replicate preview. To inspect the options without computing:

```bash
python -m scripts.recompute_deepgenome_rankings --help
```

The guide provides the complete command, fixed seed, input paths, comparison
rules, and independent `local_exports/ranking-recomputation/<run-id>/` destination.
For comparisons sensitive to rounding, use the [CI numerical settings](#python-ranking-checks):
replace the pytest line inside the parentheses with the guide's preview commands.
Preview intervals are provisional. A 10,000-replicate run is an explicit,
potentially lengthy calculation, never part of normal figure reproduction.
Even a full comparison cannot overwrite the publication automatically.

### 3. Repeat original evaluations or update a publication

These workflows require their own inputs, optional dependencies and, for live
evaluations, configured services and potentially billable calls. Follow the
[separate evaluator guides](#agent-evaluation-not-a-figure). First inspect
prerequisites without executing an evaluator:

```bash
./reproduce.sh probe --target eval-expert
```

This diagnostic **returns exit code 1 by design**. The `eval-expert`,
`eval-knowledge` and `eval-data` targets declare manual prerequisites (`note_requires`) that the
probe cannot verify, even if the files exist. Do not use these probes as a
pass/fail check for public reproduction or service health. Neither `run` nor
`validate` invokes an evaluator. A controlled ranking update requires the
[private metadata and lineage checks](<Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md#author-only-publication-refresh>).

### 4. Audit claim-evidence bundles offline (C3 v2)

Inspect the vendored `claim-evidence/v2` contract pack, reconstruct captured
JSONL or raw JSON bundles, export two-stage blind adjudication sheets, and
recompute claim-evidence metrics independently without Phytomni-Bot runtime
imports or live services. Follow the
[C3 v2 audit workflow](#claim-evidence-v2-audit-workflow) below. All bundled
verification commands operate on synthetic or virtual offline fixtures; they do
not perform real human adjudication, live API calls, or R runtime checks.

## Reference environment

The formal runner targets Linux. The reference environment uses Ubuntu 24.04,
Python 3.12.13, R 4.3.3, [uv.lock](uv.lock), and [renv.lock](renv.lock).
Package locks do not lock the operating system, fonts, or every rendered byte.
The mandatory `plotly==6.0.1` and `kaleido==0.2.1` pins preserve the static-export
API used by these notebooks; do not upgrade one independently.
The static exporters disable unused MathJax loading so asynchronous external
assets cannot add browser-status text to the PDFs. These charts use plain-text
labels, not MathJax expressions.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python
3.12.13, then explicitly prepare and activate the Python environment:

```bash
uv lock --check
uv sync --frozen --python 3.12.13
source .venv/bin/activate
```

Use a [separate environment for optional evaluation dependencies](<DeepGenomeAgent Evaluation/README.md#prepare-the-evaluation-environment>).
Syncing the base environment can remove previously installed extras. The figure
runner uses the activated interpreter and does not synchronize packages, install
R dependencies, or fall back to another Python. For Python-only reproduction,
select Python targets from `list`; all-figure execution also requires R.

### Locked R library

Install R 4.3.3 and the Linux system packages listed in the
[CI workflow](.github/workflows/reproduce.yml). From the repository root, run
this block in Bash. Activating `renv` changes the library inside R, not in the
calling shell. Capture the actual project library, keeping restore messages
separate from the path, and export it only if the restore succeeds.

```bash
export R_PROFILE_USER=/dev/null
unset R_LIBS_USER
r_library=$(RENV_PROJECT="$PWD" Rscript --vanilla - <<'RS'
sink(stderr())
source("renv/activate.R")
library_path <- normalizePath(renv::paths$library(), mustWork=TRUE)
stopifnot(normalizePath(.libPaths()[1], mustWork=TRUE) == library_path)
renv::restore(library=library_path, lockfile="renv.lock", strict=TRUE, prompt=FALSE)
sink()
cat(library_path)
RS
) && test -d "$r_library" && export R_LIBS_USER="$r_library"
```

If setup fails, stop rather than switching libraries. Run the
[R runtime checks](#r-runtime-checks) before rendering. Repeat setup in a new shell.
The runner creates run-local Python/R kernels, binds the explicit R library,
disables user/site configuration, and does not require global kernel registration.

### Other ways to inspect figures

`conda env create -f environment.yml` is a convenience installation, not a
replacement for the locked setup. It does not specify all test and R packages
(for example, `pytest` and `ggradar`).

For interactive inspection, open a **figure** notebook with the appropriate
Python or `ir` kernel and run it from its figure directory. Interactive plots
can display inline; standalone scripts use the active graphics backend.
Standalone sources save declared figure files only with `PHYTOMNI_SAVE=1`.
The manifest runner sets this automatically for figure execution and retains
executed copies without modifying source notebooks. Quote paths containing
spaces or shell metacharacters such as `&`.

## Reproduction matrix

This table is generated from the manifest; do not edit it by hand.
Update it with `python -m scripts.render_reproduce_matrix --write-readme README.md`.
Read-only `validate` and CI reject drift.

<!-- BEGIN:REPRODUCE_MATRIX -->
Legend: ✓ = input present · ⚠ = input missing · *inline* = data in the source. `./reproduce.sh run` sets `PHYTOMNI_SAVE=1` automatically. For standalone execution, set it explicitly to save the declared figures.

| Figure | File | Kernel | Input data | Status | Emits (into output/ when PHYTOMNI_SAVE=1) |
|---|---|---|---|---|---|
| Fig. 2a-c,g-h (right) | `Fig. 2/fig. 2.ipynb` | `python3` | `PhytoBench-Knowledge-for_plot.tsv` ✓, … (6 files) | `run` | `fig.2a.phytobench-knowledge.bar.pdf` / `fig.2a.phytobench-knowledge.bar.png` / `fig.2b.phytobench-data.bar.pdf` / … (10 files) |
| Fig. 2d-f,g-h (left) | `Supplementary Fig. 13-16/supplementary_fig. 13-16.ipynb` | `python3` | `rank_distribution.tsv` ✓, … (13 files) | `run` | `fig.2d.phytobench-gene.percent.bar.pdf` / `fig.2d.phytobench-gene.percent.bar.png` / `fig.2e.phytobench-gene.prob.heatmap.pdf` / … (10 files) |
| Fig. 3 | `Fig. 3/fig. 3.ipynb` | `python3` | `PhytoBench-Paper-for_plot.xlsx` ✓ | `run` | `fig.3d.phytobench-paper.line.pdf` / `fig.3d.phytobench-paper.line.png` / `fig.3e.phytobench-paper.heatmap.pdf` / `fig.3e.phytobench-paper.heatmap.png` |
| Ext. Data 5a | `Extended Data Fig. 5/extended_data_fig. 5ab.ipynb` | `ir` (R) | `Phytomni-PaperYear-for_plot.csv` ✓ | `run` | `extended_data_fig.5a.pdf` |
| Ext. Data 5b | `Extended Data Fig. 5/extended_data_fig. 5ab.ipynb` | `ir` (R) | `Phytomni-PaperYear-for_plot.csv` ✓ | `run` | `extended_data_fig.5b.pdf` |
| Ext. Data 5c | `Extended Data Fig. 5/extended_data_fig. 5c.R` | Rscript | `Phytomni-Multiomics-for_plot.txt` ✓ | `run` | `extended_data_fig.5c.png` |
| Ext. Data 5d | `Extended Data Fig. 5/extended_data_fig. 5d.ipynb` | `python3` | *inline* | `run` | `extended_data_fig.5d.pdf` |
| Ext. Data 6a | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6ab-s8ab.ipynb` | `ir` (R) | *inline* | `run` | `extended_data_fig.6a.pdf` |
| Ext. Data 6b | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6ab-s8ab.ipynb` | `ir` (R) | *inline* | `run` | `extended_data_fig.6b.pdf` |
| Ext. Data 6c | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6c.py` | `python3` (script) | `PhytoBench-Data-tasks-for_plot.tsv` ✓, `PhytoBench-Data-tasks-for_plot-provenance.json` ✓ | `run` | `extended_data_fig.6c.pdf` |
| Ext. Data 6d,e | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6de-s8de.ipynb` | `python3` | *inline* | `run` | `extended_data_fig.6d.pdf` / `extended_data_fig.6e.pdf` |
| Supp. 8a | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6ab-s8ab.ipynb` | `ir` (R) | *inline* | `run` | `supplementary_fig.8a.pdf` |
| Supp. 8b | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6ab-s8ab.ipynb` | `ir` (R) | *inline* | `run` | `supplementary_fig.8b.pdf` |
| Supp. 8d,e | `Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6de-s8de.ipynb` | `python3` | *inline* | `run` | `supplementary_fig.8d.pdf` / `supplementary_fig.8e.pdf` |
| Supp. 8c | `Extended Data Fig. 6 and Supplementary Fig. 8/supplementary_fig. 8c.ipynb` | `python3` | *inline* | `run` | `supplementary_fig.8c.pdf` |
| Supp. 1 | `Supplementary Fig. 1/supplementary_fig. 1.ipynb` | `python3` | `Phyto-Chatbot-Pretrain.loss.json` ✓, … (4 files) | `run` | `supplementary_fig.1a.chatbot_pretrain_loss.line.pdf` / `supplementary_fig.1a.chatbot_pretrain_loss.line.png` / `supplementary_fig.1b.reasoner_pretrain_loss.line.pdf` / … (8 files) |
| Supp. 6 | `Supplementary Fig. 6/supplementary_fig. 6.ipynb` | `ir` (R) | *inline* | `run` | `supplementary_fig.6a.pdf` / `supplementary_fig.6b.pdf` |
| Supp. 7 | `Supplementary Fig. 7/supplementary_fig. 7.py` | `python3` (script) | `PhytoBench-Data-for_plot.xlsx` ✓ | `run` | `model_accuracy_by_species.pdf` |
| Supp. 13-16 | `Supplementary Fig. 13-16/supplementary_fig. 13-16.ipynb` | `python3` | `rank_distribution.tsv` ✓, … (13 files) | `run` | `supplementary_fig.13.phytobench-gene.well_studied.percent.bar.pdf` / `supplementary_fig.13.phytobench-gene.well_studied.percent.bar.png` / `supplementary_fig.13.phytobench-gene.well_studied.rice.percent.bar.pdf` / … (104 files) |
| Supp. 17 | `Supplementary Fig. 17/supplementary_fig. 17.ipynb` | `python3` | *inline* | `run` | `supplementary_fig.17a.model.paperbench-mp.line.pdf` / `supplementary_fig.17a.model.paperbench-mp.line.png` / `supplementary_fig.17b.model.paperbench-as.line.pdf` / … (10 files) |
| Supp. 20 | `Supplementary Fig. 20/supplementary_fig. 20.ipynb` | `ir` (R) | `SeedBench-for_plot.tsv` ✓, … (4 files) | `run` | `supplementary_fig.20.pdf` / `supplementary_fig.20b.pdf` |
| Supp. 21 | `Supplementary Fig. 21/supplementary_fig. 21.ipynb` | `python3` | `geneturing_scores.tsv` ✓ | `run` | `supplementary_fig.21.pdf` |
| Supp. 22 | `Supplementary Fig. 22/supplementary_fig. 22.ipynb` | `python3` | `bixbench_scores.tsv` ✓ | `run` | `supplementary_fig.22.pdf` |
| Supp. 27 | `Supplementary Fig. 27/supplementary_fig. 27.ipynb` | `python3` | *inline* | `run` | `supplementary_fig.27.phytobench-review.polar.pdf` / `supplementary_fig.27.phytobench-review.polar.png` |
<!-- END:REPRODUCE_MATRIX -->

## Run evidence and verification

Each figure run creates a unique `logs/reproduce/<run-id>/` directory.
The read-only commands `list`, `validate` and `probe` do not create one.

- `shareable/summary.json`: target and execution-unit coverage, timestamps,
  status/reason codes, source/input/artifact hashes, environment and publication state.
- `shareable/targets/<target-id>.log`: allowlisted status summaries.
- `shareable/artifacts/`: only this run's validated, selected, published figures.
- `work/`, `inputs/`, `raw/`, and `backups/`: local executed copies,
  diagnostic output and overwritten-file recovery evidence. Do not publish these
  directories wholesale; raw output may contain local paths or sensitive diagnostics.

Existing output files are not proof of a successful run. Validation decodes fresh
images/PDFs; visual inspection and scientific comparisons remain separate checks.
Each declared PDF represents one page. Before hashing and publishing, the
runner removes a known white Chromium overflow page from Fig. 2b and
Supplementary Fig. 17a–e only. Unexpected extra pages fail validation.
Standalone exports do not include this runner check.
If publication encounters a user edit, it reports a conflict and retains evidence
instead of overwriting the edit during rollback. Publication is not a global
multi-file crash-atomic transaction. Clean up only completed run directories after
checking their reports and backups; never delete another active run's work.

### Python ranking checks

The public Python tests include precise ranking comparisons. Even with locked
packages, different CPU kernels and thread counts can change floating-point
rounding. To match CI, run the following in Bash with the Python environment
active. The settings apply only inside the parentheses; rendering frozen figures
does not require them.

```bash
(
  if [[ $(uname -m) != x86_64 ]] || ! grep -qw avx2 /proc/cpuinfo || ! grep -qw fma /proc/cpuinfo; then
    echo "The CI numerical settings require Linux x86-64 with AVX2 and FMA." >&2
    exit 1
  fi
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export OPENBLAS_CORETYPE=Haswell
  export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR
  python -m pytest tests/ -m 'not r_runtime' -q
)
```

### R runtime checks

In the shell with the [locked R library](#locked-r-library), verify the R
version, every locked package version, the `ggradar` Git commit and the library
used by both notebooks and standalone R scripts:

```bash
python -m pytest tests/ -m r_runtime -q
```

The private-lineage test is explicitly opt-in and is not required to render public
figures. Local checks do not establish hosted CI, external service availability,
full bootstrap convergence, or an externally published release.

## Scope and author-owned reconciliation

The matrix uses the 31329C article and supplementary figure numbers. It covers
currently supplied plotting sources, not every manuscript panel.
Ext. Data 5a/b share the year CSV and inline disciplinary counts; either selection
requires the CSV because the source executes as a whole. Ext. Data 6a/b and
Supp. 8a/b share the benchmark/radar source; Ext. Data 6d/e and Supp. 8d/e
share the AnalystAgent source. Ext. Data 6c uses aggregate counts from
Supplementary Data 6; Supp. 8c is a separate ablation.

Some supplied AnalystAgent inline
totals differ from the manuscript's rounded overview. Ext. Data 5d category counts
sum to 160 while its existing count-label formula scales by 167. These scientific
discrepancies need author reconciliation; structural cleanup does not replace data
or recover a retired source to fill a gap.

For Fig. 2a, reviewed Supplementary Data 4 now matches the manuscript's
Phyto-Chatbot identification accuracy (0.720). Only the Supplementary Data 5
Trace BLEU-4 discrepancy remains unresolved. The [Fig. 2 guide](<Fig. 2/README.md#core-benchmark-inputs-and-author-only-refresh>)
records both the source value and the retained manuscript value (0.084). See the
[Fig. 2 data dictionary](<Fig. 2/DATA_DICTIONARY.md>) and
[ranking data dictionary](<Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/DATA_DICTIONARY.md>)
for units, denominators, scope, missingness and intervals.

Legacy four-model ranking tables remain historical evidence, not active plotting
inputs. Their removal and publication/archive obligations require an explicit
provenance decision. Software citation authors, preferred version and citation
metadata likewise require confirmation; no DOI or data relicensing is inferred.

For routine sharing, inspect `shareable/` and select only the intended files.
CI uploads figures and status evidence; it does not publish a release.
A separately authorized local release candidate may include verified current-run figures,
shareable status evidence, individually audited executed sources, and their public
input/manifest/lock provenance. Audit executed notebook outputs before sharing.
Do not include private inputs, raw logs, backups, local plans or credentials.
Local candidate preparation is not publication.

## Claim-evidence v2 audit workflow

The `claim-evidence/v2` audit scripts independently validate, reconstruct,
blind, and recompute metrics from authorized exports against the read-only
[vendored contract pack](tests/fixtures/contracts/bot/claim-evidence/v2/README.md)
and its [semantics](tests/fixtures/contracts/bot/claim-evidence/v2/semantics.md)
(`schema_version = 2`, status **Draft**, distinct from frozen `v1`).
Implementations in [scripts/c3_contract.py](scripts/c3_contract.py),
[scripts/c3_capture.py](scripts/c3_capture.py),
[scripts/c3_blind.py](scripts/c3_blind.py), and
[scripts/c3_metrics.py](scripts/c3_metrics.py) use only the Python standard
library and local `scripts/` modules with zero Phytomni-Bot runtime imports.

Commands below use `python` from the activated [reference environment](#reference-environment)
(or substitute `.venv/bin/python`), with synthetic placeholder paths under
`/tmp/c3-in`, `/tmp/c3-secrets`, and `/tmp/c3-out`. Output directories must be
isolated outside the repository or under `local_exports/claim-verification/`
(for `claim_verification.py`) or `local_exports/claim-metrics/` (for
`report_claim_metrics.py`). Legacy v1 batch mode remains the default
(`--mode legacy_v1`) in both entry points and rejects mixing legacy v1 flags
with C3 v2 flags.

### Verify the vendored contract pack

Verify local pack file digests and `SOURCE.json` metadata with
[scripts/vendor_contract.py](scripts/vendor_contract.py), then cross-check
against the out-of-pack lock file `v2.lock.json`:

```bash
python scripts/vendor_contract.py check tests/fixtures/contracts/bot/claim-evidence/v2
python -c "from pathlib import Path; from scripts.c3_contract import verify_vendored_pack; verify_vendored_pack(Path('tests/fixtures/contracts/bot/claim-evidence/v2'), Path('tests/fixtures/contracts/bot/claim-evidence/v2.lock.json'))"
```

The external lock check rejects symlink components, mismatched `SOURCE.json`
or `MANIFEST.sha256` digests, and lock files placed inside the pack directory.

### Reconstruct and pair captured records

Run [scripts/claim_verification.py](scripts/claim_verification.py) in `c3_v2`
mode (`--c3-action capture` is the default action when omitted) against a
JSONL export or raw authorized JSON bundle and its locked capture registry:

```bash
python scripts/claim_verification.py --help
python scripts/claim_verification.py \
  --mode c3_v2 \
  --c3-action capture \
  --capture-input /tmp/c3-in/capture.jsonl \
  --registry-json /tmp/c3-in/registry.json \
  --output-dir /tmp/c3-out/capture
```

Capture reconstruction enforces:

- **Strict v2 schema:** rejects legacy aliases (`claim_text`, `doc_version`,
  `claims`, `evidence_excerpt`) and legacy v1 flags (`--claims-json`,
  `--gene-categories`, `--crosswalk-path`).
- **Multi-source provenance deduplication:** reconciles records arriving across
  `stream`, `history`, and `raw_bundle` provenance scopes and preserves the
  observed provenance list on each reconstructed record.
- **Quarantine and unmatched reporting:** separates `unknown` records (such as
  `unknown_question` or format errors), `conflicts` (such as
  `identity_conflict`, `digest_mismatch`, `truncated_group`, or
  `cross_scope_splice`), `rejected_supplements` (`supplement_mismatch`), and
  `unmatched` registry slots (`missing_group` or `legacy_uncollected`) instead
  of silently dropping or coercing them.
- **Empty collected vs legacy uncollected states:** keeps empty collected
  bundles (`bundle_state = "empty"`) distinct from legacy uncollected
  envelopes (`bundle_state = "unverified"`, `status = "unverified"`,
  `reason = "legacy_not_collected"`), which never imply `unsupported`.
- **Primary-revision selection (S20):** selects the registered primary
  `output_revision` while placing superseded revisions and draft-rebound
  records in `archived` without overwriting the active primary record.
- **Independent 1-to-1 supplement checks:** verifies each `supplement` record
  against an intact initial parent on `parent_verification_id`,
  `answer_identity`, `answer_sha256`, `parent_binding`, claim text and
  qualifiers, unique `parent_claim_id` and `selected_occurrence_ids`, and
  matching occurrence signatures.

Outputs written to `--output-dir` are `c3_capture_result.json` and
`c3_capture_provenance.json`.

### Run two-stage blind adjudication and anti-leakage checks

Blind adjudication separates occurrence-level original-citation review
(Round 1, `round1_original/`) from claim-level factual correctness and
interpretation validity review (Round 2, `round2_fact/`). Reviewer seats and
exposure profiles are supplied via `--reviewer-config-json` (closed schema with
`assignments`, `default_seats`, `reviewer_pool`, `reviewer_profiles`, and
`disallowed_versions`), and optional untruncated authorized document texts are
supplied via `--context-store-json`.

Export Round 1 blind sheets (`sheet.json`, `sheet.tsv`) and an exclusive
`0600` secret mapping outside the repository and disjoint from `--output-dir`:

```bash
python scripts/claim_verification.py \
  --mode c3_v2 \
  --c3-action blind_round1 \
  --capture-input /tmp/c3-in/capture.jsonl \
  --registry-json /tmp/c3-in/registry.json \
  --reviewer-config-json /tmp/c3-in/reviewers.json \
  --context-store-json /tmp/c3-in/context_store.json \
  --secret-mapping-path /tmp/c3-secrets/round1_mapping.json \
  --output-dir /tmp/c3-out/round1
```

After both independent reviewers and any required tie-breaker seal Round 1 into
an external private lock file (created via `scripts.c3_blind.lock_round`),
verify that lock and export Round 2 into a non-overlapping output directory
with a distinct `0600` secret mapping:

```bash
python scripts/claim_verification.py \
  --mode c3_v2 \
  --c3-action open_round2 \
  --capture-input /tmp/c3-in/capture.jsonl \
  --registry-json /tmp/c3-in/registry.json \
  --round1-lock-path /tmp/c3-secrets/round1_lock.json \
  --round1-mapping-path /tmp/c3-secrets/round1_mapping.json \
  --round1-sheet-path /tmp/c3-out/round1/round1_original/sheet.json \
  --reviewer-config-json /tmp/c3-in/reviewers.json \
  --context-store-json /tmp/c3-in/context_store.json \
  --secret-mapping-path /tmp/c3-secrets/round2_mapping.json \
  --output-dir /tmp/c3-out/round2
```

Once Round 2 is also sealed into its external lock file, unblind both rounds
together (`--round1-sheet-path` and `--round2-sheet-path` are both required by
the CLI so lock sheet digests are verified):

```bash
python scripts/claim_verification.py \
  --mode c3_v2 \
  --c3-action unblind \
  --round1-lock-path /tmp/c3-secrets/round1_lock.json \
  --round1-mapping-path /tmp/c3-secrets/round1_mapping.json \
  --round1-sheet-path /tmp/c3-out/round1/round1_original/sheet.json \
  --round2-lock-path /tmp/c3-secrets/round2_lock.json \
  --round2-mapping-path /tmp/c3-secrets/round2_mapping.json \
  --round2-sheet-path /tmp/c3-out/round2/round2_fact/sheet.json \
  --output-dir /tmp/c3-out/unblind
```

Key anti-leakage safeguards:

- **External secret mappings and allowlisted sheets:** each round generates
  independent CSPRNG blind IDs, randomizes row and material ordering, uses
  neutral placeholders for zero-citation items, writes the `0600` mapping
  before sheets (cleaning up on failure), and omits model/run/evidence-status
  identifiers from exported sheets.
- **Symmetric 3-seat exposure checks:** validates three distinct reviewer seats
  (`seat_a`, `seat_b`, `seat_tie`) against `seen_doc_versions`,
  `visible_doc_versions`, cross-occurrence exposure, supplement versions, and
  Round 2 `disallowed_versions`, failing closed if fewer than three
  conflict-free reviewers remain.
- **Full context beyond 280 Unicode code points:** delivers untruncated
  authorized `full_text` content via `--context-store-json` with no snippet
  fallback; items lacking sufficient authorized full context (or neutral
  placeholders) must record `unjudgeable`.
- **Cryptographically bound round locks:** binds each lock to the capture
  batch digest, sheet digest, external mapping digest, dual submissions,
  tie-breaker resolutions, and approval metadata, rejecting tampered locks,
  swapped captures, reused reviewer identities, unresolved disagreements,
  premature Round 2 openings, or premature unblinding.
- **Virtual-only offline record:** `unblind` emits `adjudications.json` with
  `is_virtual_record = true` and `c3_unblind_provenance.json`. Offline runs
  exercise virtual/synthetic adjudication flows only and do not represent
  completed real human adjudication.

Legacy v1 claim verification remains available in default `--mode legacy_v1`
with `--claims-json`, `--output-dir`, and optional `--gene-categories`,
`--crosswalk-path`, and `--seed`.

### Recompute claim-evidence metrics independently

Use [scripts/report_claim_metrics.py](scripts/report_claim_metrics.py) with
`--mode c3_v2` to recompute numerators, denominators, coverage scope, gap
disclosures, paired supplement deltas, and (when supplied) verified virtual
adjudication summaries directly from validated capture records:

```bash
python scripts/report_claim_metrics.py --help
python scripts/report_claim_metrics.py \
  --mode c3_v2 \
  --capture-input /tmp/c3-in/capture.jsonl \
  --registry-json /tmp/c3-in/registry.json \
  --output-dir /tmp/c3-out/metrics
```

To include locked, unblinded adjudication outputs, pass the optional
`--adjudications-json` flag:

```bash
python scripts/report_claim_metrics.py \
  --mode c3_v2 \
  --capture-input /tmp/c3-in/capture.jsonl \
  --registry-json /tmp/c3-in/registry.json \
  --adjudications-json /tmp/c3-out/unblind/adjudications.json \
  --output-dir /tmp/c3-out/metrics-with-adjudications
```

Outputs written atomically via symlink-free reads are
`c3_metrics_summary.json`, `c3_metrics_records.tsv`, and
`c3_metrics_provenance.json`. Legacy v1 tabular reporting remains available in
default `--mode legacy_v1` (`--claims`, `--preference`, `--similarity`,
`--output-dir`, optional `--focal-model`, `--fdr-alpha`) and rejects mixing
with C3 v2 flags.

Reported metric semantics:

- **Workflow completion (E1 and D32):** E1 (`no_checkable_material`) claims
  stay in the in-scope target-claim denominator and are excluded from the
  completion numerator (never emitted as `unsupported`). D32 claims (every
  original citation confirmed inaccessible with non-blank
  `inaccessible_reason`, `relation = null`) count in the completion numerator
  when `check_status = "complete"` with no `incomplete_reason`, `unattempted`,
  or `transient_failure` units; inconsistent `complete` claims fail closed.
- **Original-citation support:** computed over the `occurrence_original_citation`
  denominator (occurrence x citation). Disagreeing duplicate resolutions are
  tracked as conflicted rather than awarding support, contradiction, or D32
  completion. D32 citations stay in the original-citation denominator and
  outside the support numerator. Traceable support (`doc_id`, paired
  `version`/`version_source`, positive `version_byte_length` for
  `content_hash`, and non-`unlocated` `locator`) is reported separately from
  content support.
- **Paired supplement isolation:** initial machine metrics exclude
  `source_scope = "supplement"` rows. Paired supplement deltas require intact
  initial parents and exclude inaccessible D32 baselines, undetermined items,
  duplicate parent evidence rows, and occurrence scope drift.
- **Extraction completeness vs human annotation recall:**
  `extraction_processing_completeness` reports inventory traversal and primary
  capture coverage with `semantic_recall_claimed: false`. Independent
  `human_annotation_recall` requires a missed-claim inventory supplied via the
  Python API `scripts.c3_metrics.summarize_capture(..., human_missed_claims=...)`;
  otherwise it is withheld (`withheld_no_human_inventory`), and it is gated to
  `NA` on incomplete capture inputs.
- **Withholding factual accuracy without adjudications:** when
  `--adjudications-json` is omitted, `human_adjudication` reports
  `status: "withheld_no_human_adjudication"` with `NA` ratios and `null`
  counts. When supplied, the file must pass strict closed-schema loading,
  `is_virtual_record = true`, matching `batch_digest`, three distinct reviewer
  seats, and `resolved_by` equal to `seat_tie` (on disagreement) or
  `dual_agreement` (on agreement).
- **`NA` on zero denominators and incomplete inputs:** zero denominators emit
  `rate: null` and `display: "NA"` (`not_applicable_zero_denominator`).
  Incomplete capture inputs switch `reporting_mode` to `"known_scope_only"`
  and gate overall rates to `NA` while disclosing known counts and gap details.

### Offline C3 verification and boundaries

Run the targeted C3 suites and full non-R offline test suite from the
repository root:

```bash
.venv/bin/python -m pytest -q tests/test_c3_contract.py tests/test_c3_capture.py tests/test_c3_blind.py tests/test_claim_metrics.py tests/test_claim_verification.py
.venv/bin/python -m pytest tests/ -m 'not r_runtime' -q
```

These offline checks validate contract parsing, capture pairing, blind
anti-leakage controls, and independent metric recomputation on synthetic and
virtual fixtures only. They do **not** constitute completed real human
adjudication, live Bot/Web API evaluation, model evaluation, or R runtime
verification.

## Agent evaluation (not a figure)

### AnalystAgent Evaluation

[AnalystAgent Evaluation/README.md](<AnalystAgent Evaluation/README.md>):
external Phytomni-Bot runtime, downloaded benchmark data and live agent backend.

### DataAgent Evaluation

[DataAgent Evaluation/README.md](<DataAgent Evaluation/README.md>):
isolated offline tests for the rewrite/NL2SQL pipeline, local configuration
checks and separately authorized private services. The original prompt
templates and service credentials are not distributed.

### Knowledge&ReviewAgent Evaluation

[Knowledge&ReviewAgent Evaluation/README.md](<Knowledge&ReviewAgent Evaluation/README.md>):
identification, trace and review scorers; parser-only help is offline, but
model-based scoring has additional dependencies and download requirements.

### DeepGenomeAgent Evaluation

[DeepGenomeAgent Evaluation/README.md](<DeepGenomeAgent Evaluation/README.md>):
ranking/hallucination notebooks, private evaluation inputs, provider configuration,
and controlled publication updates. Public frozen rendering and independent
ranking recomputation do not require those private services.
