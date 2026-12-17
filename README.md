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
