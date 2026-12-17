# DataAgent Evaluation

This private evaluation is separate from [public figure reproduction](../README.md).
No credentials, prompt templates or network services are needed to render figures.

## Offline tests

From the repository root, use the [reference Python environment](../README.md#reference-environment)
with a separate optional installation. These tests use synthetic workbooks and
replace network transports; they do not measure model quality or service availability.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/phytomni-dataagent-eval"
uv sync --frozen --python 3.12.13 --extra dataagent-eval
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest "DataAgent Evaluation/tests" -q
```

Use a separate shell for public reproduction.

### Directory isolation and retrieval cache policy

- **Operational isolation (still recommended):** Use a fresh private copy of this
  directory for each experiment because legacy summary checkpoints
  (`temp/MODEL-rewrite-<mode>-*.xlsx`, `MODEL-rewrite-<mode>.xlsx`, and
  `MODEL-<mode>-eval.xlsx`) are written to fixed per-version filenames on rerun.
- **Content-addressed retrieval cache (schema v2):** Retrieval responses under
  `../output/Sheet1/search_result/` are stored as `<sha256>.json` keyed by exact
  question text, `RAG_REPO_ID`, optional `RAG_INDEX_SNAPSHOT` (or `RUN_ID` when
  no snapshot is provided), service alias (`RAG_SERVICE_ALIAS` or a non-secret
  hash of `RAG_URL`), and pagination (`RAG_PAGE_NUM`, `RAG_PAGE_SIZE`). Only
  valid responses that format cleanly are cached; corrupted or metadata-mismatched
  entries are treated as misses. Historical row-indexed `{i}.txt` cache files are
  preserved untouched, treated as misses, and never auto-migrated.
- **Per-batch prompt retention:** Formatted prompt batches and an ordered
  `manifest.tsv` are written under `../output/Sheet1/{Optimized,Raw}/prompts/<run_id>/<mode>/`
  without overwriting earlier batches or legacy `prompt-<mode>.xlsx` files.

## Private configuration

Use a fresh private copy of this directory for each run. Supply secrets through
the process environment, never through tracked files. All settings below use
the `DATAAGENT_` prefix (for example, `DATAAGENT_LLM_BASE_URL`). Endpoints
must use HTTPS, without embedded credentials, URL queries or fragments.
Certificate verification is required. Optionally set `DATAAGENT_CA_BUNDLE` to a
trusted PEM file for private certificate authorities.
Use a clean shell: unset `OPENAI_CUSTOM_HEADERS`, `OPENAI_LOG`, `OPENAI_ORG_ID`,
`OPENAI_PROJECT_ID` and `OPENAI_ADMIN_KEY` before rewrite. The clients do not
use environment proxy settings or credentials from a local netrc file.

| Stage | Required settings after the prefix |
|---|---|
| Rewrite | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| Rewrite with retrieval only | also `RAG_URL`, `RAG_REPO_ID` (English corpus) |
| NL2SQL | `IAM_URL`, `IAM_USERNAME`, `IAM_PASSWORD`, `IAM_DOMAIN`, `IAM_PROJECT`, `NL2SQL_URL`, `WORKSPACE_ID`, `SUBJECT_ID` |

Optional rewrite settings (validated offline during `--check-config` when set):
`DATAAGENT_RUN_ID` (safe run identifier shared across `Optimized` and `Raw`),
and for `--with-rag` runs `DATAAGENT_RAG_INDEX_SNAPSHOT`,
`DATAAGENT_RAG_SERVICE_ALIAS`, `DATAAGENT_RAG_PAGE_NUM` (default `1`), and
`DATAAGENT_RAG_PAGE_SIZE` (default `30`).

Rewrite requires the original, trusted private `src/prompt_template.yaml` file.
For both `Optimized` and `Raw`, supply a `no-rag` Jinja2 template accepting
`question` or, for retrieval, a `with-rag` template accepting `question` and
`rag_info`. Only the selected mode is validated. NL2SQL consumes existing
rewrites and needs neither a prompt template nor LLM credentials.

From the private copy's **`src/` directory**, with the environment above:

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" exp_rewrite.py --check-config
"$UV_PROJECT_ENVIRONMENT/bin/python" exp_nl2sql.py --check-config
```

Exit 0 means the selected stage's local configuration passed, not that data or
services are available. Missing or invalid settings return 1. Neither check
issues service requests or writes evaluation outputs. The public `eval-data`
probe always returns 1 because private prerequisites require manual verification.

## Authorized service calls only

Removing `--check-config` sends private inputs to services and may incur costs.
Run rewrite before NL2SQL. Retrieval is off by default; for a retrieval run,
append `--with-rag` to both checks and both execution commands. On NL2SQL the
flag selects retrieval-enabled rewrite files; it does not call retrieval again.

1. Rewrite reads `Sheet1` in `../data/PhytoBench-Data.xlsx`, including the
   `Question` column, and writes 50-row checkpoints and complete rewrites to
   `../output/Sheet1/{Optimized,Raw}/`.
2. NL2SQL reads the corresponding `MODEL-rewrite-<mode>.xlsx` files and writes
   `../result/Sheet1/{Optimized,Raw}/MODEL-<mode>-eval.xlsx`. Successful SQL
   responses do not establish answer correctness: `ans_in_query_data` remains
   unset on success. A failed query retains the missing-answer marker and false
   flag, without a raw error payload.

Authentication or certificate failures stop the run. Keep templates, retrieved
documents, intermediate files and results private, including after a failed run.
