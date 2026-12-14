# DataAgent Evaluation

This is a private service evaluation. [Figure reproduction](../README.md)
does not run it or require any credentials.

## Before using private services

Use a private copy outside version control and a separate evaluation environment.
The scripts contain placeholders in tracked source files, including
`src/model/config.py`, `src/utils.py` and `src/exp_nl2sql.py`. They do not
provide a complete environment-variable configuration. Never put real credentials
in tracked files. Some clients disable TLS certificate verification; restore
certificate verification in the private deployment before sending credentials
or data.

## Default workflow

- Prepare the workbook, `langchain`, `openai`, `httpx`, `tqdm`, `pyyaml` and
  `requests` in addition to the Python dependencies used for figures.
- Supply the missing `src/prompt_template.yaml`. Both entry points import
  `rewrite.py`, which reads the file immediately. Each of the top-level keys
  `Optimized` and `Raw` must contain a `no-rag` Jinja2 template accepting
  `question`. The original prompts are not distributed.
- Configure the LLM, IAM token service, NL2SQL service, workspace and subject
  in the private deployment. Both entry points set `with_rag = False`.
  Only a retrieval-enabled evaluation needs the knowledge-search endpoint
  and `with-rag` templates accepting `question` and `rag_info`.

Run from **`DataAgent Evaluation/src/`**. First, `exp_rewrite.py` reads
`Sheet1` of `../data/PhytoBench-Data.xlsx` and writes rewrites to `../output/`.
Then `exp_nl2sql.py` submits those rewrites and saves results to `../result/`.
Keep the prompts, outputs and service configuration private.
