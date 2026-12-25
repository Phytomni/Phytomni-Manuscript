# AnalystAgent Evaluation

This is an evaluation workflow, not a public figure-rendering target. See the
[repository guide](../README.md) to reproduce figures without running the agent.

`evaluation_scripts.ipynb` submits 10 bioinformatics tasks to the Phytomni
analyst agent and writes JSON logs, not figures. Prepare a separate evaluation
environment and select its Python kernel in Jupyter. It requires:

- **`mcp_server_phytomni`** — install from the public
  [Phytomni-Bot repository](https://github.com/Phytomni/Phytomni-Bot) by
  following its Quick Start instructions. The package is separate from this
  figure repository and its manifests.
- **`huggingface_hub`** — install with `python -m pip install huggingface_hub`
  using the evaluation kernel's interpreter.
- **A configured Phytomni-Bot backend** to which the notebook submits tasks
  through `retrieve_plan_submit`.

Before running, check that the kernel's working directory is
`AnalystAgent Evaluation/`, even if Jupyter was launched from the repository
root. The notebook downloads the [benchmark](https://huggingface.co/datasets/Phytomni/PhytoBench-Analysis)
to `./PhytoBench-Analysis/` if absent and writes to `./submit_log/`.
Git ignores these paths under the evaluation directory, not at the repository root.

## Contract Boundary Note

`evaluation_scripts.ipynb` is a legacy direct-submission workflow and is **not**
authoritative for `genome-delivery` `1.0.0` `science-proof` or dual-cutoff
delivery verification. Offline contract verification lives in
`scripts/genome_delivery_contract.py` and `tests/test_genome_delivery_contract.py`
against the locked vendored pack under
`tests/fixtures/contracts/bot/genome-delivery/v1/`.
