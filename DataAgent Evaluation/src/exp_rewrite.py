"""Rewrite benchmark questions using the private prompt templates."""

from pathlib import Path

import pandas as pd

from model.config import client_for
from rewrite import load_templates, rewrite
from utils import run_stage, settings


def evaluate(args):
    keys = ("RAG_URL", "RAG_REPO_ID") if args.with_rag else ()
    config = settings("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", *keys)
    mode = "with-rag" if args.with_rag else "no-rag"
    templates = load_templates(mode)
    if args.check_config:
        return
    data = pd.read_excel("../data/PhytoBench-Data.xlsx", sheet_name="Sheet1")
    with client_for(config) as client:
        for version, template in templates.items():
            folder = Path("../output/Sheet1") / version
            result = rewrite(data, template, client, config, folder, mode)
            result.to_excel(folder / f"MODEL-rewrite-{mode}.xlsx")


def main(argv=None):
    return run_stage(argv, evaluate)


if __name__ == "__main__":
    raise SystemExit(main())
