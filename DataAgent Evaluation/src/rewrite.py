"""Format trusted local prompts and retain the original 50-row checkpoints."""

from pathlib import Path

import pandas as pd
import yaml
from langchain_core.prompts import PromptTemplate
from tqdm import tqdm

from model.config import fetch_content
from rag.rag_run import get_rag
from utils import EvaluationError


def load_templates(mode):
    required = {"question", "rag_info"} if mode == "with-rag" else {"question"}
    try:
        source = yaml.safe_load(Path("prompt_template.yaml").read_text(encoding="utf-8"))
        templates = {}
        for version in ("Optimized", "Raw"):
            template = PromptTemplate.from_template(source[version][mode], template_format="jinja2")
            if set(template.input_variables) != required:
                raise ValueError
            templates[version] = template
        return templates
    except Exception:
        raise EvaluationError(f"Check prompt_template.yaml: Optimized and Raw require valid {mode} templates.") from None


def rewrite(data, template, client, config, folder, mode):
    temp = folder / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, len(data), 50):
        chunk = data.iloc[start:start + 50].copy()
        if mode == "with-rag":
            chunk["Response"] = get_rag(chunk["Question"], folder.parent / "search_result", config)
            chunk["prompt"] = [template.format(question=q, rag_info=r)
                               for q, r in zip(chunk["Question"], chunk["Response"], strict=True)]
        else:
            chunk["prompt"] = [template.format(question=q) for q in chunk["Question"]]
        chunk.to_excel(folder / f"prompt-{mode}.xlsx", index=False)
        chunk["Rewrite_Result"] = [
            fetch_content(client, config["LLM_MODEL"], prompt) for prompt in tqdm(chunk["prompt"], desc="Rewrite")
        ]
        chunk.to_excel(temp / f"MODEL-rewrite-{mode}-{start}~{start + 50}.xlsx", index=False)
        chunks.append(chunk)
    return pd.concat(chunks)
