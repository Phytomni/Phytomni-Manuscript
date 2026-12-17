"""Format trusted local prompts, preserve per-batch prompts, and keep 50-row checkpoints."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import uuid

import pandas as pd
import yaml
from langchain_core.prompts import PromptTemplate
from tqdm import tqdm

from model.config import fetch_content
from rag.rag_run import get_rag_with_records
from utils import EvaluationError, validate_run_id


MANIFEST_COLUMNS = (
    "row_order",
    "question_id",
    "batch_start",
    "prompt_file",
    "question_sha256",
    "rag_cache_key",
    "rag_status",
    "prompt_sha256",
    "rewrite_status",
    "rewrite_sha256",
)


def _sha256_text(text: object) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _atomic_write_tsv(frame: pd.DataFrame, path: Path) -> None:
    if path.is_symlink():
        raise ValueError("Manifest destination cannot be a symbolic link.")
    encoded = frame.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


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
    folder = Path(folder)
    temp = folder / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    raw_run_id = config.get("RUN_ID")
    run_id = validate_run_id(raw_run_id) if raw_run_id is not None else f"run-{uuid.uuid4().hex[:12]}"
    run_config = {**config, "RUN_ID": run_id}

    prompt_dir = folder / "prompts" / run_id / mode
    if prompt_dir.is_symlink() or (
        prompt_dir.exists() and (not prompt_dir.is_dir() or any(prompt_dir.iterdir()))
    ):
        raise EvaluationError(
            f"Prompt directory already exists and is non-empty for run_id={run_id}, mode={mode}."
        )
    prompt_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = prompt_dir / "manifest.tsv"

    if len(data) == 0:
        _atomic_write_tsv(pd.DataFrame(columns=list(MANIFEST_COLUMNS)), manifest_path)
        empty = data.copy()
        if mode == "with-rag":
            empty["Response"] = pd.Series(dtype="object")
        empty["prompt"] = pd.Series(dtype="object")
        empty["Rewrite_Result"] = pd.Series(dtype="object")
        return empty

    chunks = []
    manifest_rows = []
    has_number = "Number" in data.columns
    for start in range(0, len(data), 50):
        chunk = data.iloc[start:start + 50].copy()
        batch_end = start + len(chunk)
        if mode == "with-rag":
            contexts, rag_records = get_rag_with_records(
                chunk["Question"], folder.parent / "search_result", run_config
            )
            chunk["Response"] = contexts
            chunk["prompt"] = [
                template.format(question=q, rag_info=r)
                for q, r in zip(chunk["Question"], chunk["Response"], strict=True)
            ]
        else:
            rag_records = None
            chunk["prompt"] = [template.format(question=q) for q in chunk["Question"]]

        prompt_filename = f"prompt-{start}~{batch_end}.xlsx"
        chunk.to_excel(prompt_dir / prompt_filename, index=False)

        chunk["Rewrite_Result"] = [
            fetch_content(client, config["LLM_MODEL"], prompt)
            for prompt in tqdm(chunk["prompt"], desc="Rewrite")
        ]
        chunk.to_excel(temp / f"MODEL-rewrite-{mode}-{start}~{start + 50}.xlsx", index=False)

        for offset, (idx, row) in enumerate(chunk.iterrows()):
            question_id = str(row["Number"]) if has_number else str(idx)
            if rag_records is not None:
                rag_cache_key = rag_records[offset]["cache_key"]
                rag_status = rag_records[offset]["cache_status"]
                question_sha256 = rag_records[offset]["question_sha256"]
            else:
                rag_cache_key = ""
                rag_status = "disabled"
                question_sha256 = _sha256_text(row["Question"])
            rewrite_text = str(row["Rewrite_Result"])
            manifest_rows.append(
                {
                    "row_order": start + offset,
                    "question_id": question_id,
                    "batch_start": start,
                    "prompt_file": prompt_filename,
                    "question_sha256": question_sha256,
                    "rag_cache_key": rag_cache_key,
                    "rag_status": rag_status,
                    "prompt_sha256": _sha256_text(row["prompt"]),
                    "rewrite_status": "failure" if rewrite_text == "Failure" else "ok",
                    "rewrite_sha256": _sha256_text(rewrite_text),
                }
            )
        _atomic_write_tsv(pd.DataFrame(manifest_rows, columns=list(MANIFEST_COLUMNS)), manifest_path)
        chunks.append(chunk)
    return pd.concat(chunks)
