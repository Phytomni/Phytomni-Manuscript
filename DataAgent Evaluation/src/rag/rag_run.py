"""Retrieve, validate, and cache optional knowledge context by content and config."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

import pandas as pd
from tqdm import tqdm

from utils import EvaluationError, post


CACHE_SCHEMA_VERSION = 2


def format_search_result(message):
    data = pd.DataFrame(message["doc_list"])
    data["score"] = data["score"].astype(float)
    ordered = data.sort_values(by="score", ascending=False, ignore_index=True)
    return "".join(
        f'[{i}]title: {row["subtitle"]} \n content:{row["content"]}\n'
        for i, row in ordered.head(6).iterrows()
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    raise ValueError("Optional RAG string setting must be a string or None.")


def _positive_int(value: Any, default: int, name: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def build_cache_identity(
    question: Any,
    config: Mapping[str, Any],
    *,
    default_run_id: str,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic cache key and non-secret metadata for a retrieval call."""
    question_text = str(question)
    question_sha256 = _sha256_text(question_text)
    repo_id = str(config["RAG_REPO_ID"])
    index_snapshot = _normalize_optional_text(config.get("RAG_INDEX_SNAPSHOT"))
    if index_snapshot is not None:
        run_id = None
    else:
        run_id = _normalize_optional_text(config.get("RUN_ID")) or default_run_id

    explicit_alias = _normalize_optional_text(config.get("RAG_SERVICE_ALIAS"))
    service_alias = (
        explicit_alias
        if explicit_alias is not None
        else f"url_sha256:{_sha256_text(str(config['RAG_URL']))}"
    )
    page_num = _positive_int(config.get("RAG_PAGE_NUM"), 1, "RAG_PAGE_NUM")
    page_size = _positive_int(config.get("RAG_PAGE_SIZE"), 30, "RAG_PAGE_SIZE")

    metadata = {
        "question_sha256": question_sha256,
        "repo_id": repo_id,
        "index_snapshot": index_snapshot,
        "run_id": run_id,
        "service_alias": service_alias,
        "page_num": page_num,
        "page_size": page_size,
    }
    key_payload = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "question": question_text,
        **metadata,
    }
    canonical = json.dumps(
        key_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return _sha256_text(canonical), metadata


def _load_valid_cache(
    path: Path,
    cache_key: str,
    expected_metadata: dict[str, Any],
) -> tuple[str | None, bool]:
    """Return (formatted_context, was_corrupt) for a cached JSON entry."""
    if not path.exists():
        return None, False
    if path.is_symlink() or not path.is_file():
        return None, True
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None, True
        if payload.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
            return None, True
        if payload.get("cache_key") != cache_key:
            return None, True
        if payload.get("metadata") != expected_metadata:
            return None, True
        response_obj = payload.get("response")
        if not isinstance(response_obj, dict):
            return None, True
        formatted = format_search_result(response_obj)
        if not isinstance(formatted, str):
            return None, True
        return formatted, False
    except Exception:
        return None, True


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError("Cache destination cannot be a symbolic link.")
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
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


def get_rag_with_records(
    questions,
    folder: Path,
    config: Mapping[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Retrieve formatted contexts and per-item cache provenance records."""
    cache_dir = Path(folder)
    cache_dir.mkdir(parents=True, exist_ok=True)
    default_run_id = f"run-{uuid.uuid4().hex[:12]}"
    contexts: list[str] = []
    records: list[dict[str, Any]] = []

    for row_key, question in tqdm(questions.items(), total=len(questions), desc="Process RAG"):
        cache_key, metadata = build_cache_identity(
            question,
            config,
            default_run_id=default_run_id,
        )
        cache_path = cache_dir / f"{cache_key}.json"
        try:
            cached_context, was_corrupt = _load_valid_cache(cache_path, cache_key, metadata)
            if cached_context is not None:
                contexts.append(cached_context)
                cache_status = "hit"
            else:
                body = {
                    "repo_id": metadata["repo_id"],
                    "content": str(question),
                    "page_num": metadata["page_num"],
                    "page_size": metadata["page_size"],
                }
                response = post(config["RAG_URL"], body, config)
                response.raise_for_status()
                message = response.json()
                if not isinstance(message, dict):
                    raise ValueError("RAG response JSON must be an object.")
                formatted = format_search_result(message)
                if not isinstance(formatted, str):
                    raise ValueError("Formatted RAG context must be a string.")
                _atomic_write_json(
                    cache_path,
                    {
                        "cache_schema_version": CACHE_SCHEMA_VERSION,
                        "cache_key": cache_key,
                        "metadata": metadata,
                        "response": message,
                    },
                )
                contexts.append(formatted)
                cache_status = "corrupt_miss" if was_corrupt else "miss"
        except EvaluationError:
            raise
        except Exception:
            contexts.append("Failure")
            cache_status = "failure"
        records.append(
            {
                "row_key": row_key,
                "question_sha256": metadata["question_sha256"],
                "cache_key": cache_key,
                "cache_status": cache_status,
            }
        )
    return contexts, records


def get_rag(questions, folder, config):
    """Backward-compatible wrapper returning formatted RAG context strings."""
    contexts, _ = get_rag_with_records(questions, Path(folder), config)
    return contexts
