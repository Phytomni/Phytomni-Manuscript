#!/usr/bin/env python3
"""Isolated GeneTuring answer-side runner and frozen answer artifact emitter.

Strictly isolates question ingestion, biological source-record view lookup,
retrieval requests, and prompt assembly from any gold/reference answer key.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import geneturing_rules

if TYPE_CHECKING:
    import pandas as pd


SCHEMA_VERSION = 1
RULE_VERSION = "geneturing-answer-v1"
OUTPUT_TOPIC = "geneturing-answer"

WHITELISTED_QUESTION_FIELDS: tuple[str, ...] = (
    "question_id",
    "task_type",
    "species",
    "question_text",
)

WHITELISTED_RESPONSE_FIELDS: frozenset[str] = frozenset(
    {
        "question_id",
        "model",
        "config_id",
        "raw_answer",
        "answer_summary",
        "status",
    }
)

FORBIDDEN_GOLD_COLUMNS: frozenset[str] = frozenset(
    {
        "gold",
        "gold_answer",
        "gold_answers",
        "gold_label",
        "standard_answer",
        "standard_answers",
        "answer_key",
        "answer_keys",
        "reference_answer",
        "reference_answers",
        "expected_answer",
        "expected_answers",
        "ground_truth",
        "ground_truth_answer",
        "correct_answer",
        "target_answer",
        "true_answer",
        "label",
        "score",
        "historical_score",
        "new_score",
        "accuracy",
        "is_correct",
        "correct",
    }
)

FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset(
    {
        "gold",
        "answer_key",
        "answerkey",
        "standard_answer",
        "reference_answer",
        "expected_answer",
        "ground_truth",
        "scoring",
        "scorer",
        "eval_key",
        "adjudication",
    }
)

FROZEN_ANSWER_COLUMNS: tuple[str, ...] = (
    "question_id",
    "task_type",
    "species",
    "model",
    "config_id",
    "question_sha256",
    "answer_summary",
    "raw_answer",
    "raw_answer_sha256",
    "source_version",
    "access_manifest_sha256",
    "prompt_digest",
    "retrieval_request_digest",
    "status",
    "rule_version",
)

OUTPUT_FILENAMES: dict[str, str] = {
    "frozen_answers": "frozen_answers.tsv",
    "access_manifest": "access_manifest.json",
    "provenance": "answer_provenance.json",
}


def _normalize_col_key(name: str) -> str:
    return re.sub(r"[\s-]+", "_", name.strip().lower())


def _check_no_forbidden_columns(columns: Sequence[str], *, context: str) -> None:
    for col in columns:
        norm = _normalize_col_key(str(col))
        if norm in FORBIDDEN_GOLD_COLUMNS:
            raise ValueError(
                f"Forbidden gold/answer-key column {col!r} detected in {context}."
            )


def _path_parts_to_check(candidate: Path) -> tuple[str, ...]:
    parts = candidate.parts
    for idx, part in enumerate(parts):
        if part.startswith("pytest-of-") and idx + 3 <= len(parts):
            return parts[idx + 3 :]
    lexical_root = audit_common.lexical_absolute(audit_common.REPO_ROOT)
    if audit_common.is_same_or_ancestor(lexical_root, candidate):
        return candidate.relative_to(lexical_root).parts
    return parts[-3:] if len(parts) > 3 else parts


def _validate_path_not_gold(
    path: Path,
    *,
    role: str,
    forbidden_gold_paths: Sequence[Path] = (),
) -> Path:
    audit_common.reject_symlink_components(path)
    lexical = audit_common.lexical_absolute(path)
    resolved = Path(path).resolve(strict=False)

    for candidate in (lexical, resolved):
        for part in _path_parts_to_check(candidate):
            norm_part = _normalize_col_key(part)
            stem_part = _normalize_col_key(Path(part).stem)
            for token in FORBIDDEN_PATH_TOKENS:
                if token in norm_part or token in stem_part:
                    raise ValueError(
                        f"Path for {role} references forbidden answer-key/scoring token {token!r}: {candidate.name}"
                    )

    for forbidden in forbidden_gold_paths:
        f_lex = audit_common.lexical_absolute(forbidden)
        f_res = Path(forbidden).resolve(strict=False)
        for cand in (lexical, resolved):
            for ref in (f_lex, f_res):
                if audit_common.is_same_or_ancestor(ref, cand) or audit_common.is_same_or_ancestor(cand, ref):
                    raise ValueError(
                        f"Path for {role} overlaps explicitly forbidden gold path: {cand.name}"
                    )
    return lexical


@dataclass(frozen=True)
class QuestionRecord:
    """Strictly whitelisted GeneTuring question record without any gold fields."""

    question_id: str
    task_type: str
    species: str
    question_text: str

    def __post_init__(self) -> None:
        qid = str(self.question_id).strip()
        if not qid:
            raise ValueError("QuestionRecord.question_id must be non-empty.")
        canon_task = geneturing_rules.normalize_task_name(str(self.task_type))
        species = str(self.species).strip()
        if not species:
            raise ValueError(f"QuestionRecord.species must be non-empty for {qid!r}.")
        qtext = str(self.question_text).strip()
        if not qtext:
            raise ValueError(f"QuestionRecord.question_text must be non-empty for {qid!r}.")
        object.__setattr__(self, "question_id", qid)
        object.__setattr__(self, "task_type", canon_task)
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "question_text", qtext)

    def to_whitelisted_dict(self) -> dict[str, str]:
        return {
            "question_id": self.question_id,
            "task_type": self.task_type,
            "species": self.species,
            "question_text": self.question_text,
        }

    def question_sha256(self) -> str:
        return audit_common.canonical_json_digest(self.to_whitelisted_dict())


@dataclass(frozen=True)
class SourceViewSpec:
    """Validated biological source-record view metadata."""

    view_id: str
    view_type: str
    sha256: str
    record_count: int


def validate_question_records(records: Sequence[Mapping[str, Any]]) -> list[QuestionRecord]:
    """Validate that raw question records contain ONLY whitelisted fields and unique question_id."""
    if not records:
        raise ValueError("Question input contains zero records.")
    allowed = set(WHITELISTED_QUESTION_FIELDS)
    validated: list[QuestionRecord] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(records):
        keys = [str(k) for k in row.keys()]
        _check_no_forbidden_columns(keys, context=f"question_row_{idx}")
        extra = sorted(set(keys) - allowed)
        if extra:
            raise ValueError(
                f"Non-whitelisted fields in question input row {idx}: {extra}. "
                f"Only {list(WHITELISTED_QUESTION_FIELDS)} are permitted."
            )
        missing = [field for field in WHITELISTED_QUESTION_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Missing required whitelisted question fields in row {idx}: {missing}")
        rec = QuestionRecord(
            question_id=row["question_id"],
            task_type=row["task_type"],
            species=row["species"],
            question_text=row["question_text"],
        )
        if rec.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id in question input: {rec.question_id!r}")
        seen_ids.add(rec.question_id)
        validated.append(rec)
    return validated


def load_question_table(
    path: Path,
    *,
    forbidden_gold_paths: Sequence[Path] = (),
) -> list[QuestionRecord]:
    """Load a TSV/CSV/JSON question file while rejecting gold columns and symlinks."""
    lexical = _validate_path_not_gold(
        Path(path),
        role="question_input",
        forbidden_gold_paths=forbidden_gold_paths,
    )
    if not lexical.is_file():
        raise FileNotFoundError(f"Question input file not found: {lexical}")

    suffix = lexical.suffix.lower()
    if suffix in {".tsv", ".csv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with lexical.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"Question table has no header: {lexical}")
            _check_no_forbidden_columns(reader.fieldnames, context=f"question_file:{lexical.name}")
            rows = list(reader)
        return validate_question_records(rows)
    if suffix == ".json":
        payload = json.loads(lexical.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON question input must be a list of objects.")
        return validate_question_records(payload)
    raise ValueError(f"Unsupported question input format: {lexical.suffix}")


def _load_source_view_manifest(
    manifest_path: Path,
    *,
    forbidden_gold_paths: Sequence[Path] = (),
) -> dict[str, dict[str, Any]]:
    lexical = _validate_path_not_gold(
        Path(manifest_path),
        role="source_view_manifest",
        forbidden_gold_paths=forbidden_gold_paths,
    )
    if not lexical.is_file():
        raise FileNotFoundError(f"Source view manifest not found: {lexical}")
    payload = json.loads(lexical.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping) and "views" in payload:
        entries = payload["views"]
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError("Source view manifest must be a list or mapping with 'views'.")
    by_path: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Source view manifest entry must be a mapping.")
        view_type = str(entry.get("view_type", "")).strip().lower()
        if view_type not in {"biological_source", "approved_biological_source"}:
            raise ValueError(
                f"Disallowed view_type in source view manifest: {view_type!r}"
            )
        raw_path = str(entry.get("path", "")).strip()
        if not raw_path:
            raise ValueError("Source view manifest entry missing 'path'.")
        resolved_entry = Path(raw_path)
        if not resolved_entry.is_absolute():
            resolved_entry = lexical.parent / resolved_entry
        norm_entry = str(audit_common.lexical_absolute(resolved_entry))
        by_path[norm_entry] = dict(entry)
    return by_path


def load_biological_source_views(
    source_paths: Sequence[Path],
    *,
    source_view_manifest: Path | None = None,
    forbidden_gold_paths: Sequence[Path] = (),
) -> tuple[list[SourceViewSpec], list[dict[str, str]]]:
    """Validate and load approved biological source-record views."""
    manifest_map = (
        _load_source_view_manifest(
            source_view_manifest,
            forbidden_gold_paths=forbidden_gold_paths,
        )
        if source_view_manifest is not None
        else None
    )

    specs: list[SourceViewSpec] = []
    records: list[dict[str, str]] = []

    for raw_path in source_paths:
        lexical = _validate_path_not_gold(
            Path(raw_path),
            role="biological_source_view",
            forbidden_gold_paths=forbidden_gold_paths,
        )
        if not lexical.exists():
            raise FileNotFoundError(f"Biological source view path does not exist: {lexical}")

        if lexical.is_dir():
            files = sorted(p for p in lexical.rglob("*") if p.is_file())
        else:
            files = [lexical]

        if not files:
            raise ValueError(f"Biological source view contains no files: {lexical}")

        for file_path in files:
            file_lex = _validate_path_not_gold(
                file_path,
                role="biological_source_file",
                forbidden_gold_paths=forbidden_gold_paths,
            )
            file_sha = audit_common.sha256_file(file_lex)
            if manifest_map is not None:
                entry = manifest_map.get(str(file_lex)) or manifest_map.get(str(lexical))
                if entry is None:
                    raise ValueError(
                        f"Source view file is not listed in approved source-view manifest: {file_lex.name}"
                    )
                expected_sha = str(entry.get("sha256", "")).strip()
                if expected_sha:
                    audit_common.validate_sha256_hex(expected_sha)
                    if str(file_lex) in manifest_map and expected_sha != file_sha:
                        raise ValueError(
                            f"Source view sha256 mismatch for {file_lex.name}."
                        )
                view_id = str(entry.get("view_id") or file_lex.stem)
                view_type = str(entry.get("view_type", "biological_source"))
            else:
                view_id = file_lex.stem
                view_type = "biological_source"

            suffix = file_lex.suffix.lower()
            file_records: list[dict[str, str]] = []
            if suffix in {".tsv", ".csv"}:
                delim = "\t" if suffix == ".tsv" else ","
                with file_lex.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle, delimiter=delim)
                    if reader.fieldnames is None:
                        raise ValueError(f"Source view file has no header: {file_lex.name}")
                    _check_no_forbidden_columns(
                        reader.fieldnames, context=f"source_view:{file_lex.name}"
                    )
                    for row in reader:
                        file_records.append({str(k): str(v) for k, v in row.items()})
            elif suffix == ".json":
                payload = json.loads(file_lex.read_text(encoding="utf-8"))
                if not isinstance(payload, list):
                    raise ValueError(f"JSON source view must be a list of records: {file_lex.name}")
                for idx, row in enumerate(payload):
                    if not isinstance(row, Mapping):
                        raise ValueError(f"Source view record {idx} must be a mapping.")
                    _check_no_forbidden_columns(
                        [str(k) for k in row.keys()],
                        context=f"source_view:{file_lex.name}[{idx}]",
                    )
                    file_records.append({str(k): str(v) for k, v in row.items()})
            else:
                raise ValueError(f"Unsupported biological source view extension: {file_lex.suffix}")

            specs.append(
                SourceViewSpec(
                    view_id=view_id,
                    view_type=view_type,
                    sha256=file_sha,
                    record_count=len(file_records),
                )
            )
            records.extend(file_records)

    return specs, records


def build_retrieval_request(
    question: QuestionRecord,
    *,
    source_version: str,
    view_ids: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Build a deterministic retrieval request exclusively from whitelisted question fields."""
    payload: dict[str, Any] = {
        "question_id": question.question_id,
        "task_type": question.task_type,
        "species": question.species,
        "question_text": question.question_text,
        "source_version": source_version,
        "view_ids": sorted(set(view_ids)),
    }
    return payload, audit_common.canonical_json_digest(payload)


def retrieve_biological_context(
    question: QuestionRecord,
    source_records: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Retrieve matching biological source records deterministically without any gold key."""
    q_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_.-]{2,}", question.question_text)
    }
    matched: list[dict[str, str]] = []
    for rec in source_records:
        entity_keys = [
            rec.get(k, "")
            for k in ("symbol", "gene_symbol", "alias", "rsid", "ensembl_id", "entity", "sequence_id", "query_key")
            if rec.get(k, "").strip()
        ]
        if any(key.strip().lower() in q_tokens for key in entity_keys):
            matched.append(dict(rec))
    return matched


def build_answer_prompt(
    question: QuestionRecord,
    *,
    retrieved_records: Sequence[Mapping[str, str]] = (),
) -> tuple[str, str]:
    """Construct the answer-side prompt exclusively from whitelisted fields + biological records."""
    context_lines = [
        json.dumps(dict(rec), sort_keys=True, ensure_ascii=False)
        for rec in retrieved_records
    ]
    context_block = "\n".join(context_lines) if context_lines else "(no matching biological source records)"
    prompt_text = (
        f"Question ID: {question.question_id}\n"
        f"Task Type: {question.task_type}\n"
        f"Species: {question.species}\n"
        f"Question: {question.question_text}\n"
        f"Biological Source Context:\n{context_block}\n"
    )
    prompt_digest = audit_common.sha256_bytes(prompt_text.encode("utf-8"))
    return prompt_text, prompt_digest


def load_response_records(
    path: Path,
    *,
    forbidden_gold_paths: Sequence[Path] = (),
) -> list[dict[str, str]]:
    """Load pre-generated answer submissions while rejecting any gold/score columns."""
    lexical = _validate_path_not_gold(
        Path(path),
        role="response_input",
        forbidden_gold_paths=forbidden_gold_paths,
    )
    if not lexical.is_file():
        raise FileNotFoundError(f"Response input file not found: {lexical}")

    suffix = lexical.suffix.lower()
    if suffix in {".tsv", ".csv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with lexical.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delim)
            if reader.fieldnames is None:
                raise ValueError(f"Response table has no header: {lexical.name}")
            _check_no_forbidden_columns(reader.fieldnames, context=f"response_file:{lexical.name}")
            extra = sorted(set(reader.fieldnames) - WHITELISTED_RESPONSE_FIELDS)
            if extra:
                raise ValueError(
                    f"Non-whitelisted columns in response input {lexical.name}: {extra}"
                )
            rows = [{str(k): str(v) for k, v in row.items()} for row in reader]
    elif suffix == ".json":
        payload = json.loads(lexical.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON response input must be a list of objects.")
        rows = []
        for idx, row in enumerate(payload):
            if not isinstance(row, Mapping):
                raise ValueError(f"Response row {idx} must be a mapping.")
            keys = [str(k) for k in row.keys()]
            _check_no_forbidden_columns(keys, context=f"response_row_{idx}")
            extra = sorted(set(keys) - WHITELISTED_RESPONSE_FIELDS)
            if extra:
                raise ValueError(f"Non-whitelisted fields in response row {idx}: {extra}")
            rows.append({str(k): str(v) for k, v in row.items()})
    else:
        raise ValueError(f"Unsupported response input format: {lexical.suffix}")

    if not rows:
        raise ValueError("Response input contains zero records.")
    return rows


def run_answer_pipeline(
    questions: Sequence[QuestionRecord],
    *,
    output_dir: Path,
    source_views: Sequence[Path] = (),
    source_view_manifest: Path | None = None,
    forbidden_gold_paths: Sequence[Path] = (),
    source_version: str = "source-view-v1",
    responses: Sequence[Mapping[str, str]] | None = None,
    default_model: str = "BiologicalSourceLookup",
    default_config_id: str = "isolated-answer-v1",
    input_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Run the isolated answer-side pipeline and emit frozen answer artifacts."""
    if not str(source_version).strip():
        raise ValueError("source_version must be non-empty.")

    all_inputs = list(input_paths) + list(source_views)
    if source_view_manifest is not None:
        all_inputs.append(source_view_manifest)

    out_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=OUTPUT_TOPIC,
        input_paths=all_inputs,
    )

    view_specs, source_records = (
        load_biological_source_views(
            source_views,
            source_view_manifest=source_view_manifest,
            forbidden_gold_paths=forbidden_gold_paths,
        )
        if source_views
        else ([], [])
    )
    view_ids = [spec.view_id for spec in view_specs]

    # Build access manifest first (purely answer-side, zero gold).
    manifest_body = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "source_version": source_version,
        "manifest_valid": True,
        "whitelisted_question_fields": list(WHITELISTED_QUESTION_FIELDS),
        "forbidden_columns_blocked": sorted(FORBIDDEN_GOLD_COLUMNS),
        "approved_source_views": [
            {
                "view_id": spec.view_id,
                "view_type": spec.view_type,
                "sha256": spec.sha256,
                "record_count": spec.record_count,
            }
            for spec in view_specs
        ],
    }
    access_manifest_sha256 = audit_common.canonical_json_digest(manifest_body)

    # Index optional responses by question_id (preserving multi-model if provided).
    responses_by_qid: dict[str, list[Mapping[str, str]]] = {}
    if responses is not None:
        seen_resp_keys: set[tuple[str, str, str]] = set()
        for idx, row in enumerate(responses):
            keys = [str(k) for k in row.keys()]
            _check_no_forbidden_columns(keys, context=f"response_record_{idx}")
            extra = sorted(set(keys) - WHITELISTED_RESPONSE_FIELDS)
            if extra:
                raise ValueError(f"Non-whitelisted fields in response_record_{idx}: {extra}")
            qid = str(row.get("question_id", "")).strip()
            if not qid:
                raise ValueError(f"Response record {idx} missing question_id.")
            model = str(row.get("model", default_model)).strip() or default_model
            config_id = str(row.get("config_id", default_config_id)).strip() or default_config_id
            rkey = (qid, model, config_id)
            if rkey in seen_resp_keys:
                raise ValueError(f"Duplicate response key {rkey!r}.")
            seen_resp_keys.add(rkey)
            responses_by_qid.setdefault(qid, []).append(row)

    frozen_rows: list[dict[str, Any]] = []
    request_digests: dict[str, str] = {}
    prompt_digests: dict[str, str] = {}

    for q in questions:
        q_sha = q.question_sha256()
        _, req_digest = build_retrieval_request(
            q,
            source_version=source_version,
            view_ids=view_ids,
        )
        retrieved = retrieve_biological_context(q, source_records)
        _, prompt_digest = build_answer_prompt(q, retrieved_records=retrieved)
        request_digests[q.question_id] = req_digest
        prompt_digests[q.question_id] = prompt_digest

        q_responses = responses_by_qid.get(q.question_id)
        if q_responses is not None:
            for resp in q_responses:
                model = str(resp.get("model", default_model)).strip() or default_model
                config_id = str(resp.get("config_id", default_config_id)).strip() or default_config_id
                raw_ans = str(resp.get("raw_answer", ""))
                ans_summary = str(resp.get("answer_summary", "")).strip() or (
                    geneturing_rules.extract_final_answer(raw_ans) if raw_ans.strip() else ""
                )
                raw_sha = (
                    audit_common.sha256_bytes(raw_ans.encode("utf-8"))
                    if raw_ans.strip()
                    else ""
                )
                status = str(resp.get("status", "")).strip() or (
                    "frozen" if raw_ans.strip() else audit_common.STATUS_NOT_MEASURED
                )
                frozen_rows.append(
                    {
                        "question_id": q.question_id,
                        "task_type": q.task_type,
                        "species": q.species,
                        "model": model,
                        "config_id": config_id,
                        "question_sha256": q_sha,
                        "answer_summary": ans_summary,
                        "raw_answer": raw_ans,
                        "raw_answer_sha256": raw_sha,
                        "source_version": source_version,
                        "access_manifest_sha256": access_manifest_sha256,
                        "prompt_digest": prompt_digest,
                        "retrieval_request_digest": req_digest,
                        "status": status,
                        "rule_version": RULE_VERSION,
                    }
                )
        else:
            if retrieved:
                summary_val = "; ".join(
                    rec.get("answer_candidate") or rec.get("value") or rec.get("chromosome") or rec.get("symbol") or json.dumps(rec, sort_keys=True)
                    for rec in retrieved
                )
                raw_ans = summary_val
                raw_sha = audit_common.sha256_bytes(raw_ans.encode("utf-8"))
                status = "frozen"
            else:
                summary_val = ""
                raw_ans = ""
                raw_sha = ""
                status = audit_common.STATUS_NOT_MEASURED
            frozen_rows.append(
                {
                    "question_id": q.question_id,
                    "task_type": q.task_type,
                    "species": q.species,
                    "model": default_model,
                    "config_id": default_config_id,
                    "question_sha256": q_sha,
                    "answer_summary": summary_val,
                    "raw_answer": raw_ans,
                    "raw_answer_sha256": raw_sha,
                    "source_version": source_version,
                    "access_manifest_sha256": access_manifest_sha256,
                    "prompt_digest": prompt_digest,
                    "retrieval_request_digest": req_digest,
                    "status": status,
                    "rule_version": RULE_VERSION,
                }
            )

    import pandas as pd

    frozen_path = out_dir / OUTPUT_FILENAMES["frozen_answers"]
    manifest_path = out_dir / OUTPUT_FILENAMES["access_manifest"]
    provenance_path = out_dir / OUTPUT_FILENAMES["provenance"]

    frozen_df = pd.DataFrame(frozen_rows, columns=list(FROZEN_ANSWER_COLUMNS))
    frozen_sha = audit_common.write_tsv(frozen_df, frozen_path)

    full_manifest = {
        **manifest_body,
        "access_manifest_sha256": access_manifest_sha256,
        "question_count": len(questions),
        "retrieval_request_digests": request_digests,
        "prompt_digests": prompt_digests,
    }
    manifest_bytes = (
        json.dumps(full_manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    audit_common._atomic_write_bytes(manifest_path, manifest_bytes)
    manifest_sha = audit_common.sha256_bytes(manifest_bytes)

    source_sha256: dict[str, str] = {
        "questions_canonical": audit_common.canonical_json_digest(
            [q.to_whitelisted_dict() for q in questions]
        ),
        "access_manifest": access_manifest_sha256,
    }
    for spec in view_specs:
        clean_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"view_{spec.view_id}")
        source_sha256[clean_key] = spec.sha256

    audit_common.write_provenance(
        provenance_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="answer_isolated",
        source_sha256=source_sha256,
        outputs={
            "frozen_answers": frozen_sha,
            "access_manifest": manifest_sha,
        },
        denominators={
            "question_count": len(questions),
            "frozen_row_count": len(frozen_rows),
        },
        exclusions={
            "not_measured_rows": sum(
                1 for r in frozen_rows if r["status"] == audit_common.STATUS_NOT_MEASURED
            )
        },
    )

    return {
        "output_dir": out_dir,
        "frozen_answers": frozen_rows,
        "access_manifest": full_manifest,
        "access_manifest_sha256": access_manifest_sha256,
        "outputs": {
            "frozen_answers": frozen_path,
            "access_manifest": manifest_path,
            "provenance": provenance_path,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run isolated GeneTuring answer generation using whitelisted question fields and approved biological source views only."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Question-only TSV/CSV/JSON containing strictly whitelisted fields.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (outside repo or under local_exports/geneturing-answer/<run>).",
    )
    parser.add_argument(
        "--source-view",
        type=Path,
        action="append",
        default=[],
        help="Approved biological source-record view file or directory (repeatable).",
    )
    parser.add_argument(
        "--source-view-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest declaring approved biological source views and digests.",
    )
    parser.add_argument(
        "--forbidden-gold-path",
        type=Path,
        action="append",
        default=[],
        help="Explicit answer-key/gold path that must be rejected if referenced.",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help="Optional pre-generated answer submissions table (must contain no gold/score columns).",
    )
    parser.add_argument(
        "--source-version",
        default="source-view-v1",
        help="Version identifier for the biological source view snapshot.",
    )
    parser.add_argument(
        "--model",
        default="BiologicalSourceLookup",
        help="Default model label when synthesizing answers from source views.",
    )
    parser.add_argument(
        "--config-id",
        default="isolated-answer-v1",
        help="Configuration identifier recorded in frozen answer outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    questions = load_question_table(
        args.questions,
        forbidden_gold_paths=args.forbidden_gold_path,
    )
    responses = (
        load_response_records(
            args.responses,
            forbidden_gold_paths=args.forbidden_gold_path,
        )
        if args.responses is not None
        else None
    )
    input_paths = [args.questions]
    if args.responses is not None:
        input_paths.append(args.responses)
    run_answer_pipeline(
        questions,
        output_dir=args.output_dir,
        source_views=args.source_view,
        source_view_manifest=args.source_view_manifest,
        forbidden_gold_paths=args.forbidden_gold_path,
        source_version=args.source_version,
        responses=responses,
        default_model=args.model,
        default_config_id=args.config_id,
        input_paths=input_paths,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
