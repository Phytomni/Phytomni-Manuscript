"""Pre-freeze SeedBench answer audit and truncation/contamination gate."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common

if TYPE_CHECKING:
    import pandas as pd


RULE_VERSION = "seedbench-answer-audit-v1"
AUDIT_TOPIC = "seedbench-audit"
AUDIT_OUTPUT_FILENAMES = {
    "audit": "answer_audit.tsv",
    "excluded": "excluded_items.tsv",
    "provenance": "answer_audit-provenance.json",
}
AUDIT_COLUMNS = (
    "task",
    "question_id",
    "model",
    "run_id",
    "status",
    "scorable",
    "reason",
    "raw_answer_sha256",
    "computed_sha256",
    "raw_char_len",
    "final_char_len",
    "preview_char_len",
    "has_tool_log",
    "rule_version",
)
EMPTY_STRING_SHA256 = audit_common.sha256_bytes(b"")

_TRUNCATION_MARKER_RE = re.compile(
    r"(?:"
    r"\[\s*truncated\s*\]"
    r"|<\s*truncated\s*>"
    r"|\(\s*truncated\s*\)"
    r"|\[\s*\.\.\.\s*\]"
    r"|\[\s*output\s+truncated\s*\]"
    r"|\[\s*response\s+truncated\s*\]"
    r"|\[\s*text\s+truncated\s*\]"
    r"|\[\s*cut\s*off\s*\]"
    r"|truncated\s+at\s+\d+\s+(?:chars?|characters?|bytes?|tokens?)"
    r")",
    re.IGNORECASE,
)

_LOG_TAG_RE = re.compile(
    r"(?:"
    r"</?(?:tool_call|tool_response|tool_result|search_results|retrieval_results|retrieval|observation)>"
    r"|\[(?:TOOL_CALL|TOOL_RESULT|TOOL_OUTPUT|SEARCH_LOG|RETRIEVAL_LOG|SEARCH_RESULTS)\]"
    r"|\"(?:tool_calls|function_call)\"\s*:"
    r"|\"role\"\s*:\s*\"tool\""
    r")",
    re.IGNORECASE,
)

_LOG_LINE_PREFIX_RE = re.compile(
    r"^\s*(?:Tool\s+Call|Tool\s+Output|Tool\s+Result|Tool\s+Response|"
    r"Search\s+Query|Search\s+Results|Search\s+Log|Retrieval\s+Log|"
    r"Retrieved\s+Documents|Action\s+Input|Calling\s+tool)\s*:",
    re.IGNORECASE | re.MULTILINE,
)

_REACT_STEP_PREFIX_RE = re.compile(
    r"^\s*(?:Thought|Action|Action\s+Input|Observation)\s*:",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class AnswerAuditKey:
    """Canonical alignment key for a SeedBench item answer."""

    task: str
    question_id: str
    model: str
    run_id: str

    def as_tuple(self) -> tuple[str, str, str, str]:
        return (self.task, self.question_id, self.model, self.run_id)


@dataclass(frozen=True)
class AnswerAuditRecord:
    """Aligned raw answer, final answer, preview, tool log, and digest record."""

    task: str
    question_id: str
    model: str
    run_id: str = "run-1"
    raw_full_answer: str | None = None
    final_answer: str | None = None
    display_preview: str | None = None
    tool_log: str | None = None
    raw_answer_sha256: str | None = None
    explicit_empty: bool = False
    item_score: float | None = None
    precision: float | None = None
    recall: float | None = None


@dataclass(frozen=True)
class AnswerAuditResult:
    """Deterministic audit verdict for one aligned answer record."""

    task: str
    question_id: str
    model: str
    run_id: str
    status: str
    scorable: bool
    reason: str
    raw_answer_sha256: str
    computed_sha256: str
    raw_char_len: int | None
    final_char_len: int | None
    preview_char_len: int | None
    has_tool_log: bool
    rule_version: str = RULE_VERSION
    item_score: float | None = None
    precision: float | None = None
    recall: float | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "question_id": self.question_id,
            "model": self.model,
            "run_id": self.run_id,
            "status": self.status,
            "scorable": self.scorable,
            "reason": self.reason,
            "raw_answer_sha256": self.raw_answer_sha256,
            "computed_sha256": self.computed_sha256,
            "raw_char_len": self.raw_char_len,
            "final_char_len": self.final_char_len,
            "preview_char_len": self.preview_char_len,
            "has_tool_log": self.has_tool_log,
            "rule_version": self.rule_version,
        }


def _clean_key_part(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def validate_key(task: Any, question_id: Any, model: Any, run_id: Any) -> AnswerAuditKey:
    """Validate and return a canonical AnswerAuditKey."""
    parts = (_clean_key_part(task), _clean_key_part(question_id), _clean_key_part(model), _clean_key_part(run_id))
    if any(not part for part in parts):
        raise ValueError(
            "Alignment key fields (task, question_id, model, run_id) must be non-empty strings."
        )
    return AnswerAuditKey(*parts)


def is_truncated_text(text: str) -> bool:
    """Return True if text ends with an ellipsis or contains explicit truncation markers."""
    if not isinstance(text, str) or not text:
        return False
    stripped = text.rstrip()
    if stripped.endswith("...") or stripped.endswith("\u2026"):
        return True
    if _TRUNCATION_MARKER_RE.search(text):
        return True
    return False


def is_log_contaminated(text: str, *, tool_log: str | None = None) -> bool:
    """Return True if tool/search/retrieval log blocks are mixed into answer text."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _LOG_TAG_RE.search(text) or _LOG_LINE_PREFIX_RE.search(text):
        return True
    react_matches = {m.group(0).strip().casefold() for m in _REACT_STEP_PREFIX_RE.finditer(text)}
    if len(react_matches) >= 2:
        return True
    if isinstance(tool_log, str) and tool_log.strip():
        stripped_log = tool_log.strip()
        if len(stripped_log) >= 12 and stripped_log in text:
            return True
        for line in stripped_log.splitlines():
            candidate = line.strip()
            if len(candidate) >= 20 and candidate in text:
                return True
    return False


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        import math

        if math.isnan(value):
            return None
    if isinstance(value, str):
        return value
    return str(value)


def _coerce_optional_float(value: Any, *, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not bool.")
    import math

    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return numeric


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no", ""}:
            return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def record_from_mapping(payload: Mapping[str, Any]) -> AnswerAuditRecord:
    """Construct an AnswerAuditRecord from a mapping without silent coercion."""
    return AnswerAuditRecord(
        task=str(payload.get("task", "") or ""),
        question_id=str(payload.get("question_id", "") or ""),
        model=str(payload.get("model", "") or ""),
        run_id=str(payload.get("run_id", "run-1") or "run-1"),
        raw_full_answer=_normalize_optional_text(payload.get("raw_full_answer")),
        final_answer=_normalize_optional_text(payload.get("final_answer")),
        display_preview=_normalize_optional_text(payload.get("display_preview")),
        tool_log=_normalize_optional_text(payload.get("tool_log")),
        raw_answer_sha256=_normalize_optional_text(payload.get("raw_answer_sha256")),
        explicit_empty=_coerce_bool(payload.get("explicit_empty", False)),
        item_score=_coerce_optional_float(payload.get("item_score"), field_name="item_score"),
        precision=_coerce_optional_float(payload.get("precision"), field_name="precision"),
        recall=_coerce_optional_float(payload.get("recall"), field_name="recall"),
    )


def _index_stream(
    items: Sequence[Mapping[str, Any]],
    *,
    stream_name: str,
    value_field: str,
) -> dict[tuple[str, str, str, str], Mapping[str, Any]]:
    indexed: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for item in items:
        key = validate_key(
            item.get("task"),
            item.get("question_id"),
            item.get("model"),
            item.get("run_id", "run-1"),
        ).as_tuple()
        if key in indexed:
            raise ValueError(f"Duplicate alignment key in {stream_name}: {key}")
        if value_field not in item:
            raise ValueError(f"{stream_name} entry for {key} is missing {value_field!r}.")
        indexed[key] = item
    return indexed


def align_seedbench_artifacts(
    *,
    raw_answers: Sequence[Mapping[str, Any]] = (),
    final_answers: Sequence[Mapping[str, Any]] = (),
    tool_logs: Sequence[Mapping[str, Any]] = (),
    display_previews: Sequence[Mapping[str, Any]] = (),
    digests: Sequence[Mapping[str, Any]] = (),
) -> list[AnswerAuditRecord]:
    """Align separate answer/log/preview/digest streams by (task, question_id, model, run_id)."""
    raw_map = _index_stream(raw_answers, stream_name="raw_answers", value_field="raw_full_answer")
    final_map = _index_stream(final_answers, stream_name="final_answers", value_field="final_answer")
    log_map = _index_stream(tool_logs, stream_name="tool_logs", value_field="tool_log")
    preview_map = _index_stream(
        display_previews, stream_name="display_previews", value_field="display_preview"
    )
    digest_map = _index_stream(digests, stream_name="digests", value_field="raw_answer_sha256")

    ordered_keys: list[tuple[str, str, str, str]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    for stream in (raw_map, final_map, preview_map, log_map, digest_map):
        for key in stream:
            if key not in seen_keys:
                seen_keys.add(key)
                ordered_keys.append(key)

    aligned: list[AnswerAuditRecord] = []
    for key in ordered_keys:
        raw_entry = raw_map.get(key, {})
        final_entry = final_map.get(key, {})
        log_entry = log_map.get(key, {})
        preview_entry = preview_map.get(key, {})
        digest_entry = digest_map.get(key, {})
        aligned.append(
            AnswerAuditRecord(
                task=key[0],
                question_id=key[1],
                model=key[2],
                run_id=key[3],
                raw_full_answer=_normalize_optional_text(raw_entry.get("raw_full_answer")),
                final_answer=_normalize_optional_text(final_entry.get("final_answer")),
                display_preview=_normalize_optional_text(preview_entry.get("display_preview")),
                tool_log=_normalize_optional_text(log_entry.get("tool_log")),
                raw_answer_sha256=_normalize_optional_text(digest_entry.get("raw_answer_sha256")),
                explicit_empty=_coerce_bool(raw_entry.get("explicit_empty", False)),
                item_score=_coerce_optional_float(
                    final_entry.get("item_score", raw_entry.get("item_score")),
                    field_name="item_score",
                ),
                precision=_coerce_optional_float(
                    final_entry.get("precision", raw_entry.get("precision")),
                    field_name="precision",
                ),
                recall=_coerce_optional_float(
                    final_entry.get("recall", raw_entry.get("recall")),
                    field_name="recall",
                ),
            )
        )
    return aligned


def audit_answer_record(record: AnswerAuditRecord) -> AnswerAuditResult:
    """Audit a single aligned answer record against truncation, log contamination, and digest contracts."""
    task = _clean_key_part(record.task)
    question_id = _clean_key_part(record.question_id)
    model = _clean_key_part(record.model)
    run_id = _clean_key_part(record.run_id)
    has_tool_log = isinstance(record.tool_log, str) and bool(record.tool_log.strip())

    raw_text = record.raw_full_answer
    final_text = record.final_answer
    preview_text = record.display_preview
    expected_digest = (record.raw_answer_sha256 or "").strip()

    raw_len = len(raw_text) if raw_text is not None else None
    final_len = len(final_text) if final_text is not None else None
    preview_len = len(preview_text) if preview_text is not None else None
    computed_digest = (
        audit_common.sha256_bytes(raw_text.encode("utf-8")) if raw_text is not None else ""
    )

    def _verdict(status: str, reason: str) -> AnswerAuditResult:
        scorable = status not in audit_common.NON_SCORABLE_STATUSES
        return AnswerAuditResult(
            task=task,
            question_id=question_id,
            model=model,
            run_id=run_id,
            status=status,
            scorable=scorable,
            reason=reason,
            raw_answer_sha256=expected_digest,
            computed_sha256=computed_digest,
            raw_char_len=raw_len,
            final_char_len=final_len,
            preview_char_len=preview_len,
            has_tool_log=has_tool_log,
            rule_version=RULE_VERSION,
            item_score=record.item_score,
            precision=record.precision,
            recall=record.recall,
        )

    if not task or not question_id or not model or not run_id:
        return _verdict(audit_common.STATUS_INVALID_FORMAT, "invalid_alignment_key")

    if raw_text is None:
        for candidate in (final_text, preview_text):
            if candidate is not None and is_log_contaminated(candidate, tool_log=record.tool_log):
                return _verdict(audit_common.STATUS_LOG_CONTAMINATED, "log_contaminated_without_full_answer")
        for candidate in (final_text, preview_text):
            if candidate is not None and is_truncated_text(candidate):
                return _verdict(audit_common.STATUS_TRUNCATED, "truncated_preview_without_full_answer")
        if final_text is not None or preview_text is not None or expected_digest:
            return _verdict(audit_common.STATUS_UNVERIFIED, "missing_raw_full_answer")
        if has_tool_log:
            return _verdict(audit_common.STATUS_UNMATCHED, "orphan_tool_log_without_answer")
        return _verdict(audit_common.STATUS_NOT_MEASURED, "missing_full_answer")

    # Check log contamination across answer/preview texts.
    for label, candidate in (
        ("raw_full_answer", raw_text),
        ("final_answer", final_text),
        ("display_preview", preview_text),
    ):
        if candidate is not None and is_log_contaminated(candidate, tool_log=record.tool_log):
            return _verdict(audit_common.STATUS_LOG_CONTAMINATED, f"log_contaminated_in_{label}")

    # Check explicit truncation markers and length mismatches against the raw full answer.
    if is_truncated_text(raw_text):
        return _verdict(audit_common.STATUS_TRUNCATED, "truncated_raw_full_answer")
    if final_text is not None:
        if is_truncated_text(final_text) or len(final_text) < len(raw_text):
            return _verdict(audit_common.STATUS_TRUNCATED, "truncated_final_answer")
    if preview_text is not None:
        if is_truncated_text(preview_text) or len(preview_text) < len(raw_text):
            return _verdict(audit_common.STATUS_TRUNCATED, "truncated_display_preview")
        if len(preview_text) != len(raw_text):
            return _verdict(audit_common.STATUS_TRUNCATED, "preview_length_mismatch")

    # Verify SHA-256 digest and exact content agreement when optional text views are supplied.
    if not expected_digest:
        return _verdict(audit_common.STATUS_UNVERIFIED, "missing_raw_answer_sha256")
    try:
        audit_common.validate_sha256_hex(expected_digest)
    except ValueError:
        return _verdict(audit_common.STATUS_UNVERIFIED, "invalid_raw_answer_sha256_format")
    if expected_digest != computed_digest:
        return _verdict(audit_common.STATUS_UNVERIFIED, "raw_answer_sha256_mismatch")

    if final_text is not None and final_text != raw_text:
        return _verdict(audit_common.STATUS_UNVERIFIED, "final_answer_content_mismatch")
    if preview_text is not None and preview_text != raw_text:
        return _verdict(audit_common.STATUS_UNVERIFIED, "display_preview_content_mismatch")

    if raw_text == "" or (record.explicit_empty and raw_text.strip() == ""):
        return _verdict(audit_common.STATUS_MEASURED_ZERO, "verified_explicit_empty_answer")
    return _verdict(audit_common.STATUS_MEASURED, "verified_full_answer")


def audit_answer_records(
    records: Sequence[AnswerAuditRecord | Mapping[str, Any]],
) -> tuple[list[AnswerAuditResult], dict[str, Any]]:
    """Audit a batch of records, rejecting duplicate (task, question_id, model, run_id) keys."""
    seen_keys: set[tuple[str, str, str, str]] = set()
    results: list[AnswerAuditResult] = []
    status_counts: Counter[str] = Counter()

    for raw_item in records:
        record = raw_item if isinstance(raw_item, AnswerAuditRecord) else record_from_mapping(raw_item)
        result = audit_answer_record(record)
        key = (result.task, result.question_id, result.model, result.run_id)
        if result.status != audit_common.STATUS_INVALID_FORMAT:
            if key in seen_keys:
                raise ValueError(f"Duplicate alignment key in audit records: {key}")
            seen_keys.add(key)
        results.append(result)
        status_counts[result.status] += 1

    total = len(results)
    scorable = sum(1 for item in results if item.scorable)
    excluded = total - scorable
    exclusions = {
        status: int(status_counts[status])
        for status in sorted(audit_common.NON_SCORABLE_STATUSES)
        if status_counts[status] > 0
    }
    summary = {
        "total_records": total,
        "scorable_records": scorable,
        "excluded_records": excluded,
        "status_counts": {status: int(count) for status, count in sorted(status_counts.items())},
        "exclusions": exclusions,
    }
    return results, summary


def results_to_dataframes(results: Sequence[AnswerAuditResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert audit results into (answer_audit_df, excluded_items_df)."""
    import pandas as pd

    rows = [result.to_row() for result in results]
    audit_df = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
    excluded_df = audit_df.loc[~audit_df["scorable"].astype(bool)].reset_index(drop=True)
    return audit_df, excluded_df


def _tsv_cell_to_record(row: Mapping[str, str]) -> AnswerAuditRecord:
    def _opt_str(key: str) -> str | None:
        if key not in row:
            return None
        val = row[key]
        if val in ("", "NA", "na", "null", "NULL", "None"):
            return None
        return val

    explicit_empty = _coerce_bool(row.get("explicit_empty", False))
    raw_sha = _opt_str("raw_answer_sha256")
    raw_cell = row.get("raw_full_answer")
    if raw_cell is not None and raw_cell == "" and (explicit_empty or raw_sha == EMPTY_STRING_SHA256):
        raw_full: str | None = ""
        explicit_empty = True
    else:
        raw_full = _opt_str("raw_full_answer")

    final_cell = row.get("final_answer")
    if final_cell is not None and final_cell == "" and explicit_empty:
        final_ans: str | None = ""
    else:
        final_ans = _opt_str("final_answer")

    preview_cell = row.get("display_preview")
    if preview_cell is not None and preview_cell == "" and explicit_empty:
        preview_ans: str | None = ""
    else:
        preview_ans = _opt_str("display_preview")

    return AnswerAuditRecord(
        task=row.get("task", ""),
        question_id=row.get("question_id", ""),
        model=row.get("model", ""),
        run_id=row.get("run_id") or "run-1",
        raw_full_answer=raw_full,
        final_answer=final_ans,
        display_preview=preview_ans,
        tool_log=_opt_str("tool_log"),
        raw_answer_sha256=raw_sha,
        explicit_empty=explicit_empty,
        item_score=_coerce_optional_float(row.get("item_score"), field_name="item_score"),
        precision=_coerce_optional_float(row.get("precision"), field_name="precision"),
        recall=_coerce_optional_float(row.get("recall"), field_name="recall"),
    )


def load_audit_records(path: Path) -> list[AnswerAuditRecord]:
    """Load AnswerAuditRecord objects from .json, .jsonl, .tsv, or .csv."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audit records file does not exist: {path}")

    suffix = path.suffix.casefold()
    if suffix == ".jsonl":
        records: list[AnswerAuditRecord] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, Mapping):
                    raise ValueError(f"{path.name}:{line_no} must be a JSON object.")
                records.append(record_from_mapping(payload))
        return records

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping) and "records" in payload:
            payload = payload["records"]
        if not isinstance(payload, list):
            raise ValueError(f"{path.name} must contain a JSON list or {{\"records\": [...]}}.")
        return [record_from_mapping(item) for item in payload]

    if suffix in {".tsv", ".csv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"{path.name} is empty.")
            return [_tsv_cell_to_record(row) for row in reader]

    raise ValueError(f"Unsupported audit records format: {path.suffix!r}")


def run_answer_audit(
    input_path: Path | None = None,
    *,
    records: Sequence[AnswerAuditRecord | Mapping[str, Any]] | None = None,
    output_dir: Path,
    repo_root: Path = audit_common.REPO_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the SeedBench answer audit gate and write isolated TSVs and provenance."""
    if input_path is None and records is None:
        raise ValueError("Provide either input_path or records.")
    if input_path is not None and records is not None:
        raise ValueError("Provide either input_path or records, not both.")

    input_paths: tuple[Path, ...] = ()
    source_sha256: dict[str, Path | str] = {}
    if input_path is not None:
        input_path = Path(input_path)
        loaded_records = load_audit_records(input_path)
        input_paths = (input_path,)
        source_sha256["audit_records"] = input_path
    else:
        assert records is not None
        loaded_records = [
            item if isinstance(item, AnswerAuditRecord) else record_from_mapping(item)
            for item in records
        ]
        source_sha256["audit_records"] = audit_common.canonical_json_digest(
            [
                {
                    "task": r.task,
                    "question_id": r.question_id,
                    "model": r.model,
                    "run_id": r.run_id,
                    "raw_answer_sha256": r.raw_answer_sha256 or "",
                }
                for r in loaded_records
            ]
        )

    isolated_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=AUDIT_TOPIC,
        input_paths=input_paths,
        protected_dirs=(repo_root / "Supplementary Fig. 20",),
        repo_root=repo_root,
    )

    results, summary = audit_answer_records(loaded_records)
    audit_df, excluded_df = results_to_dataframes(results)

    audit_path = isolated_dir / AUDIT_OUTPUT_FILENAMES["audit"]
    excluded_path = isolated_dir / AUDIT_OUTPUT_FILENAMES["excluded"]
    provenance_path = isolated_dir / AUDIT_OUTPUT_FILENAMES["provenance"]

    audit_sha = audit_common.write_tsv(audit_df, audit_path)
    excluded_sha = audit_common.write_tsv(excluded_df, excluded_path)

    denominators = {
        "total_records": summary["total_records"],
        "scorable_records": summary["scorable_records"],
        "excluded_records": summary["excluded_records"],
    }
    audit_common.write_provenance(
        provenance_path,
        schema_version=1,
        rule_version=RULE_VERSION,
        mode="audit",
        source_sha256=source_sha256,
        outputs={
            audit_path.name: audit_sha,
            excluded_path.name: excluded_sha,
        },
        denominators=denominators,
        exclusions=summary["exclusions"],
        extra={"status_counts": summary["status_counts"]},
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    return audit_df, excluded_df, provenance


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit aligned SeedBench raw answers, final answers, display previews, "
            "tool logs, and SHA-256 digests before metric freezing."
        )
    )
    parser.add_argument(
        "--records",
        type=Path,
        required=True,
        help="Input .jsonl, .json, .tsv, or .csv of aligned answer audit records.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh isolated output directory (outside repo or under local_exports/seedbench-audit/).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_answer_audit(args.records, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
