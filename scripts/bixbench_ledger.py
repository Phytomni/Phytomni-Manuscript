#!/usr/bin/env python3
"""BixBench frozen cohort item ledger, retry reconciliation, and scoring."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common

if TYPE_CHECKING:
    import pandas as pd


SCHEMA_VERSION = 1
RULE_VERSION = "bixbench-ledger-v1"
OUTPUT_TOPIC = "bixbench-ledger"

OUTPUT_FILENAMES: dict[str, str] = {
    "item_ledger": "item_ledger.tsv",
    "excluded_items": "excluded_items.tsv",
    "model_summary": "model_summary.tsv",
    "bixbench_scores": "bixbench_scores.tsv",
    "historical_aggregates": "historical_aggregates.tsv",
    "anomalies": "ledger_anomalies.tsv",
    "provenance": "bixbench_ledger-provenance.json",
}

VALID_OUTCOMES: frozenset[str] = frozenset(
    {
        "correct",
        "incorrect",
        "refused",
        "timeout",
        "unexecuted",
        "invalid_format",
    }
)
SCORABLE_OUTCOMES: frozenset[str] = frozenset({"correct", "incorrect"})
EXCLUDED_OUTCOMES: frozenset[str] = VALID_OUTCOMES - SCORABLE_OUTCOMES

ITEM_LEDGER_COLUMNS: tuple[str, ...] = (
    "cohort_version",
    "model_id",
    "display_label",
    "agent_id",
    "question_id",
    "tool_access",
    "budget",
    "parse_rule",
    "event_present",
    "task_run_id",
    "canonical_attempt_index",
    "attempt_count",
    "first_attempt_outcome",
    "collapsed_task_run_ids",
    "outcome",
    "execution_state",
    "scorable",
    "is_correct",
    "status",
    "exclusion_category",
    "exclusion_reason",
    "raw_answer_ref",
    "raw_answer_sha256",
    "rule_version",
)

EXCLUDED_ITEM_COLUMNS: tuple[str, ...] = (
    "cohort_version",
    "model_id",
    "display_label",
    "agent_id",
    "question_id",
    "task_run_id",
    "canonical_attempt_index",
    "attempt_count",
    "outcome",
    "execution_state",
    "status",
    "exclusion_category",
    "exclusion_reason",
    "raw_answer_ref",
    "raw_answer_sha256",
    "rule_version",
)

MODEL_SUMMARY_COLUMNS: tuple[str, ...] = (
    "cohort_version",
    "model_id",
    "display_label",
    "agent_id",
    "tool_access",
    "budget",
    "parse_rule",
    "total_cohort_count",
    "correct_count",
    "incorrect_count",
    "scorable_count",
    "excluded_count",
    "refused_count",
    "timeout_count",
    "unexecuted_count",
    "never_returned_count",
    "invalid_format_count",
    "retried_item_count",
    "collapsed_retry_events",
    "all_items_accuracy",
    "scorable_accuracy",
    "coverage_rate",
    "cohort_complete",
    "status",
    "evidence_ref",
    "record_source",
)

BIXBENCH_SCORES_COLUMNS: tuple[str, ...] = (
    "model_id",
    "display_label",
    "agent_id",
    "accuracy",
    "status",
    "evidence_ref",
    "cohort_version",
    "scorable_accuracy",
    "correct_count",
    "scorable_count",
    "total_cohort_count",
    "record_source",
)

HISTORICAL_AGGREGATES_COLUMNS: tuple[str, ...] = (
    "model_id",
    "display_label",
    "agent_id",
    "accuracy",
    "status",
    "evidence_ref",
    "cohort_version",
    "record_source",
    "superseded_by_recomputed",
)

ANOMALY_COLUMNS: tuple[str, ...] = (
    "anomaly_type",
    "conflict_flag",
    "unknown_question_flag",
    "unknown_model_flag",
    "config_mismatch_flag",
    "duplicate_exact_flag",
    "model_id",
    "question_id",
    "attempt_index",
    "task_run_id",
    "outcome",
    "raw_answer_sha256",
    "detail",
)


class BixBenchLedgerError(ValueError):
    """Base error for BixBench ledger validation and reconciliation failures."""


class BixBenchConflictError(BixBenchLedgerError):
    """Raised when duplicate conflicting runs or cohort config conflicts occur."""

    def __init__(self, message: str, *, result: BixBenchLedgerResult | None = None) -> None:
        super().__init__(message)
        self.result = result


class BixBenchStrictError(BixBenchLedgerError):
    """Raised when --strict fails due to unknown questions or duplicate callbacks."""

    def __init__(self, message: str, *, result: BixBenchLedgerResult | None = None) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class CohortItem:
    """One expected (cohort_version, model_id, question_id) skeleton item."""

    cohort_version: str
    model_id: str
    display_label: str
    agent_id: str
    question_id: str
    tool_access: str
    budget: str
    parse_rule: str


@dataclass(frozen=True)
class ExecutionEvent:
    """One actual BixBench task execution event."""

    task_run_id: str
    model_id: str
    question_id: str
    attempt_index: int
    raw_answer_ref: str
    raw_answer_sha256: str
    tool_access: str
    budget: str
    parse_rule: str
    outcome: str


@dataclass(frozen=True)
class HistoricalAggregateRow:
    """One historical aggregate-only row without item-level execution logs."""

    model_id: str
    display_label: str
    agent_id: str
    accuracy: float
    status: str
    evidence_ref: str
    cohort_version: str = "historical_aggregate_only"


@dataclass(frozen=True)
class ItemLedgerRow:
    """Reconciled item-level ledger verdict for one expected cohort skeleton row."""

    cohort_version: str
    model_id: str
    display_label: str
    agent_id: str
    question_id: str
    tool_access: str
    budget: str
    parse_rule: str
    event_present: bool
    task_run_id: str
    canonical_attempt_index: int | None
    attempt_count: int
    first_attempt_outcome: str
    collapsed_task_run_ids: str
    outcome: str
    execution_state: str
    scorable: bool
    is_correct: bool
    status: str
    exclusion_category: str
    exclusion_reason: str
    raw_answer_ref: str
    raw_answer_sha256: str
    rule_version: str = RULE_VERSION

    def to_row(self) -> dict[str, Any]:
        return {
            "cohort_version": self.cohort_version,
            "model_id": self.model_id,
            "display_label": self.display_label,
            "agent_id": self.agent_id,
            "question_id": self.question_id,
            "tool_access": self.tool_access,
            "budget": self.budget,
            "parse_rule": self.parse_rule,
            "event_present": self.event_present,
            "task_run_id": self.task_run_id,
            "canonical_attempt_index": (
                "" if self.canonical_attempt_index is None else self.canonical_attempt_index
            ),
            "attempt_count": self.attempt_count,
            "first_attempt_outcome": self.first_attempt_outcome,
            "collapsed_task_run_ids": self.collapsed_task_run_ids,
            "outcome": self.outcome,
            "execution_state": self.execution_state,
            "scorable": self.scorable,
            "is_correct": self.is_correct,
            "status": self.status,
            "exclusion_category": self.exclusion_category,
            "exclusion_reason": self.exclusion_reason,
            "raw_answer_ref": self.raw_answer_ref,
            "raw_answer_sha256": self.raw_answer_sha256,
            "rule_version": self.rule_version,
        }

    def to_excluded_row(self) -> dict[str, Any]:
        return {
            "cohort_version": self.cohort_version,
            "model_id": self.model_id,
            "display_label": self.display_label,
            "agent_id": self.agent_id,
            "question_id": self.question_id,
            "task_run_id": self.task_run_id,
            "canonical_attempt_index": (
                "" if self.canonical_attempt_index is None else self.canonical_attempt_index
            ),
            "attempt_count": self.attempt_count,
            "outcome": self.outcome,
            "execution_state": self.execution_state,
            "status": self.status,
            "exclusion_category": self.exclusion_category,
            "exclusion_reason": self.exclusion_reason,
            "raw_answer_ref": self.raw_answer_ref,
            "raw_answer_sha256": self.raw_answer_sha256,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class ModelSummaryRow:
    """Recomputed per-model summary with both all-item and scorable denominators."""

    cohort_version: str
    model_id: str
    display_label: str
    agent_id: str
    tool_access: str
    budget: str
    parse_rule: str
    total_cohort_count: int
    correct_count: int
    incorrect_count: int
    scorable_count: int
    excluded_count: int
    refused_count: int
    timeout_count: int
    unexecuted_count: int
    never_returned_count: int
    invalid_format_count: int
    retried_item_count: int
    collapsed_retry_events: int
    all_items_accuracy: float
    scorable_accuracy: float
    coverage_rate: float
    cohort_complete: bool
    status: str
    evidence_ref: str
    record_source: str = "item_recomputed"

    def to_row(self) -> dict[str, Any]:
        return {
            "cohort_version": self.cohort_version,
            "model_id": self.model_id,
            "display_label": self.display_label,
            "agent_id": self.agent_id,
            "tool_access": self.tool_access,
            "budget": self.budget,
            "parse_rule": self.parse_rule,
            "total_cohort_count": self.total_cohort_count,
            "correct_count": self.correct_count,
            "incorrect_count": self.incorrect_count,
            "scorable_count": self.scorable_count,
            "excluded_count": self.excluded_count,
            "refused_count": self.refused_count,
            "timeout_count": self.timeout_count,
            "unexecuted_count": self.unexecuted_count,
            "never_returned_count": self.never_returned_count,
            "invalid_format_count": self.invalid_format_count,
            "retried_item_count": self.retried_item_count,
            "collapsed_retry_events": self.collapsed_retry_events,
            "all_items_accuracy": self.all_items_accuracy,
            "scorable_accuracy": self.scorable_accuracy,
            "coverage_rate": self.coverage_rate,
            "cohort_complete": self.cohort_complete,
            "status": self.status,
            "evidence_ref": self.evidence_ref,
            "record_source": self.record_source,
        }

    def to_score_row(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_label": self.display_label,
            "agent_id": self.agent_id,
            "accuracy": self.all_items_accuracy,
            "status": self.status,
            "evidence_ref": self.evidence_ref,
            "cohort_version": self.cohort_version,
            "scorable_accuracy": self.scorable_accuracy,
            "correct_count": self.correct_count,
            "scorable_count": self.scorable_count,
            "total_cohort_count": self.total_cohort_count,
            "record_source": self.record_source,
        }


@dataclass(frozen=True)
class LedgerAnomaly:
    """Explicit audit anomaly row for conflicts, config mismatches, or unknown keys."""

    anomaly_type: str
    conflict_flag: bool
    unknown_question_flag: bool
    unknown_model_flag: bool
    config_mismatch_flag: bool
    duplicate_exact_flag: bool
    model_id: str
    question_id: str
    attempt_index: int | None
    task_run_id: str
    outcome: str
    raw_answer_sha256: str
    detail: str

    def to_row(self) -> dict[str, Any]:
        return {
            "anomaly_type": self.anomaly_type,
            "conflict_flag": self.conflict_flag,
            "unknown_question_flag": self.unknown_question_flag,
            "unknown_model_flag": self.unknown_model_flag,
            "config_mismatch_flag": self.config_mismatch_flag,
            "duplicate_exact_flag": self.duplicate_exact_flag,
            "model_id": self.model_id,
            "question_id": self.question_id,
            "attempt_index": "" if self.attempt_index is None else self.attempt_index,
            "task_run_id": self.task_run_id,
            "outcome": self.outcome,
            "raw_answer_sha256": self.raw_answer_sha256,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BixBenchLedgerResult:
    """Complete reconciled BixBench ledger outputs and audit metadata."""

    cohort_version: str
    item_rows: tuple[ItemLedgerRow, ...]
    excluded_rows: tuple[ItemLedgerRow, ...]
    model_summaries: tuple[ModelSummaryRow, ...]
    historical_rows: tuple[HistoricalAggregateRow, ...]
    anomalies: tuple[LedgerAnomaly, ...]
    superseded_historical_models: frozenset[str]
    source_digests: dict[str, str]

    @property
    def has_conflicts(self) -> bool:
        return any(anomaly.conflict_flag for anomaly in self.anomalies)

    @property
    def has_anomalies(self) -> bool:
        return bool(self.anomalies)


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-empty string.")
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(f"{field_name} must be a non-empty string.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return text


def _optional_str(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _normalize_budget(value: Any, *, field_name: str = "budget") -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-empty string or finite number.")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{field_name} cannot be negative.")
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{field_name} must be finite and non-negative.")
        if value.is_integer():
            return str(int(value))
        return f"{value:g}"
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty.")
    return text


def _coerce_attempt_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("attempt_index must be an integer >= 1, not bool.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"attempt_index must be an integer >= 1, got {value!r}.")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("attempt_index must be an integer >= 1.")
        try:
            parsed = int(text)
        except ValueError as error:
            raise ValueError(f"attempt_index must be an integer >= 1, got {value!r}.") from error
    else:
        raise ValueError(f"attempt_index must be an integer >= 1, got {value!r}.")
    if parsed < 1:
        raise ValueError(f"attempt_index must be >= 1, got {parsed}.")
    return parsed


def _coerce_accuracy(value: Any, *, field_name: str = "accuracy") -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number in [0, 1].")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a finite number in [0, 1], got {value!r}.") from error
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{field_name} must lie in [0, 1], got {value!r}.")
    return numeric


def _validate_knowledge_agent_label(*, agent_id: str, display_label: str, status: str) -> None:
    if (
        status == audit_common.STATUS_UNVERIFIED
        and agent_id == "knowledge_agent"
        and "Analyst" in display_label
        and "Knowledge Agent" not in display_label
    ):
        raise ValueError(
            "Unverified knowledge_agent row cannot silently relabel display_label to Analyst: "
            f"{display_label!r}"
        )


def cohort_item_from_mapping(payload: Mapping[str, Any]) -> CohortItem:
    """Validate and construct a CohortItem from a mapping."""
    return CohortItem(
        cohort_version=_require_non_empty_str(payload.get("cohort_version"), field_name="cohort_version"),
        model_id=_require_non_empty_str(payload.get("model_id"), field_name="model_id"),
        display_label=_require_non_empty_str(payload.get("display_label"), field_name="display_label"),
        agent_id=_require_non_empty_str(payload.get("agent_id"), field_name="agent_id"),
        question_id=_require_non_empty_str(payload.get("question_id"), field_name="question_id"),
        tool_access=_require_non_empty_str(payload.get("tool_access"), field_name="tool_access"),
        budget=_normalize_budget(payload.get("budget"), field_name="budget"),
        parse_rule=_require_non_empty_str(payload.get("parse_rule"), field_name="parse_rule"),
    )


def validate_cohort_items(items: Sequence[CohortItem | Mapping[str, Any]]) -> list[CohortItem]:
    """Validate frozen cohort skeleton items and enforce key/model uniqueness."""
    if not items:
        raise ValueError("Frozen cohort manifest cannot be empty.")

    validated: list[CohortItem] = []
    seen_keys: set[tuple[str, str]] = set()
    versions: set[str] = set()
    model_meta: dict[str, tuple[str, str]] = {}
    label_to_model: dict[str, str] = {}

    for raw in items:
        item = raw if isinstance(raw, CohortItem) else cohort_item_from_mapping(raw)
        item = CohortItem(
            cohort_version=_require_non_empty_str(item.cohort_version, field_name="cohort_version"),
            model_id=_require_non_empty_str(item.model_id, field_name="model_id"),
            display_label=_require_non_empty_str(item.display_label, field_name="display_label"),
            agent_id=_require_non_empty_str(item.agent_id, field_name="agent_id"),
            question_id=_require_non_empty_str(item.question_id, field_name="question_id"),
            tool_access=_require_non_empty_str(item.tool_access, field_name="tool_access"),
            budget=_normalize_budget(item.budget, field_name="budget"),
            parse_rule=_require_non_empty_str(item.parse_rule, field_name="parse_rule"),
        )
        versions.add(item.cohort_version)
        if len(versions) > 1:
            raise ValueError(f"Cohort manifest mixes multiple cohort_version values: {sorted(versions)}")

        key = (item.model_id, item.question_id)
        if key in seen_keys:
            raise ValueError(f"Duplicate cohort manifest entry for (model_id, question_id)={key}.")
        seen_keys.add(key)

        expected_meta = (item.display_label, item.agent_id)
        if item.model_id in model_meta and model_meta[item.model_id] != expected_meta:
            raise ValueError(
                f"Inconsistent display_label/agent_id in cohort for model_id={item.model_id!r}."
            )
        model_meta[item.model_id] = expected_meta

        if item.display_label in label_to_model and label_to_model[item.display_label] != item.model_id:
            raise ValueError(
                f"Duplicate display_label {item.display_label!r} across distinct model_id entries."
            )
        label_to_model[item.display_label] = item.model_id
        validated.append(item)

    return validated


def parse_cohort_manifest(payload: Any) -> list[CohortItem]:
    """Parse either flat item rows or structured {cohort_version, models, questions} JSON."""
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        return validate_cohort_items(payload)

    if not isinstance(payload, Mapping):
        raise ValueError("Cohort manifest payload must be a list of items or a mapping.")

    if "items" in payload and isinstance(payload["items"], Sequence):
        top_version = payload.get("cohort_version")
        expanded_items: list[dict[str, Any]] = []
        for entry in payload["items"]:
            if not isinstance(entry, Mapping):
                raise ValueError("Cohort manifest 'items' entries must be mappings.")
            merged = dict(entry)
            if top_version is not None and "cohort_version" not in merged:
                merged["cohort_version"] = top_version
            expanded_items.append(merged)
        return validate_cohort_items(expanded_items)

    cohort_version = _require_non_empty_str(payload.get("cohort_version"), field_name="cohort_version")
    models = payload.get("models")
    questions = payload.get("questions")
    if not isinstance(models, Sequence) or isinstance(models, (str, bytes)) or not models:
        raise ValueError("Structured cohort manifest must include a non-empty 'models' list.")
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)) or not questions:
        raise ValueError("Structured cohort manifest must include a non-empty 'questions' list.")

    default_tool_access = payload.get("tool_access")
    default_budget = payload.get("budget")
    default_parse_rule = payload.get("parse_rule")

    seen_questions: set[str] = set()
    normalized_questions: list[dict[str, Any]] = []
    for q in questions:
        if isinstance(q, str):
            qid = _require_non_empty_str(q, field_name="question_id")
            q_entry: dict[str, Any] = {"question_id": qid}
        elif isinstance(q, Mapping):
            qid = _require_non_empty_str(q.get("question_id"), field_name="question_id")
            q_entry = dict(q)
            q_entry["question_id"] = qid
        else:
            raise ValueError(f"Unsupported question entry in cohort manifest: {q!r}")
        if qid in seen_questions:
            raise ValueError(f"Duplicate question_id in structured cohort manifest: {qid!r}")
        seen_questions.add(qid)
        normalized_questions.append(q_entry)

    rows: list[CohortItem] = []
    for model in models:
        if not isinstance(model, Mapping):
            raise ValueError("Each entry in cohort manifest 'models' must be a mapping.")
        for q_entry in normalized_questions:
            rows.append(
                cohort_item_from_mapping(
                    {
                        "cohort_version": cohort_version,
                        "model_id": model.get("model_id"),
                        "display_label": model.get("display_label"),
                        "agent_id": model.get("agent_id"),
                        "question_id": q_entry["question_id"],
                        "tool_access": q_entry.get("tool_access", model.get("tool_access", default_tool_access)),
                        "budget": q_entry.get("budget", model.get("budget", default_budget)),
                        "parse_rule": q_entry.get("parse_rule", model.get("parse_rule", default_parse_rule)),
                    }
                )
            )
    return validate_cohort_items(rows)


def execution_event_from_mapping(payload: Mapping[str, Any]) -> ExecutionEvent:
    """Validate and construct an ExecutionEvent from a mapping."""
    outcome_raw = _require_non_empty_str(payload.get("outcome"), field_name="outcome").lower()
    if outcome_raw not in VALID_OUTCOMES:
        raise ValueError(
            f"Unsupported outcome {outcome_raw!r}; expected one of {sorted(VALID_OUTCOMES)}."
        )

    sha_raw = _optional_str(payload.get("raw_answer_sha256"))
    if sha_raw:
        sha_raw = audit_common.validate_sha256_hex(sha_raw)

    return ExecutionEvent(
        task_run_id=_require_non_empty_str(payload.get("task_run_id"), field_name="task_run_id"),
        model_id=_require_non_empty_str(payload.get("model_id"), field_name="model_id"),
        question_id=_require_non_empty_str(payload.get("question_id"), field_name="question_id"),
        attempt_index=_coerce_attempt_index(payload.get("attempt_index", 1)),
        raw_answer_ref=_optional_str(payload.get("raw_answer_ref")),
        raw_answer_sha256=sha_raw,
        tool_access=_require_non_empty_str(payload.get("tool_access"), field_name="tool_access"),
        budget=_normalize_budget(payload.get("budget"), field_name="budget"),
        parse_rule=_require_non_empty_str(payload.get("parse_rule"), field_name="parse_rule"),
        outcome=outcome_raw,
    )


def validate_execution_events(
    events: Sequence[ExecutionEvent | Mapping[str, Any]],
) -> list[ExecutionEvent]:
    """Validate a sequence of execution events."""
    validated: list[ExecutionEvent] = []
    for raw in events:
        if isinstance(raw, ExecutionEvent):
            sha_raw = _optional_str(raw.raw_answer_sha256)
            if sha_raw:
                sha_raw = audit_common.validate_sha256_hex(sha_raw)
            outcome_raw = _require_non_empty_str(raw.outcome, field_name="outcome").lower()
            if outcome_raw not in VALID_OUTCOMES:
                raise ValueError(
                    f"Unsupported outcome {outcome_raw!r}; expected one of {sorted(VALID_OUTCOMES)}."
                )
            validated.append(
                ExecutionEvent(
                    task_run_id=_require_non_empty_str(raw.task_run_id, field_name="task_run_id"),
                    model_id=_require_non_empty_str(raw.model_id, field_name="model_id"),
                    question_id=_require_non_empty_str(raw.question_id, field_name="question_id"),
                    attempt_index=_coerce_attempt_index(raw.attempt_index),
                    raw_answer_ref=_optional_str(raw.raw_answer_ref),
                    raw_answer_sha256=sha_raw,
                    tool_access=_require_non_empty_str(raw.tool_access, field_name="tool_access"),
                    budget=_normalize_budget(raw.budget, field_name="budget"),
                    parse_rule=_require_non_empty_str(raw.parse_rule, field_name="parse_rule"),
                    outcome=outcome_raw,
                )
            )
        else:
            validated.append(execution_event_from_mapping(raw))
    return validated


def historical_aggregate_from_mapping(payload: Mapping[str, Any]) -> HistoricalAggregateRow:
    """Validate a historical aggregate-only row without item-level logs."""
    forbidden_backfill_keys = {"item_outcomes", "backfill_items", "synthetic_items"} & set(payload.keys())
    if forbidden_backfill_keys:
        raise ValueError(
            "Back-calculating item-level rows from historical aggregate scores is forbidden: "
            f"{sorted(forbidden_backfill_keys)}"
        )

    model_id = _require_non_empty_str(payload.get("model_id"), field_name="model_id")
    display_label = _require_non_empty_str(payload.get("display_label"), field_name="display_label")
    agent_id = _require_non_empty_str(payload.get("agent_id"), field_name="agent_id")
    accuracy = _coerce_accuracy(payload.get("accuracy"), field_name="accuracy")

    raw_status = _optional_str(payload.get("status"))
    status = raw_status if raw_status else audit_common.STATUS_UNVERIFIED
    if status != audit_common.STATUS_UNVERIFIED:
        raise ValueError(
            "Historical aggregate-only rows without item-level execution logs must carry "
            f"status='unverified', got {status!r} for model_id={model_id!r}."
        )

    evidence_ref = _require_non_empty_str(payload.get("evidence_ref"), field_name="evidence_ref")
    _validate_knowledge_agent_label(agent_id=agent_id, display_label=display_label, status=status)

    cohort_version = _optional_str(payload.get("cohort_version")) or "historical_aggregate_only"
    return HistoricalAggregateRow(
        model_id=model_id,
        display_label=display_label,
        agent_id=agent_id,
        accuracy=accuracy,
        status=status,
        evidence_ref=evidence_ref,
        cohort_version=cohort_version,
    )


def validate_historical_aggregates(
    rows: Sequence[HistoricalAggregateRow | Mapping[str, Any]],
) -> list[HistoricalAggregateRow]:
    """Validate historical aggregate-only rows and forbid duplicates or verified claims."""
    validated: list[HistoricalAggregateRow] = []
    seen_models: set[str] = set()
    seen_labels: set[str] = set()

    for raw in rows:
        if isinstance(raw, HistoricalAggregateRow):
            row = historical_aggregate_from_mapping(
                {
                    "model_id": raw.model_id,
                    "display_label": raw.display_label,
                    "agent_id": raw.agent_id,
                    "accuracy": raw.accuracy,
                    "status": raw.status,
                    "evidence_ref": raw.evidence_ref,
                    "cohort_version": raw.cohort_version,
                }
            )
        else:
            row = historical_aggregate_from_mapping(raw)

        if row.model_id in seen_models:
            raise ValueError(f"Duplicate model_id in historical aggregate rows: {row.model_id!r}")
        if row.display_label in seen_labels:
            raise ValueError(
                f"Duplicate display_label in historical aggregate rows: {row.display_label!r}"
            )
        seen_models.add(row.model_id)
        seen_labels.add(row.display_label)
        validated.append(row)

    return validated


def _read_delimited_records(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Input table has no header row: {path.name}")
        return [dict(row) for row in reader]


def load_cohort_manifest(path: Path) -> list[CohortItem]:
    """Load and validate a frozen cohort manifest from JSON, TSV, or CSV."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Cohort manifest file not found: {source}")
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        return parse_cohort_manifest(payload)
    rows = _read_delimited_records(source)
    return validate_cohort_items(rows)


def load_execution_events(path: Path) -> list[ExecutionEvent]:
    """Load and validate execution events from JSON, JSONL, TSV, or CSV."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Execution events file not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping) and isinstance(payload.get("events"), Sequence):
            records = payload["events"]
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            records = payload
        else:
            raise ValueError("Execution events JSON must be a list or {'events': [...]}.")
        return validate_execution_events(records)
    if suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return validate_execution_events(records)
    rows = _read_delimited_records(source)
    return validate_execution_events(rows)


def load_historical_aggregates(path: Path) -> list[HistoricalAggregateRow]:
    """Load and validate historical aggregate-only rows from TSV, CSV, or JSON."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Historical aggregate scores file not found: {source}")
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping) and isinstance(payload.get("rows"), Sequence):
            records = payload["rows"]
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            records = payload
        else:
            raise ValueError("Historical aggregate JSON must be a list or {'rows': [...]}.")
        return validate_historical_aggregates(records)
    rows = _read_delimited_records(source)
    return validate_historical_aggregates(rows)


def _event_fingerprint(event: ExecutionEvent) -> tuple[Any, ...]:
    return (
        event.task_run_id,
        event.model_id,
        event.question_id,
        event.attempt_index,
        event.raw_answer_ref,
        event.raw_answer_sha256,
        event.tool_access,
        event.budget,
        event.parse_rule,
        event.outcome,
    )


def _classify_event_verdict(
    event: ExecutionEvent | None,
) -> tuple[str, str, bool, bool, str, str, str]:
    """Map canonical attempt (or missing event) to status, scorable, and exclusions."""
    if event is None:
        return (
            "unexecuted",
            "never_returned",
            False,
            False,
            audit_common.STATUS_NOT_MEASURED,
            "unexecuted",
            "never_returned",
        )
    if event.outcome == "correct":
        return (
            "correct",
            "executed",
            True,
            True,
            audit_common.STATUS_MEASURED,
            "",
            "",
        )
    if event.outcome == "incorrect":
        return (
            "incorrect",
            "executed",
            True,
            False,
            audit_common.STATUS_MEASURED_ZERO,
            "",
            "",
        )
    if event.outcome == "refused":
        return (
            "refused",
            "executed",
            False,
            False,
            audit_common.STATUS_NOT_MEASURED,
            "refused",
            "refused",
        )
    if event.outcome == "timeout":
        return (
            "timeout",
            "executed",
            False,
            False,
            audit_common.STATUS_NOT_MEASURED,
            "timeout",
            "timeout",
        )
    if event.outcome == "invalid_format":
        return (
            "invalid_format",
            "executed",
            False,
            False,
            audit_common.STATUS_INVALID_FORMAT,
            "invalid_format",
            "invalid_format",
        )
    return (
        "unexecuted",
        "unexecuted_event",
        False,
        False,
        audit_common.STATUS_NOT_MEASURED,
        "unexecuted",
        "unexecuted",
    )


def audit_bixbench_ledger(
    *,
    cohort_items: Sequence[CohortItem | Mapping[str, Any]] = (),
    events: Sequence[ExecutionEvent | Mapping[str, Any]] = (),
    historical_rows: Sequence[HistoricalAggregateRow | Mapping[str, Any]] = (),
    source_digests: Mapping[str, str] | None = None,
) -> BixBenchLedgerResult:
    """Reconcile cohort skeleton, execution events, retries, anomalies, and historical rows."""
    if not cohort_items and not historical_rows:
        raise ValueError("Provide cohort_items and/or historical_rows to build a BixBench ledger.")
    if events and not cohort_items:
        raise ValueError("Execution events require a frozen cohort_items manifest.")

    validated_cohort = validate_cohort_items(cohort_items) if cohort_items else []
    validated_events = validate_execution_events(events) if events else []
    validated_historical = (
        validate_historical_aggregates(historical_rows) if historical_rows else []
    )

    cohort_version = (
        validated_cohort[0].cohort_version
        if validated_cohort
        else "historical_aggregate_only"
    )

    skeleton_by_key: dict[tuple[str, str], CohortItem] = {
        (item.model_id, item.question_id): item for item in validated_cohort
    }
    known_models = {item.model_id for item in validated_cohort}
    known_questions = {item.question_id for item in validated_cohort}

    anomalies: list[LedgerAnomaly] = []
    grouped_events: dict[tuple[str, str], list[ExecutionEvent]] = {}

    for event in validated_events:
        key = (event.model_id, event.question_id)
        if key not in skeleton_by_key:
            unknown_model = event.model_id not in known_models
            unknown_question = event.question_id not in known_questions or not unknown_model
            anomaly_type = "unknown_model" if unknown_model and not unknown_question else "unknown_question"
            if unknown_model and unknown_question:
                anomaly_type = "unknown_model_and_question"
            anomalies.append(
                LedgerAnomaly(
                    anomaly_type=anomaly_type,
                    conflict_flag=False,
                    unknown_question_flag=unknown_question,
                    unknown_model_flag=unknown_model,
                    config_mismatch_flag=False,
                    duplicate_exact_flag=False,
                    model_id=event.model_id,
                    question_id=event.question_id,
                    attempt_index=event.attempt_index,
                    task_run_id=event.task_run_id,
                    outcome=event.outcome,
                    raw_answer_sha256=event.raw_answer_sha256,
                    detail="Execution event does not match any frozen cohort skeleton key.",
                )
            )
            continue

        cohort_item = skeleton_by_key[key]
        mismatches: list[str] = []
        if event.tool_access != cohort_item.tool_access:
            mismatches.append(f"tool_access:{event.tool_access!r}!={cohort_item.tool_access!r}")
        if event.budget != cohort_item.budget:
            mismatches.append(f"budget:{event.budget!r}!={cohort_item.budget!r}")
        if event.parse_rule != cohort_item.parse_rule:
            mismatches.append(f"parse_rule:{event.parse_rule!r}!={cohort_item.parse_rule!r}")
        if mismatches:
            anomalies.append(
                LedgerAnomaly(
                    anomaly_type="config_mismatch",
                    conflict_flag=True,
                    unknown_question_flag=False,
                    unknown_model_flag=False,
                    config_mismatch_flag=True,
                    duplicate_exact_flag=False,
                    model_id=event.model_id,
                    question_id=event.question_id,
                    attempt_index=event.attempt_index,
                    task_run_id=event.task_run_id,
                    outcome=event.outcome,
                    raw_answer_sha256=event.raw_answer_sha256,
                    detail="Event configuration mismatches frozen cohort: " + "; ".join(mismatches),
                )
            )

        grouped_events.setdefault(key, []).append(event)

    item_rows: list[ItemLedgerRow] = []
    for cohort_item in validated_cohort:
        key = (cohort_item.model_id, cohort_item.question_id)
        raw_group = grouped_events.get(key, [])

        by_attempt: dict[int, list[ExecutionEvent]] = {}
        for event in raw_group:
            by_attempt.setdefault(event.attempt_index, []).append(event)

        deduped_attempts: list[ExecutionEvent] = []
        for attempt_idx in sorted(by_attempt):
            attempt_events = sorted(by_attempt[attempt_idx], key=_event_fingerprint)
            canonical_attempt = attempt_events[0]
            canonical_fp = _event_fingerprint(canonical_attempt)
            if len(attempt_events) > 1:
                for other in attempt_events[1:]:
                    if _event_fingerprint(other) == canonical_fp:
                        anomalies.append(
                            LedgerAnomaly(
                                anomaly_type="duplicate_exact_event",
                                conflict_flag=False,
                                unknown_question_flag=False,
                                unknown_model_flag=False,
                                config_mismatch_flag=False,
                                duplicate_exact_flag=True,
                                model_id=other.model_id,
                                question_id=other.question_id,
                                attempt_index=other.attempt_index,
                                task_run_id=other.task_run_id,
                                outcome=other.outcome,
                                raw_answer_sha256=other.raw_answer_sha256,
                                detail="Identical duplicate event callback deduplicated deterministically.",
                            )
                        )
                    else:
                        anomalies.append(
                            LedgerAnomaly(
                                anomaly_type="duplicate_conflicting_run",
                                conflict_flag=True,
                                unknown_question_flag=False,
                                unknown_model_flag=False,
                                config_mismatch_flag=False,
                                duplicate_exact_flag=False,
                                model_id=other.model_id,
                                question_id=other.question_id,
                                attempt_index=other.attempt_index,
                                task_run_id=other.task_run_id,
                                outcome=other.outcome,
                                raw_answer_sha256=other.raw_answer_sha256,
                                detail=(
                                    f"Duplicate conflicting run at attempt_index={attempt_idx}: "
                                    f"existing=({canonical_attempt.task_run_id},{canonical_attempt.outcome},"
                                    f"{canonical_attempt.raw_answer_sha256}) vs "
                                    f"incoming=({other.task_run_id},{other.outcome},{other.raw_answer_sha256})."
                                ),
                            )
                        )
            deduped_attempts.append(canonical_attempt)

        if not deduped_attempts:
            outcome, exec_state, scorable, is_correct, status, excl_cat, excl_reason = (
                _classify_event_verdict(None)
            )
            item_rows.append(
                ItemLedgerRow(
                    cohort_version=cohort_item.cohort_version,
                    model_id=cohort_item.model_id,
                    display_label=cohort_item.display_label,
                    agent_id=cohort_item.agent_id,
                    question_id=cohort_item.question_id,
                    tool_access=cohort_item.tool_access,
                    budget=cohort_item.budget,
                    parse_rule=cohort_item.parse_rule,
                    event_present=False,
                    task_run_id="",
                    canonical_attempt_index=None,
                    attempt_count=0,
                    first_attempt_outcome="",
                    collapsed_task_run_ids="",
                    outcome=outcome,
                    execution_state=exec_state,
                    scorable=scorable,
                    is_correct=is_correct,
                    status=status,
                    exclusion_category=excl_cat,
                    exclusion_reason=excl_reason,
                    raw_answer_ref="",
                    raw_answer_sha256="",
                )
            )
            continue

        # Deterministic retry collapsing: final attempt (highest attempt_index) is canonical.
        first_attempt = deduped_attempts[0]
        canonical = deduped_attempts[-1]
        outcome, exec_state, scorable, is_correct, status, excl_cat, excl_reason = (
            _classify_event_verdict(canonical)
        )
        item_rows.append(
            ItemLedgerRow(
                cohort_version=cohort_item.cohort_version,
                model_id=cohort_item.model_id,
                display_label=cohort_item.display_label,
                agent_id=cohort_item.agent_id,
                question_id=cohort_item.question_id,
                tool_access=cohort_item.tool_access,
                budget=cohort_item.budget,
                parse_rule=cohort_item.parse_rule,
                event_present=True,
                task_run_id=canonical.task_run_id,
                canonical_attempt_index=canonical.attempt_index,
                attempt_count=len(deduped_attempts),
                first_attempt_outcome=first_attempt.outcome,
                collapsed_task_run_ids=";".join(ev.task_run_id for ev in deduped_attempts),
                outcome=outcome,
                execution_state=exec_state,
                scorable=scorable,
                is_correct=is_correct,
                status=status,
                exclusion_category=excl_cat,
                exclusion_reason=excl_reason,
                raw_answer_ref=canonical.raw_answer_ref,
                raw_answer_sha256=canonical.raw_answer_sha256,
            )
        )

    excluded_rows = [row for row in item_rows if not row.scorable]

    model_order: list[str] = []
    rows_by_model: dict[str, list[ItemLedgerRow]] = {}
    for row in item_rows:
        if row.model_id not in rows_by_model:
            model_order.append(row.model_id)
            rows_by_model[row.model_id] = []
        rows_by_model[row.model_id].append(row)

    model_summaries: list[ModelSummaryRow] = []
    for model_id in model_order:
        m_rows = rows_by_model[model_id]
        first = m_rows[0]
        total_cohort = len(m_rows)
        correct_count = sum(1 for r in m_rows if r.outcome == "correct")
        incorrect_count = sum(1 for r in m_rows if r.outcome == "incorrect")
        scorable_count = correct_count + incorrect_count
        refused_count = sum(1 for r in m_rows if r.outcome == "refused")
        timeout_count = sum(1 for r in m_rows if r.outcome == "timeout")
        unexecuted_count = sum(1 for r in m_rows if r.outcome == "unexecuted")
        never_returned_count = sum(1 for r in m_rows if r.execution_state == "never_returned")
        invalid_format_count = sum(1 for r in m_rows if r.outcome == "invalid_format")
        excluded_count = total_cohort - scorable_count
        retried_item_count = sum(1 for r in m_rows if r.attempt_count > 1)
        collapsed_retry_events = sum(max(0, r.attempt_count - 1) for r in m_rows)

        all_items_accuracy = correct_count / total_cohort
        scorable_accuracy = (
            correct_count / scorable_count if scorable_count > 0 else float("nan")
        )
        coverage_rate = scorable_count / total_cohort

        if scorable_count == 0:
            if invalid_format_count == total_cohort:
                model_status = audit_common.STATUS_INVALID_FORMAT
            else:
                model_status = audit_common.STATUS_NOT_MEASURED
        elif correct_count == 0:
            model_status = audit_common.STATUS_MEASURED_ZERO
        else:
            model_status = audit_common.STATUS_MEASURED

        tool_values = {r.tool_access for r in m_rows}
        budget_values = {r.budget for r in m_rows}
        parse_values = {r.parse_rule for r in m_rows}
        tool_summary = first.tool_access if len(tool_values) == 1 else "per_item"
        budget_summary = first.budget if len(budget_values) == 1 else "per_item"
        parse_summary = first.parse_rule if len(parse_values) == 1 else "per_item"

        evidence_ref = (
            f"cohort={cohort_version}; rule={RULE_VERSION}; "
            f"all_items={correct_count}/{total_cohort}; "
            f"scorable={correct_count}/{scorable_count}"
        )
        model_summaries.append(
            ModelSummaryRow(
                cohort_version=cohort_version,
                model_id=model_id,
                display_label=first.display_label,
                agent_id=first.agent_id,
                tool_access=tool_summary,
                budget=budget_summary,
                parse_rule=parse_summary,
                total_cohort_count=total_cohort,
                correct_count=correct_count,
                incorrect_count=incorrect_count,
                scorable_count=scorable_count,
                excluded_count=excluded_count,
                refused_count=refused_count,
                timeout_count=timeout_count,
                unexecuted_count=unexecuted_count,
                never_returned_count=never_returned_count,
                invalid_format_count=invalid_format_count,
                retried_item_count=retried_item_count,
                collapsed_retry_events=collapsed_retry_events,
                all_items_accuracy=all_items_accuracy,
                scorable_accuracy=scorable_accuracy,
                coverage_rate=coverage_rate,
                cohort_complete=(excluded_count == 0),
                status=model_status,
                evidence_ref=evidence_ref,
            )
        )

    recomputed_models = {row.model_id for row in model_summaries}
    recomputed_labels = {row.display_label for row in model_summaries}
    superseded_models: set[str] = set()
    for hist in validated_historical:
        if hist.model_id in recomputed_models:
            superseded_models.add(hist.model_id)
        elif hist.display_label in recomputed_labels:
            raise ValueError(
                f"Historical aggregate display_label {hist.display_label!r} collides with a "
                "different recomputed model_id."
            )

    resolved_digests: dict[str, str] = {}
    if source_digests is not None:
        for k, v in source_digests.items():
            resolved_digests[k] = audit_common.validate_sha256_hex(v)
    else:
        if validated_cohort:
            resolved_digests["cohort_manifest"] = audit_common.canonical_json_digest(
                [
                    {
                        "cohort_version": c.cohort_version,
                        "model_id": c.model_id,
                        "display_label": c.display_label,
                        "agent_id": c.agent_id,
                        "question_id": c.question_id,
                        "tool_access": c.tool_access,
                        "budget": c.budget,
                        "parse_rule": c.parse_rule,
                    }
                    for c in validated_cohort
                ]
            )
        if validated_events:
            resolved_digests["execution_events"] = audit_common.canonical_json_digest(
                [
                    {
                        "task_run_id": e.task_run_id,
                        "model_id": e.model_id,
                        "question_id": e.question_id,
                        "attempt_index": e.attempt_index,
                        "raw_answer_sha256": e.raw_answer_sha256,
                        "tool_access": e.tool_access,
                        "budget": e.budget,
                        "parse_rule": e.parse_rule,
                        "outcome": e.outcome,
                    }
                    for e in validated_events
                ]
            )
        if validated_historical:
            resolved_digests["historical_scores"] = audit_common.canonical_json_digest(
                [
                    {
                        "model_id": h.model_id,
                        "display_label": h.display_label,
                        "agent_id": h.agent_id,
                        "accuracy": h.accuracy,
                        "status": h.status,
                        "evidence_ref": h.evidence_ref,
                        "cohort_version": h.cohort_version,
                    }
                    for h in validated_historical
                ]
            )

    return BixBenchLedgerResult(
        cohort_version=cohort_version,
        item_rows=tuple(item_rows),
        excluded_rows=tuple(excluded_rows),
        model_summaries=tuple(model_summaries),
        historical_rows=tuple(validated_historical),
        anomalies=tuple(anomalies),
        superseded_historical_models=frozenset(superseded_models),
        source_digests=resolved_digests,
    )


def validate_ledger_result(
    result: BixBenchLedgerResult,
    *,
    strict: bool = False,
    raise_on_conflict: bool = True,
) -> BixBenchLedgerResult:
    """Enforce conflict and --strict anomaly policies on a ledger result."""
    if raise_on_conflict and result.has_conflicts:
        conflict_count = sum(1 for a in result.anomalies if a.conflict_flag)
        raise BixBenchConflictError(
            f"Detected {conflict_count} conflicting BixBench run/config anomaly row(s); "
            "refusing to emit final scores.",
            result=result,
        )
    if strict and result.has_anomalies:
        raise BixBenchStrictError(
            f"Strict BixBench audit failed with {len(result.anomalies)} anomaly row(s).",
            result=result,
        )
    return result


def reconcile_bixbench_ledger(
    *,
    cohort_items: Sequence[CohortItem | Mapping[str, Any]] = (),
    events: Sequence[ExecutionEvent | Mapping[str, Any]] = (),
    historical_rows: Sequence[HistoricalAggregateRow | Mapping[str, Any]] = (),
    strict: bool = False,
    raise_on_conflict: bool = True,
    source_digests: Mapping[str, str] | None = None,
) -> BixBenchLedgerResult:
    """Reconcile BixBench ledger and enforce conflict/strict policies."""
    result = audit_bixbench_ledger(
        cohort_items=cohort_items,
        events=events,
        historical_rows=historical_rows,
        source_digests=source_digests,
    )
    return validate_ledger_result(result, strict=strict, raise_on_conflict=raise_on_conflict)


def results_to_dataframes(
    result: BixBenchLedgerResult,
) -> dict[str, pd.DataFrame]:
    """Convert BixBenchLedgerResult into ordered pandas DataFrames."""
    import pandas as pd

    item_df = pd.DataFrame(
        [row.to_row() for row in result.item_rows],
        columns=ITEM_LEDGER_COLUMNS,
    )
    excluded_df = pd.DataFrame(
        [row.to_excluded_row() for row in result.excluded_rows],
        columns=EXCLUDED_ITEM_COLUMNS,
    )
    summary_df = pd.DataFrame(
        [row.to_row() for row in result.model_summaries],
        columns=MODEL_SUMMARY_COLUMNS,
    )

    score_records: list[dict[str, Any]] = [
        row.to_score_row() for row in result.model_summaries
    ]
    for hist in result.historical_rows:
        if hist.model_id in result.superseded_historical_models:
            continue
        score_records.append(
            {
                "model_id": hist.model_id,
                "display_label": hist.display_label,
                "agent_id": hist.agent_id,
                "accuracy": hist.accuracy,
                "status": hist.status,
                "evidence_ref": hist.evidence_ref,
                "cohort_version": hist.cohort_version,
                "scorable_accuracy": pd.NA,
                "correct_count": pd.NA,
                "scorable_count": pd.NA,
                "total_cohort_count": pd.NA,
                "record_source": "historical_aggregate_only",
            }
        )
    scores_df = pd.DataFrame(score_records, columns=BIXBENCH_SCORES_COLUMNS)
    for int_col in ("correct_count", "scorable_count", "total_cohort_count"):
        scores_df[int_col] = scores_df[int_col].astype("Int64")

    historical_records = [
        {
            "model_id": hist.model_id,
            "display_label": hist.display_label,
            "agent_id": hist.agent_id,
            "accuracy": hist.accuracy,
            "status": hist.status,
            "evidence_ref": hist.evidence_ref,
            "cohort_version": hist.cohort_version,
            "record_source": "historical_aggregate_only",
            "superseded_by_recomputed": hist.model_id in result.superseded_historical_models,
        }
        for hist in result.historical_rows
    ]
    historical_df = pd.DataFrame(historical_records, columns=HISTORICAL_AGGREGATES_COLUMNS)

    anomalies_df = pd.DataFrame(
        [anomaly.to_row() for anomaly in result.anomalies],
        columns=ANOMALY_COLUMNS,
    )

    return {
        "item_ledger": item_df,
        "excluded_items": excluded_df,
        "model_summary": summary_df,
        "bixbench_scores": scores_df,
        "historical_aggregates": historical_df,
        "anomalies": anomalies_df,
    }


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def write_bixbench_outputs(
    result: BixBenchLedgerResult,
    output_dir: Path,
    *,
    strict: bool = False,
    input_paths: Sequence[Path] = (),
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Any]:
    """Write isolated TSV outputs and provenance; emit anomalies-only and fail on conflicts."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
        protected_dirs=(repo_root / "Supplementary Fig. 22",),
        repo_root=repo_root,
    )

    frames = results_to_dataframes(result)
    anomalies_path = isolated_dir / OUTPUT_FILENAMES["anomalies"]
    anomalies_sha = audit_common.write_tsv(frames["anomalies"], anomalies_path)
    provenance_path = isolated_dir / OUTPUT_FILENAMES["provenance"]

    anomaly_counts = dict(sorted(Counter(a.anomaly_type for a in result.anomalies).items()))
    blocked_by_conflict = result.has_conflicts
    blocked_by_strict = strict and result.has_anomalies

    if blocked_by_conflict or blocked_by_strict:
        mode_name = "recompute_blocked_conflict" if blocked_by_conflict else "recompute_blocked_strict"
        audit_common.write_provenance(
            provenance_path,
            schema_version=SCHEMA_VERSION,
            rule_version=RULE_VERSION,
            mode=mode_name,
            source_sha256=result.source_digests,
            outputs={anomalies_path.name: anomalies_sha},
            extra={
                "cohort_version": result.cohort_version,
                "anomaly_counts": anomaly_counts,
                "conflict_count": sum(1 for a in result.anomalies if a.conflict_flag),
                "strict": strict,
            },
        )
        validate_ledger_result(result, strict=strict, raise_on_conflict=True)

    outputs_sha: dict[str, str] = {anomalies_path.name: anomalies_sha}
    for key in (
        "item_ledger",
        "excluded_items",
        "model_summary",
        "bixbench_scores",
        "historical_aggregates",
    ):
        dest = isolated_dir / OUTPUT_FILENAMES[key]
        outputs_sha[dest.name] = audit_common.write_tsv(frames[key], dest)

    denominators = {
        row.model_id: {
            "total_cohort_count": row.total_cohort_count,
            "correct_count": row.correct_count,
            "incorrect_count": row.incorrect_count,
            "scorable_count": row.scorable_count,
            "excluded_count": row.excluded_count,
            "all_items_accuracy": _finite_or_none(row.all_items_accuracy),
            "scorable_accuracy": _finite_or_none(row.scorable_accuracy),
            "status": row.status,
        }
        for row in result.model_summaries
    }
    exclusions = {
        "refused_count": sum(row.refused_count for row in result.model_summaries),
        "timeout_count": sum(row.timeout_count for row in result.model_summaries),
        "unexecuted_count": sum(row.unexecuted_count for row in result.model_summaries),
        "never_returned_count": sum(row.never_returned_count for row in result.model_summaries),
        "invalid_format_count": sum(row.invalid_format_count for row in result.model_summaries),
        "total_excluded": len(result.excluded_rows),
    }

    mode = "recompute" if result.model_summaries else "historical_import"
    audit_common.write_provenance(
        provenance_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode=mode,
        source_sha256=result.source_digests,
        outputs=outputs_sha,
        denominators=denominators,
        exclusions=exclusions,
        extra={
            "cohort_version": result.cohort_version,
            "anomaly_counts": anomaly_counts,
            "recomputed_models": [row.model_id for row in result.model_summaries],
            "historical_unverified_models": [
                row.model_id
                for row in result.historical_rows
                if row.model_id not in result.superseded_historical_models
            ],
            "superseded_historical_models": sorted(result.superseded_historical_models),
        },
    )
    return json.loads(provenance_path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        type=Path,
        default=None,
        help="Path to frozen cohort manifest (.json, .tsv, or .csv).",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=None,
        help="Path to execution events log (.json, .jsonl, .tsv, or .csv).",
    )
    parser.add_argument(
        "--historical-scores",
        type=Path,
        default=None,
        help="Optional historical aggregate-only TSV/CSV/JSON (kept status=unverified).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh isolated output directory (outside repo or under local_exports/bixbench-ledger/<subpath>).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail loudly on any anomaly (unknown question, duplicate callback, or conflict).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cohort is None and args.historical_scores is None:
        parser.error("Provide --cohort (with optional --events) and/or --historical-scores.")
    if args.events is not None and args.cohort is None:
        parser.error("--events requires --cohort.")

    cohort_items = load_cohort_manifest(args.cohort) if args.cohort is not None else []
    events = load_execution_events(args.events) if args.events is not None else []
    historical_rows = (
        load_historical_aggregates(args.historical_scores)
        if args.historical_scores is not None
        else []
    )

    source_digests: dict[str, str] = {}
    input_paths: list[Path] = []
    if args.cohort is not None:
        source_digests["cohort_manifest"] = audit_common.sha256_file(args.cohort)
        input_paths.append(args.cohort)
    if args.events is not None:
        source_digests["execution_events"] = audit_common.sha256_file(args.events)
        input_paths.append(args.events)
    if args.historical_scores is not None:
        source_digests["historical_scores"] = audit_common.sha256_file(args.historical_scores)
        input_paths.append(args.historical_scores)

    result = audit_bixbench_ledger(
        cohort_items=cohort_items,
        events=events,
        historical_rows=historical_rows,
        source_digests=source_digests,
    )
    try:
        write_bixbench_outputs(
            result,
            args.output_dir,
            strict=args.strict,
            input_paths=input_paths,
        )
    except BixBenchLedgerError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
