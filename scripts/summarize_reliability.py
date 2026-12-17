#!/usr/bin/env python3
"""Summarize accepted-task reliability, delivery failures, and adjudication coverage."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common


SCHEMA_VERSION = 1
RULE_VERSION = "reliability_ledger_v1"
OUTPUT_TOPIC = "reliability"

OUTPUT_FILENAMES = {
    "tasks_tsv": "reliability_tasks.tsv",
    "tasks_csv": "reliability_tasks.csv",
    "summary_tsv": "reliability_summary.tsv",
    "summary_csv": "reliability_summary.csv",
    "unmatched_tsv": "unmatched.tsv",
    "unmatched_csv": "unmatched.csv",
    "provenance": "reliability_provenance.json",
}

_COMPUTE_OUTCOME_ALIASES: dict[str, str] = {
    "success": "success",
    "succeeded": "success",
    "completed": "success",
    "ok": "success",
    "failed": "failed",
    "failure": "failed",
    "error": "failed",
    "timeout": "failed",
    "crashed": "failed",
    "running": "running",
    "pending": "running",
    "queued": "running",
    "in_progress": "running",
    "started": "running",
    "unknown": "unknown",
    "unverified": "unknown",
    "na": "unknown",
    "n/a": "unknown",
    "none": "unknown",
    "": "unknown",
}

_DELIVERY_OUTCOME_ALIASES: dict[str, str] = {
    "success": "success",
    "succeeded": "success",
    "delivered": "success",
    "ok": "success",
    "sent": "success",
    "failed": "failed",
    "failure": "failed",
    "error": "failed",
    "timeout": "failed",
    "undelivered": "failed",
    "dropped": "failed",
    "running": "running",
    "pending": "running",
    "in_progress": "running",
    "unknown": "unknown",
    "unverified": "unknown",
    "not_attempted": "not_attempted",
    "skipped": "not_attempted",
    "not_applicable": "not_attempted",
    "na": "unknown",
    "n/a": "unknown",
    "none": "unknown",
    "": "unknown",
}

TASK_COLUMNS: tuple[str, ...] = (
    "task_key",
    "submission_id",
    "web_request_id",
    "bot_run_id",
    "submit_ts",
    "overall_outcome",
    "compute_outcome",
    "delivery_outcome",
    "attempt_count",
    "first_try_success",
    "retry_success",
    "human_intervention",
    "duplicate_callbacks_deduped",
    "post_cutoff_events_ignored",
    "has_in_window_run_event",
    "outcome_conflict",
    "adjudication_status",
    "decision_adjudicated",
    "decision_incorrect",
    "last_in_window_event_ts",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "scope",
    "entrance_log_present",
    "sitewide_claim_allowed",
    "cutoff_ts",
    "total_initiated_count",
    "accepted_count",
    "entry_rejected_count",
    "covered_task_count",
    "success_count",
    "first_try_success_count",
    "retry_success_count",
    "failed_count",
    "compute_failed_count",
    "delivery_failed_count",
    "unknown_count",
    "running_count",
    "human_intervention_count",
    "duplicate_callbacks_deduped",
    "adjudicated_count",
    "unadjudicated_count",
    "incorrect_decision_count",
    "adjudication_rate_status",
    "adjudication_coverage",
    "incorrect_decision_rate",
    "covered_failure_rate",
    "accepted_failure_rate",
    "entry_rejection_rate",
    "sitewide_failure_rate",
    "unmatched_count",
    "unmatched_left_count",
    "unmatched_right_count",
    "scope_note",
)

UNMATCHED_COLUMNS: tuple[str, ...] = (
    "side",
    "source_table",
    "unmatched_reason",
    "submission_id",
    "web_request_id",
    "bot_run_id",
    "event_ts",
    "detail",
)


def _clean_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "na", "n/a", "none", "null", "nan"}:
        return True
    return False


def _parse_bool(value: Any, *, field: str, allow_none: bool = False, default_if_empty: bool | None = None) -> bool | None:
    if _is_missing_scalar(value):
        if default_if_empty is not None:
            return default_if_empty
        if allow_none:
            return None
        raise ValueError(f"Field {field!r} must be a boolean value, got {value!r}.")
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"Field {field!r} must be 0/1 or boolean, got {value!r}.")
    if isinstance(value, float) and value.is_integer() and value in (0.0, 1.0):
        return bool(int(value))
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "t", "1", "yes", "y"}:
            return True
        if normalized in {"false", "f", "0", "no", "n"}:
            return False
    raise ValueError(f"Field {field!r} must be a boolean value, got {value!r}.")


def _parse_int(value: Any, *, field: str, min_value: int = 1) -> int:
    if isinstance(value, bool) or _is_missing_scalar(value):
        raise ValueError(f"Field {field!r} must be an integer >= {min_value}, got {value!r}.")
    try:
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError
            parsed = int(value)
        else:
            parsed = int(str(value).strip())
    except ValueError as error:
        raise ValueError(f"Field {field!r} must be an integer >= {min_value}, got {value!r}.") from error
    if parsed < min_value:
        raise ValueError(f"Field {field!r} must be >= {min_value}, got {parsed}.")
    return parsed


def _parse_ts(value: Any, *, field: str) -> tuple[datetime, str]:
    if _is_missing_scalar(value):
        raise ValueError(f"Timestamp field {field!r} is required.")
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z") or raw.endswith("z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as error:
            raise ValueError(f"Invalid ISO-8601 timestamp in {field!r}: {value!r}.") from error
    else:
        raise ValueError(f"Invalid timestamp in {field!r}: {value!r}.")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt, dt.isoformat().replace("+00:00", "Z")


def _normalize_compute_outcome(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        key = ""
    else:
        key = str(value).strip().lower()
    if key not in _COMPUTE_OUTCOME_ALIASES:
        raise ValueError(f"Unsupported compute_outcome value: {value!r}.")
    return _COMPUTE_OUTCOME_ALIASES[key]


def _normalize_delivery_outcome(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        key = ""
    else:
        key = str(value).strip().lower()
    if key not in _DELIVERY_OUTCOME_ALIASES:
        raise ValueError(f"Unsupported delivery_outcome value: {value!r}.")
    return _DELIVERY_OUTCOME_ALIASES[key]


@dataclass(frozen=True)
class EntranceSubmission:
    """Normalized entrance intake record for reliability ledger joining."""

    submission_id: str
    web_request_id: str
    accepted: bool
    submit_ts: str
    cutoff_ts: str | None = None

    def __post_init__(self) -> None:
        sub_id = _clean_id(self.submission_id)
        req_id = _clean_id(self.web_request_id)
        if not sub_id and not req_id:
            raise ValueError("EntranceSubmission requires submission_id or web_request_id.")
        accepted_val = _parse_bool(self.accepted, field="accepted")
        _, submit_iso = _parse_ts(self.submit_ts, field="submit_ts")
        cutoff_iso: str | None = None
        if not _is_missing_scalar(self.cutoff_ts):
            _, cutoff_iso = _parse_ts(self.cutoff_ts, field="cutoff_ts")
        object.__setattr__(self, "submission_id", sub_id)
        object.__setattr__(self, "web_request_id", req_id)
        object.__setattr__(self, "accepted", bool(accepted_val))
        object.__setattr__(self, "submit_ts", submit_iso)
        object.__setattr__(self, "cutoff_ts", cutoff_iso)


@dataclass(frozen=True)
class RunEvent:
    """Normalized execution/delivery callback event for a single attempt."""

    submission_id: str
    web_request_id: str
    bot_run_id: str
    attempt_index: int
    compute_outcome: str
    delivery_outcome: str
    human_intervention: bool
    event_ts: str
    event_id: str = ""

    def __post_init__(self) -> None:
        sub_id = _clean_id(self.submission_id)
        req_id = _clean_id(self.web_request_id)
        run_id = _clean_id(self.bot_run_id)
        if not run_id:
            raise ValueError("RunEvent requires non-empty bot_run_id.")
        if not sub_id and not req_id:
            raise ValueError("RunEvent requires submission_id or web_request_id.")
        attempt_val = _parse_int(self.attempt_index, field="attempt_index", min_value=1)
        compute_val = _normalize_compute_outcome(self.compute_outcome)
        delivery_val = _normalize_delivery_outcome(self.delivery_outcome)
        intervention_val = _parse_bool(
            self.human_intervention,
            field="human_intervention",
            default_if_empty=False,
        )
        _, event_iso = _parse_ts(self.event_ts, field="event_ts")
        object.__setattr__(self, "submission_id", sub_id)
        object.__setattr__(self, "web_request_id", req_id)
        object.__setattr__(self, "bot_run_id", run_id)
        object.__setattr__(self, "attempt_index", attempt_val)
        object.__setattr__(self, "compute_outcome", compute_val)
        object.__setattr__(self, "delivery_outcome", delivery_val)
        object.__setattr__(self, "human_intervention", bool(intervention_val))
        object.__setattr__(self, "event_ts", event_iso)
        object.__setattr__(self, "event_id", _clean_id(self.event_id))


@dataclass(frozen=True)
class AdjudicationRecord:
    """Independent human/expert adjudication record for an execution decision."""

    submission_id: str
    web_request_id: str
    bot_run_id: str
    decision_adjudicated: bool
    decision_incorrect: bool | None
    adjudication_ts: str | None = None

    def __post_init__(self) -> None:
        sub_id = _clean_id(self.submission_id)
        req_id = _clean_id(self.web_request_id)
        run_id = _clean_id(self.bot_run_id)
        if not sub_id and not req_id and not run_id:
            raise ValueError(
                "AdjudicationRecord requires submission_id, web_request_id, or bot_run_id."
            )
        adjudicated_val = bool(_parse_bool(self.decision_adjudicated, field="decision_adjudicated"))
        incorrect_val = _parse_bool(
            self.decision_incorrect,
            field="decision_incorrect",
            allow_none=True,
        )
        if not adjudicated_val:
            if incorrect_val is True:
                raise ValueError(
                    "decision_incorrect cannot be True when decision_adjudicated is False."
                )
            incorrect_val = None
        elif incorrect_val is None:
            raise ValueError(
                "decision_incorrect must be explicitly True or False when decision_adjudicated is True."
            )
        adj_iso: str | None = None
        if not _is_missing_scalar(self.adjudication_ts):
            _, adj_iso = _parse_ts(self.adjudication_ts, field="adjudication_ts")
        object.__setattr__(self, "submission_id", sub_id)
        object.__setattr__(self, "web_request_id", req_id)
        object.__setattr__(self, "bot_run_id", run_id)
        object.__setattr__(self, "decision_adjudicated", adjudicated_val)
        object.__setattr__(self, "decision_incorrect", incorrect_val)
        object.__setattr__(self, "adjudication_ts", adj_iso)


@dataclass(frozen=True)
class TaskReliabilityRecord:
    """Reduced per-task reliability row."""

    task_key: str
    submission_id: str
    web_request_id: str
    bot_run_id: str
    submit_ts: str
    overall_outcome: str
    compute_outcome: str
    delivery_outcome: str
    attempt_count: int
    first_try_success: bool
    retry_success: bool
    human_intervention: bool
    duplicate_callbacks_deduped: int
    post_cutoff_events_ignored: int
    has_in_window_run_event: bool
    outcome_conflict: bool
    adjudication_status: str
    decision_adjudicated: bool
    decision_incorrect: bool | None
    last_in_window_event_ts: str


@dataclass(frozen=True)
class UnmatchedRecord:
    """Explicitly retained join orphan, rejection anomaly, or ID conflict."""

    side: str
    source_table: str
    unmatched_reason: str
    submission_id: str
    web_request_id: str
    bot_run_id: str
    event_ts: str
    detail: str


@dataclass(frozen=True)
class ReliabilitySummary:
    """Aggregate reliability metrics with explicit denominators and scope guards."""

    scope: str
    entrance_log_present: bool
    sitewide_claim_allowed: bool
    cutoff_ts: str | None
    total_initiated_count: int | None
    accepted_count: int | None
    entry_rejected_count: int | None
    covered_task_count: int
    success_count: int
    first_try_success_count: int
    retry_success_count: int
    failed_count: int
    compute_failed_count: int
    delivery_failed_count: int
    unknown_count: int
    running_count: int
    human_intervention_count: int
    duplicate_callbacks_deduped: int
    adjudicated_count: int
    unadjudicated_count: int
    incorrect_decision_count: int
    adjudication_rate_status: str
    adjudication_coverage: float | None
    incorrect_decision_rate: float | None
    covered_failure_rate: float | None
    accepted_failure_rate: float | None
    entry_rejection_rate: float | None
    sitewide_failure_rate: float | None
    unmatched_count: int
    unmatched_left_count: int
    unmatched_right_count: int
    scope_note: str


@dataclass(frozen=True)
class ReliabilityReport:
    """Complete reliability ledger report ready for serialization or assertions."""

    tasks: tuple[TaskReliabilityRecord, ...]
    summary: ReliabilitySummary
    unmatched: tuple[UnmatchedRecord, ...]
    exclusions: dict[str, int]
    rule_version: str = RULE_VERSION
    schema_version: int = SCHEMA_VERSION


def validate_entrance_submission(row: EntranceSubmission | Mapping[str, Any]) -> EntranceSubmission:
    """Validate and coerce an entrance submission row into EntranceSubmission."""
    if isinstance(row, EntranceSubmission):
        return row
    if not isinstance(row, Mapping):
        raise TypeError("Entrance submission row must be a Mapping or EntranceSubmission.")
    if "accepted" not in row:
        raise ValueError("Entrance submission row is missing required field 'accepted'.")
    submit_val = row.get("submit_ts")
    if _is_missing_scalar(submit_val):
        submit_val = row.get("cutoff_ts")
    return EntranceSubmission(
        submission_id=_clean_id(row.get("submission_id")),
        web_request_id=_clean_id(row.get("web_request_id")),
        accepted=row["accepted"],
        submit_ts=submit_val,
        cutoff_ts=row.get("cutoff_ts"),
    )


def validate_run_event(row: RunEvent | Mapping[str, Any]) -> RunEvent:
    """Validate and coerce a run event row into RunEvent."""
    if isinstance(row, RunEvent):
        return row
    if not isinstance(row, Mapping):
        raise TypeError("Run event row must be a Mapping or RunEvent.")
    for required in ("bot_run_id", "attempt_index", "compute_outcome", "delivery_outcome", "event_ts"):
        if required not in row:
            raise ValueError(f"Run event row is missing required field {required!r}.")
    return RunEvent(
        submission_id=_clean_id(row.get("submission_id")),
        web_request_id=_clean_id(row.get("web_request_id")),
        bot_run_id=_clean_id(row.get("bot_run_id")),
        attempt_index=row["attempt_index"],
        compute_outcome=row["compute_outcome"],
        delivery_outcome=row["delivery_outcome"],
        human_intervention=row.get("human_intervention", False),
        event_ts=row["event_ts"],
        event_id=_clean_id(row.get("event_id")),
    )


def validate_adjudication_record(row: AdjudicationRecord | Mapping[str, Any]) -> AdjudicationRecord:
    """Validate and coerce an adjudication row into AdjudicationRecord."""
    if isinstance(row, AdjudicationRecord):
        return row
    if not isinstance(row, Mapping):
        raise TypeError("Adjudication row must be a Mapping or AdjudicationRecord.")
    if "decision_adjudicated" not in row:
        raise ValueError("Adjudication row is missing required field 'decision_adjudicated'.")
    return AdjudicationRecord(
        submission_id=_clean_id(row.get("submission_id")),
        web_request_id=_clean_id(row.get("web_request_id")),
        bot_run_id=_clean_id(row.get("bot_run_id")),
        decision_adjudicated=row["decision_adjudicated"],
        decision_incorrect=row.get("decision_incorrect"),
        adjudication_ts=row.get("adjudication_ts"),
    )


def _reduce_attempt_pair(compute_outcome: str, delivery_outcome: str) -> str:
    if compute_outcome == "failed" or delivery_outcome == "failed":
        return "failed"
    if compute_outcome == "running" or delivery_outcome == "running":
        return "running"
    if compute_outcome == "success" and delivery_outcome == "success":
        return "success"
    return "unknown"


def _reduce_task_events(events: Sequence[RunEvent]) -> dict[str, Any]:
    """Deduplicate callbacks and reduce in-window attempt events for one task."""
    if not events:
        return {
            "bot_run_id": "",
            "overall_outcome": "running",
            "compute_outcome": "running",
            "delivery_outcome": "running",
            "attempt_count": 0,
            "first_try_success": False,
            "retry_success": False,
            "human_intervention": False,
            "duplicate_callbacks_deduped": 0,
            "outcome_conflict": False,
            "last_in_window_event_ts": "",
        }

    ordered = sorted(
        events,
        key=lambda ev: (
            _parse_ts(ev.event_ts, field="event_ts")[0],
            ev.attempt_index,
            ev.bot_run_id,
            ev.compute_outcome,
            ev.delivery_outcome,
        ),
    )

    seen_exact: set[tuple[Any, ...]] = set()
    unique_events: list[RunEvent] = []
    exact_dupes = 0
    for ev in ordered:
        sig = (
            ev.bot_run_id,
            ev.attempt_index,
            ev.compute_outcome,
            ev.delivery_outcome,
            ev.human_intervention,
            ev.event_ts,
        )
        if sig in seen_exact:
            exact_dupes += 1
        else:
            seen_exact.add(sig)
            unique_events.append(ev)

    by_attempt: dict[int, list[RunEvent]] = {}
    for ev in unique_events:
        by_attempt.setdefault(ev.attempt_index, []).append(ev)

    attempt_dupes = 0
    outcome_conflict = False
    attempt_states: dict[int, tuple[str, str, str, RunEvent]] = {}

    for attempt_idx in sorted(by_attempt):
        attempt_evs = by_attempt[attempt_idx]
        terminal_signatures: set[tuple[str, str, str]] = set()
        non_terminal_count = 0
        latest_ev = attempt_evs[-1]
        for ev in attempt_evs:
            overall = _reduce_attempt_pair(ev.compute_outcome, ev.delivery_outcome)
            if overall == "running":
                non_terminal_count += 1
            else:
                terminal_signatures.add((overall, ev.compute_outcome, ev.delivery_outcome))

        if len(terminal_signatures) > 1:
            outcome_conflict = True
            attempt_states[attempt_idx] = ("unknown", "unknown", "unknown", latest_ev)
        elif len(terminal_signatures) == 1:
            overall, comp, deliv = next(iter(terminal_signatures))
            terminal_events = [
                ev for ev in attempt_evs
                if _reduce_attempt_pair(ev.compute_outcome, ev.delivery_outcome) != "running"
            ]
            attempt_dupes += max(0, len(terminal_events) - 1)
            attempt_states[attempt_idx] = (overall, comp, deliv, terminal_events[-1])
        else:
            attempt_dupes += max(0, non_terminal_count - 1)
            attempt_states[attempt_idx] = (
                "running",
                latest_ev.compute_outcome,
                latest_ev.delivery_outcome,
                latest_ev,
            )

    latest_attempt = max(attempt_states)
    overall, comp, deliv, latest_ev = attempt_states[latest_attempt]
    attempt_count = len(attempt_states)
    first_attempt = min(attempt_states)
    first_try_success = overall == "success" and attempt_count == 1 and first_attempt == 1
    retry_success = overall == "success" and not first_try_success
    human_intervention = any(ev.human_intervention for ev in unique_events)

    return {
        "bot_run_id": latest_ev.bot_run_id,
        "overall_outcome": overall,
        "compute_outcome": comp,
        "delivery_outcome": deliv,
        "attempt_count": attempt_count,
        "first_try_success": first_try_success,
        "retry_success": retry_success,
        "human_intervention": human_intervention,
        "duplicate_callbacks_deduped": exact_dupes + attempt_dupes,
        "outcome_conflict": outcome_conflict,
        "last_in_window_event_ts": unique_events[-1].event_ts,
    }


def _dedupe_submissions(
    submissions: Sequence[EntranceSubmission | Mapping[str, Any]],
) -> list[EntranceSubmission]:
    deduped: dict[str, EntranceSubmission] = {}
    req_to_key: dict[str, str] = {}
    for raw in submissions:
        sub = validate_entrance_submission(raw)
        key = sub.submission_id or f"req:{sub.web_request_id}"
        existing = deduped.get(key)
        if existing is not None:
            if (
                existing.web_request_id != sub.web_request_id
                or existing.accepted != sub.accepted
                or existing.submit_ts != sub.submit_ts
            ):
                raise ValueError(f"Conflicting duplicate entrance submission for key {key!r}.")
            continue
        if sub.web_request_id:
            prev_key = req_to_key.get(sub.web_request_id)
            if prev_key is not None and prev_key != key:
                raise ValueError(
                    f"Duplicate web_request_id {sub.web_request_id!r} across submissions {prev_key!r} and {key!r}."
                )
            req_to_key[sub.web_request_id] = key
        deduped[key] = sub
    return list(deduped.values())


def _submission_key(sub: EntranceSubmission) -> str:
    return sub.submission_id or f"req:{sub.web_request_id}"


def _resolve_submission_for_record(
    *,
    submission_id: str,
    web_request_id: str,
    bot_run_id: str,
    by_sub_id: Mapping[str, EntranceSubmission],
    by_req_id: Mapping[str, EntranceSubmission],
    by_run_id: Mapping[str, EntranceSubmission],
) -> tuple[EntranceSubmission | None, str | None]:
    sub_match = by_sub_id.get(submission_id) if submission_id else None
    req_match = by_req_id.get(web_request_id) if web_request_id else None
    run_match = by_run_id.get(bot_run_id) if bot_run_id else None

    if sub_match is not None and req_match is not None:
        if _submission_key(sub_match) != _submission_key(req_match):
            return None, "identifier_conflict"
    if sub_match is not None and web_request_id and sub_match.web_request_id:
        if web_request_id != sub_match.web_request_id:
            return None, "identifier_conflict"
    if req_match is not None and submission_id and req_match.submission_id:
        if submission_id != req_match.submission_id:
            return None, "identifier_conflict"
    if req_match is not None and submission_id and sub_match is None:
        return None, "submission_id_not_found"

    matched = sub_match or req_match or run_match
    if matched is None:
        return None, "missing_entrance_submission"
    if run_match is not None and _submission_key(run_match) != _submission_key(matched):
        return None, "identifier_conflict"
    return matched, None


def summarize_reliability(
    run_events: Sequence[RunEvent | Mapping[str, Any]],
    *,
    submissions: Sequence[EntranceSubmission | Mapping[str, Any]] | None = None,
    adjudications: Sequence[AdjudicationRecord | Mapping[str, Any]] | None = None,
    cutoff_ts: str | None = None,
    require_sitewide: bool = False,
) -> ReliabilityReport:
    """Join submissions, run events, and adjudications into a reliability ledger."""
    if require_sitewide and submissions is None:
        raise ValueError(
            "Site-wide reliability summary requires an entrance submissions log; "
            "omitted entrance log only supports covered-runs-only reporting."
        )

    cutoff_dt: datetime | None = None
    cutoff_iso: str | None = None
    if not _is_missing_scalar(cutoff_ts):
        cutoff_dt, cutoff_iso = _parse_ts(cutoff_ts, field="cutoff_ts")

    validated_events = [validate_run_event(item) for item in run_events]
    validated_adjs = [validate_adjudication_record(item) for item in (adjudications or ())]

    unmatched: list[UnmatchedRecord] = []
    exclusions: dict[str, int] = {
        "post_cutoff_submissions": 0,
        "post_cutoff_run_events": 0,
        "post_cutoff_adjudications": 0,
        "post_cutoff_tasks": 0,
    }

    if submissions is not None:
        entrance_log_present = True
        sitewide_claim_allowed = True
        scope = "sitewide_intake"

        deduped_subs = _dedupe_submissions(submissions)
        accepted_subs: list[EntranceSubmission] = []
        rejected_subs: list[EntranceSubmission] = []
        post_cutoff_subs: list[EntranceSubmission] = []

        for sub in deduped_subs:
            sub_dt, _ = _parse_ts(sub.submit_ts, field="submit_ts")
            if cutoff_dt is not None and sub_dt > cutoff_dt:
                post_cutoff_subs.append(sub)
                exclusions["post_cutoff_submissions"] += 1
            elif sub.accepted:
                accepted_subs.append(sub)
            else:
                rejected_subs.append(sub)

        all_by_sub_id: dict[str, EntranceSubmission] = {
            sub.submission_id: sub for sub in deduped_subs if sub.submission_id
        }
        all_by_req_id: dict[str, EntranceSubmission] = {
            sub.web_request_id: sub for sub in deduped_subs if sub.web_request_id
        }
        accepted_keys = {_submission_key(sub) for sub in accepted_subs}
        rejected_keys = {_submission_key(sub) for sub in rejected_subs}
        post_cutoff_keys = {_submission_key(sub) for sub in post_cutoff_subs}

        events_by_task: dict[str, list[RunEvent]] = {_submission_key(sub): [] for sub in accepted_subs}
        run_id_to_sub: dict[str, EntranceSubmission] = {}

        for ev in validated_events:
            matched_sub, reason = _resolve_submission_for_record(
                submission_id=ev.submission_id,
                web_request_id=ev.web_request_id,
                bot_run_id="",
                by_sub_id=all_by_sub_id,
                by_req_id=all_by_req_id,
                by_run_id={},
            )
            if matched_sub is None:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="run_events",
                        unmatched_reason=reason or "missing_entrance_submission",
                        submission_id=ev.submission_id,
                        web_request_id=ev.web_request_id,
                        bot_run_id=ev.bot_run_id,
                        event_ts=ev.event_ts,
                        detail=f"attempt={ev.attempt_index};compute={ev.compute_outcome};delivery={ev.delivery_outcome}",
                    )
                )
                continue

            key = _submission_key(matched_sub)
            run_id_to_sub.setdefault(ev.bot_run_id, matched_sub)
            if key in rejected_keys:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="run_events",
                        unmatched_reason="run_event_for_rejected_submission",
                        submission_id=ev.submission_id or matched_sub.submission_id,
                        web_request_id=ev.web_request_id or matched_sub.web_request_id,
                        bot_run_id=ev.bot_run_id,
                        event_ts=ev.event_ts,
                        detail="Run event arrived for an entry-rejected submission.",
                    )
                )
                continue
            if key in post_cutoff_keys:
                exclusions["post_cutoff_run_events"] += 1
                continue
            events_by_task[key].append(ev)

        adj_by_task: dict[str, list[AdjudicationRecord]] = {}
        for adj in validated_adjs:
            matched_sub, reason = _resolve_submission_for_record(
                submission_id=adj.submission_id,
                web_request_id=adj.web_request_id,
                bot_run_id=adj.bot_run_id,
                by_sub_id=all_by_sub_id,
                by_req_id=all_by_req_id,
                by_run_id=run_id_to_sub,
            )
            if matched_sub is None:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason=reason or "missing_entrance_submission",
                        submission_id=adj.submission_id,
                        web_request_id=adj.web_request_id,
                        bot_run_id=adj.bot_run_id,
                        event_ts=adj.adjudication_ts or "",
                        detail="Adjudication did not match any accepted submission.",
                    )
                )
                continue
            key = _submission_key(matched_sub)
            if key in rejected_keys:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason="adjudication_for_rejected_submission",
                        submission_id=adj.submission_id or matched_sub.submission_id,
                        web_request_id=adj.web_request_id or matched_sub.web_request_id,
                        bot_run_id=adj.bot_run_id,
                        event_ts=adj.adjudication_ts or "",
                        detail="Adjudication refers to an entry-rejected submission.",
                    )
                )
                continue
            if key in post_cutoff_keys:
                exclusions["post_cutoff_adjudications"] += 1
                continue
            if adj.adjudication_ts is not None and cutoff_dt is not None:
                adj_dt, _ = _parse_ts(adj.adjudication_ts, field="adjudication_ts")
                if adj_dt > cutoff_dt:
                    exclusions["post_cutoff_adjudications"] += 1
                    continue
            if key in accepted_keys:
                adj_by_task.setdefault(key, []).append(adj)

        accepted_sorted = sorted(
            accepted_subs,
            key=lambda sub: (_parse_ts(sub.submit_ts, field="submit_ts")[0], _submission_key(sub)),
        )
        task_records: list[TaskReliabilityRecord] = []
        for sub in accepted_sorted:
            key = _submission_key(sub)
            all_task_events = events_by_task[key]
            if not all_task_events:
                unmatched.append(
                    UnmatchedRecord(
                        side="left",
                        source_table="entrance_submissions",
                        unmatched_reason="no_matching_run_event",
                        submission_id=sub.submission_id,
                        web_request_id=sub.web_request_id,
                        bot_run_id="",
                        event_ts=sub.submit_ts,
                        detail="Accepted entrance submission has no matching run events.",
                    )
                )
            in_window_events = [
                ev for ev in all_task_events
                if cutoff_dt is None or _parse_ts(ev.event_ts, field="event_ts")[0] <= cutoff_dt
            ]
            post_cutoff_ignored = len(all_task_events) - len(in_window_events)
            exclusions["post_cutoff_run_events"] += post_cutoff_ignored

            reduced = _reduce_task_events(in_window_events)
            adjudication_status, dec_adj, dec_inc, adj_conflict = _resolve_task_adjudication(
                adj_by_task.get(key, ())
            )
            if adj_conflict:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason="conflicting_adjudications",
                        submission_id=sub.submission_id,
                        web_request_id=sub.web_request_id,
                        bot_run_id=reduced["bot_run_id"],
                        event_ts="",
                        detail="Conflicting adjudications for task; treated as unadjudicated.",
                    )
                )

            task_records.append(
                TaskReliabilityRecord(
                    task_key=key,
                    submission_id=sub.submission_id,
                    web_request_id=sub.web_request_id,
                    bot_run_id=reduced["bot_run_id"],
                    submit_ts=sub.submit_ts,
                    overall_outcome=reduced["overall_outcome"],
                    compute_outcome=reduced["compute_outcome"],
                    delivery_outcome=reduced["delivery_outcome"],
                    attempt_count=reduced["attempt_count"],
                    first_try_success=reduced["first_try_success"],
                    retry_success=reduced["retry_success"],
                    human_intervention=reduced["human_intervention"],
                    duplicate_callbacks_deduped=reduced["duplicate_callbacks_deduped"],
                    post_cutoff_events_ignored=post_cutoff_ignored,
                    has_in_window_run_event=bool(in_window_events),
                    outcome_conflict=reduced["outcome_conflict"],
                    adjudication_status=adjudication_status,
                    decision_adjudicated=dec_adj,
                    decision_incorrect=dec_inc,
                    last_in_window_event_ts=reduced["last_in_window_event_ts"],
                )
            )

        accepted_count: int | None = len(accepted_subs)
        entry_rejected_count: int | None = len(rejected_subs)
        total_initiated_count: int | None = len(accepted_subs) + len(rejected_subs)
        scope_note = (
            "Site-wide intake log present: accepted and entry-rejected counts reflect full intake."
        )
    else:
        entrance_log_present = False
        sitewide_claim_allowed = False
        scope = "covered_runs_only"

        grouped_events: dict[str, list[RunEvent]] = {}
        sub_to_group: dict[str, str] = {}
        req_to_group: dict[str, str] = {}
        run_to_group: dict[str, str] = {}

        for ev in validated_events:
            if ev.submission_id and ev.web_request_id:
                existing_sub_group = sub_to_group.get(ev.submission_id)
                existing_req_group = req_to_group.get(ev.web_request_id)
                if (
                    existing_sub_group is not None
                    and existing_req_group is not None
                    and existing_sub_group != existing_req_group
                ):
                    unmatched.append(
                        UnmatchedRecord(
                            side="right",
                            source_table="run_events",
                            unmatched_reason="identifier_conflict",
                            submission_id=ev.submission_id,
                            web_request_id=ev.web_request_id,
                            bot_run_id=ev.bot_run_id,
                            event_ts=ev.event_ts,
                            detail="submission_id and web_request_id map to different run groups.",
                        )
                    )
                    continue
            group_key = ev.submission_id or f"req:{ev.web_request_id}"
            grouped_events.setdefault(group_key, []).append(ev)
            if ev.submission_id:
                sub_to_group.setdefault(ev.submission_id, group_key)
            if ev.web_request_id:
                req_to_group.setdefault(ev.web_request_id, group_key)
            run_to_group.setdefault(ev.bot_run_id, group_key)

        in_window_groups: dict[str, tuple[list[RunEvent], int]] = {}
        for group_key, evs in grouped_events.items():
            in_win = [
                ev for ev in evs
                if cutoff_dt is None or _parse_ts(ev.event_ts, field="event_ts")[0] <= cutoff_dt
            ]
            if not in_win:
                exclusions["post_cutoff_tasks"] += 1
                exclusions["post_cutoff_run_events"] += len(evs)
                continue
            post_ignored = len(evs) - len(in_win)
            exclusions["post_cutoff_run_events"] += post_ignored
            in_window_groups[group_key] = (in_win, post_ignored)

        adj_by_group: dict[str, list[AdjudicationRecord]] = {}
        for adj in validated_adjs:
            sub_group = sub_to_group.get(adj.submission_id) if adj.submission_id else None
            req_group = req_to_group.get(adj.web_request_id) if adj.web_request_id else None
            run_group = run_to_group.get(adj.bot_run_id) if adj.bot_run_id else None
            candidates = {g for g in (sub_group, req_group, run_group) if g is not None}
            if len(candidates) > 1:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason="identifier_conflict",
                        submission_id=adj.submission_id,
                        web_request_id=adj.web_request_id,
                        bot_run_id=adj.bot_run_id,
                        event_ts=adj.adjudication_ts or "",
                        detail="Adjudication identifiers resolve to multiple run groups.",
                    )
                )
                continue
            if not candidates:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason="missing_run_event_task",
                        submission_id=adj.submission_id,
                        web_request_id=adj.web_request_id,
                        bot_run_id=adj.bot_run_id,
                        event_ts=adj.adjudication_ts or "",
                        detail="Adjudication did not match any observed run task.",
                    )
                )
                continue
            target_group = next(iter(candidates))
            if target_group not in in_window_groups:
                exclusions["post_cutoff_adjudications"] += 1
                continue
            if adj.adjudication_ts is not None and cutoff_dt is not None:
                adj_dt, _ = _parse_ts(adj.adjudication_ts, field="adjudication_ts")
                if adj_dt > cutoff_dt:
                    exclusions["post_cutoff_adjudications"] += 1
                    continue
            adj_by_group.setdefault(target_group, []).append(adj)

        task_records = []
        for group_key in sorted(in_window_groups):
            in_win, post_ignored = in_window_groups[group_key]
            reduced = _reduce_task_events(in_win)
            sub_ids = [ev.submission_id for ev in in_win if ev.submission_id]
            req_ids = [ev.web_request_id for ev in in_win if ev.web_request_id]
            adjudication_status, dec_adj, dec_inc, adj_conflict = _resolve_task_adjudication(
                adj_by_group.get(group_key, ())
            )
            if adj_conflict:
                unmatched.append(
                    UnmatchedRecord(
                        side="right",
                        source_table="adjudications",
                        unmatched_reason="conflicting_adjudications",
                        submission_id=sub_ids[0] if sub_ids else "",
                        web_request_id=req_ids[0] if req_ids else "",
                        bot_run_id=reduced["bot_run_id"],
                        event_ts="",
                        detail="Conflicting adjudications for task; treated as unadjudicated.",
                    )
                )
            task_records.append(
                TaskReliabilityRecord(
                    task_key=group_key,
                    submission_id=sub_ids[0] if sub_ids else "",
                    web_request_id=req_ids[0] if req_ids else "",
                    bot_run_id=reduced["bot_run_id"],
                    submit_ts="",
                    overall_outcome=reduced["overall_outcome"],
                    compute_outcome=reduced["compute_outcome"],
                    delivery_outcome=reduced["delivery_outcome"],
                    attempt_count=reduced["attempt_count"],
                    first_try_success=reduced["first_try_success"],
                    retry_success=reduced["retry_success"],
                    human_intervention=reduced["human_intervention"],
                    duplicate_callbacks_deduped=reduced["duplicate_callbacks_deduped"],
                    post_cutoff_events_ignored=post_ignored,
                    has_in_window_run_event=True,
                    outcome_conflict=reduced["outcome_conflict"],
                    adjudication_status=adjudication_status,
                    decision_adjudicated=dec_adj,
                    decision_incorrect=dec_inc,
                    last_in_window_event_ts=reduced["last_in_window_event_ts"],
                )
            )

        accepted_count = None
        entry_rejected_count = None
        total_initiated_count = None
        scope_note = (
            "Entrance submission log omitted: metrics cover observed run logs only "
            "(sitewide_claim_allowed=False; site-wide failure rate withheld)."
        )

    covered_task_count = len(task_records)
    success_count = sum(1 for row in task_records if row.overall_outcome == "success")
    first_try_success_count = sum(1 for row in task_records if row.first_try_success)
    retry_success_count = sum(1 for row in task_records if row.retry_success)
    failed_count = sum(1 for row in task_records if row.overall_outcome == "failed")
    compute_failed_count = sum(
        1 for row in task_records if row.overall_outcome == "failed" and row.compute_outcome == "failed"
    )
    delivery_failed_count = sum(
        1
        for row in task_records
        if row.overall_outcome == "failed"
        and row.compute_outcome == "success"
        and row.delivery_outcome == "failed"
    )
    unknown_count = sum(1 for row in task_records if row.overall_outcome == "unknown")
    running_count = sum(1 for row in task_records if row.overall_outcome == "running")
    human_intervention_count = sum(1 for row in task_records if row.human_intervention)
    duplicate_callbacks_deduped = sum(row.duplicate_callbacks_deduped for row in task_records)

    adjudicated_count = sum(1 for row in task_records if row.decision_adjudicated)
    unadjudicated_count = covered_task_count - adjudicated_count
    incorrect_decision_count = sum(
        1 for row in task_records if row.decision_adjudicated and row.decision_incorrect is True
    )

    if adjudicated_count == 0:
        adjudication_rate_status = audit_common.STATUS_UNADJUDICATED
        incorrect_decision_rate: float | None = None
    else:
        adjudication_rate_status = (
            audit_common.STATUS_MEASURED_ZERO
            if incorrect_decision_count == 0
            else audit_common.STATUS_MEASURED
        )
        incorrect_decision_rate = incorrect_decision_count / adjudicated_count

    adjudication_coverage = (
        adjudicated_count / covered_task_count if covered_task_count > 0 else None
    )
    covered_failure_rate = (
        failed_count / covered_task_count if covered_task_count > 0 else None
    )

    if sitewide_claim_allowed:
        assert accepted_count is not None
        assert entry_rejected_count is not None
        assert total_initiated_count is not None
        accepted_failure_rate: float | None = (
            failed_count / accepted_count if accepted_count > 0 else None
        )
        entry_rejection_rate: float | None = (
            entry_rejected_count / total_initiated_count if total_initiated_count > 0 else None
        )
        sitewide_failure_rate: float | None = (
            (entry_rejected_count + failed_count) / total_initiated_count
            if total_initiated_count > 0
            else None
        )
    else:
        accepted_failure_rate = None
        entry_rejection_rate = None
        sitewide_failure_rate = None

    unmatched_left_count = sum(1 for row in unmatched if row.side == "left")
    unmatched_right_count = sum(1 for row in unmatched if row.side == "right")

    summary = ReliabilitySummary(
        scope=scope,
        entrance_log_present=entrance_log_present,
        sitewide_claim_allowed=sitewide_claim_allowed,
        cutoff_ts=cutoff_iso,
        total_initiated_count=total_initiated_count,
        accepted_count=accepted_count,
        entry_rejected_count=entry_rejected_count,
        covered_task_count=covered_task_count,
        success_count=success_count,
        first_try_success_count=first_try_success_count,
        retry_success_count=retry_success_count,
        failed_count=failed_count,
        compute_failed_count=compute_failed_count,
        delivery_failed_count=delivery_failed_count,
        unknown_count=unknown_count,
        running_count=running_count,
        human_intervention_count=human_intervention_count,
        duplicate_callbacks_deduped=duplicate_callbacks_deduped,
        adjudicated_count=adjudicated_count,
        unadjudicated_count=unadjudicated_count,
        incorrect_decision_count=incorrect_decision_count,
        adjudication_rate_status=adjudication_rate_status,
        adjudication_coverage=adjudication_coverage,
        incorrect_decision_rate=incorrect_decision_rate,
        covered_failure_rate=covered_failure_rate,
        accepted_failure_rate=accepted_failure_rate,
        entry_rejection_rate=entry_rejection_rate,
        sitewide_failure_rate=sitewide_failure_rate,
        unmatched_count=len(unmatched),
        unmatched_left_count=unmatched_left_count,
        unmatched_right_count=unmatched_right_count,
        scope_note=scope_note,
    )

    return ReliabilityReport(
        tasks=tuple(task_records),
        summary=summary,
        unmatched=tuple(unmatched),
        exclusions=exclusions,
    )


def _resolve_task_adjudication(
    records: Sequence[AdjudicationRecord],
) -> tuple[str, bool, bool | None, bool]:
    if not records:
        return audit_common.STATUS_UNADJUDICATED, False, None, False
    adjudicated_rows = [row for row in records if row.decision_adjudicated]
    if not adjudicated_rows:
        return audit_common.STATUS_UNADJUDICATED, False, None, False
    outcomes = {row.decision_incorrect for row in adjudicated_rows}
    if len(outcomes) > 1:
        return audit_common.STATUS_UNADJUDICATED, False, None, True
    incorrect = next(iter(outcomes))
    return "adjudicated", True, incorrect, False


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load tabular records from CSV, TSV, JSON, or JSONL."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
            raise ValueError(f"JSON input must be a list of objects: {file_path}")
        return payload
    if suffix in {".jsonl", ".ndjson"}:
        rows: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} in {file_path} must be a JSON object.")
            rows.append(item)
        return rows
    if suffix in {".tsv", ".txt"}:
        delimiter = "\t"
    elif suffix == ".csv":
        delimiter = ","
    else:
        raise ValueError(f"Unsupported reliability input extension {suffix!r} for {file_path}.")

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Input file has no header row: {file_path}")
        return [dict(row) for row in reader]


def report_to_dataframes(report: ReliabilityReport) -> tuple[Any, Any, Any]:
    """Convert a ReliabilityReport into (tasks_df, summary_df, unmatched_df)."""
    import pandas as pd

    task_rows = [asdict(row) for row in report.tasks]
    tasks_df = pd.DataFrame(task_rows, columns=TASK_COLUMNS)

    summary_dict = asdict(report.summary)
    summary_df = pd.DataFrame([summary_dict], columns=SUMMARY_COLUMNS)

    unmatched_rows = [asdict(row) for row in report.unmatched]
    unmatched_df = pd.DataFrame(unmatched_rows, columns=UNMATCHED_COLUMNS)

    return tasks_df, summary_df, unmatched_df


def _write_csv(frame: Any, path: Path) -> str:
    encoded = frame.to_csv(
        index=False,
        float_format="%.15g",
        na_rep="NA",
        lineterminator="\n",
    ).encode("utf-8")
    audit_common._atomic_write_bytes(path, encoded)
    return audit_common.sha256_bytes(encoded)


def write_reliability_outputs(
    report: ReliabilityReport,
    output_dir: Path,
    *,
    source_sha256: Mapping[str, Path | str],
    input_paths: Sequence[Path] = (),
    mode: str = "recompute",
) -> dict[str, Path]:
    """Write isolated TSV/CSV reliability outputs and provenance JSON."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )
    tasks_df, summary_df, unmatched_df = report_to_dataframes(report)

    tasks_tsv_path = isolated_dir / OUTPUT_FILENAMES["tasks_tsv"]
    tasks_csv_path = isolated_dir / OUTPUT_FILENAMES["tasks_csv"]
    summary_tsv_path = isolated_dir / OUTPUT_FILENAMES["summary_tsv"]
    summary_csv_path = isolated_dir / OUTPUT_FILENAMES["summary_csv"]
    unmatched_tsv_path = isolated_dir / OUTPUT_FILENAMES["unmatched_tsv"]
    unmatched_csv_path = isolated_dir / OUTPUT_FILENAMES["unmatched_csv"]
    provenance_path = isolated_dir / OUTPUT_FILENAMES["provenance"]

    outputs_hashes = {
        "tasks_tsv": audit_common.write_tsv(tasks_df, tasks_tsv_path),
        "tasks_csv": _write_csv(tasks_df, tasks_csv_path),
        "summary_tsv": audit_common.write_tsv(summary_df, summary_tsv_path),
        "summary_csv": _write_csv(summary_df, summary_csv_path),
        "unmatched_tsv": audit_common.write_tsv(unmatched_df, unmatched_tsv_path),
        "unmatched_csv": _write_csv(unmatched_df, unmatched_csv_path),
    }

    denominators = {
        "scope": report.summary.scope,
        "sitewide_claim_allowed": report.summary.sitewide_claim_allowed,
        "total_initiated_count": report.summary.total_initiated_count,
        "accepted_count": report.summary.accepted_count,
        "entry_rejected_count": report.summary.entry_rejected_count,
        "covered_task_count": report.summary.covered_task_count,
        "adjudicated_count": report.summary.adjudicated_count,
        "unadjudicated_count": report.summary.unadjudicated_count,
        "incorrect_decision_count": report.summary.incorrect_decision_count,
        "adjudication_rate_status": report.summary.adjudication_rate_status,
        "unmatched_count": report.summary.unmatched_count,
    }

    audit_common.write_provenance(
        provenance_path,
        schema_version=report.schema_version,
        rule_version=report.rule_version,
        mode=mode,
        source_sha256=source_sha256,
        outputs=outputs_hashes,
        denominators=denominators,
        exclusions=report.exclusions,
        extra={
            "cutoff_ts": report.summary.cutoff_ts,
            "entrance_log_present": report.summary.entrance_log_present,
            "scope_note": report.summary.scope_note,
        },
    )

    return {
        "tasks_tsv": tasks_tsv_path,
        "tasks_csv": tasks_csv_path,
        "summary_tsv": summary_tsv_path,
        "summary_csv": summary_csv_path,
        "unmatched_tsv": unmatched_tsv_path,
        "unmatched_csv": unmatched_csv_path,
        "provenance": provenance_path,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser using stdlib only."""
    parser = argparse.ArgumentParser(
        description=(
            "Summarize accepted-task reliability, delivery failures, human interventions, "
            "and adjudication coverage into an isolated output directory."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--run-events",
        type=Path,
        required=True,
        help="Path to run events (.csv, .tsv, .json, or .jsonl).",
    )
    parser.add_argument(
        "--submissions",
        type=Path,
        default=None,
        help=(
            "Optional path to entrance submissions log (.csv, .tsv, .json, or .jsonl). "
            "When omitted, output is restricted to covered_runs_only with sitewide_claim_allowed=False."
        ),
    )
    parser.add_argument(
        "--adjudications",
        type=Path,
        default=None,
        help="Optional path to independent adjudications (.csv, .tsv, .json, or .jsonl).",
    )
    parser.add_argument(
        "--cutoff-ts",
        type=str,
        default=None,
        help="Optional ISO-8601 cutoff timestamp; post-cutoff events never retroactively close tasks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (under local_exports/reliability/<run> or outside the repo).",
    )
    parser.add_argument(
        "--require-sitewide",
        action="store_true",
        help="Fail loudly if --submissions is omitted instead of emitting covered_runs_only.",
    )
    parser.add_argument(
        "--mode",
        choices=("recompute", "audit"),
        default="recompute",
        help="Provenance execution mode label (default: recompute).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.require_sitewide and args.submissions is None:
        parser.error("--require-sitewide cannot be used without --submissions.")

    run_events_path = Path(args.run_events)
    input_paths: list[Path] = [run_events_path]
    source_sha256: dict[str, Path | str] = {"run_events": run_events_path}

    submissions_rows: list[dict[str, Any]] | None = None
    if args.submissions is not None:
        submissions_path = Path(args.submissions)
        input_paths.append(submissions_path)
        source_sha256["entrance_submissions"] = submissions_path
        submissions_rows = load_records(submissions_path)

    adjudication_rows: list[dict[str, Any]] | None = None
    if args.adjudications is not None:
        adjudications_path = Path(args.adjudications)
        input_paths.append(adjudications_path)
        source_sha256["adjudications"] = adjudications_path
        adjudication_rows = load_records(adjudications_path)

    run_event_rows = load_records(run_events_path)
    report = summarize_reliability(
        run_event_rows,
        submissions=submissions_rows,
        adjudications=adjudication_rows,
        cutoff_ts=args.cutoff_ts,
        require_sitewide=args.require_sitewide,
    )
    write_reliability_outputs(
        report,
        args.output_dir,
        source_sha256=source_sha256,
        input_paths=input_paths,
        mode=args.mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
