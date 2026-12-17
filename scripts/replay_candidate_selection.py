"""Deterministic snapshot-based candidate selection replay and audit tool.

Replays candidate filtering, reranking, and manual additions from a frozen
pre-truncation snapshot, validates snapshot SHA-256 digests and step-to-step
candidate counts, and blocks rank back-filling or full selection-rate claims
when inputs are truncated or missing required stages.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common


SCHEMA_VERSION = 1
RULE_VERSION = "candidate-selection-v1"
OUTPUT_TOPIC = "candidate-selection"

SCOPE_FULL_SNAPSHOT = "full_snapshot"
SCOPE_TRUNCATED_ONLY = "truncated_only"
VALID_SCOPE_FLAGS: frozenset[str] = frozenset(
    {SCOPE_FULL_SNAPSHOT, SCOPE_TRUNCATED_ONLY}
)

MODE_AUTO = "auto"
MODE_VERIFIED_REPLAY = "verified_replay"
MODE_UNVERIFIED_HISTORICAL = "unverified_historical"
MODE_FRESH_REPRODUCTION = "fresh_reproduction"
VALID_REPLAY_MODES: frozenset[str] = frozenset(
    {
        MODE_VERIFIED_REPLAY,
        MODE_UNVERIFIED_HISTORICAL,
        MODE_FRESH_REPRODUCTION,
    }
)
VALID_CLI_MODES: frozenset[str] = VALID_REPLAY_MODES | {MODE_AUTO}

ACTION_KEEP = "keep"
ACTION_EXCLUDE = "exclude"
ACTION_RERANK = "rerank"
VALID_FILTER_ACTIONS: frozenset[str] = frozenset(
    {ACTION_KEEP, ACTION_EXCLUDE, ACTION_RERANK}
)


def _require_non_empty_str(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    return value.strip()


def _require_optional_str(value: Any, *, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")
    return value.strip()


def _require_int(
    value: Any,
    *,
    field: str,
    minimum: int | None = None,
    allow_none: bool = False,
) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} cannot be None.")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}.")
    return value


def _require_optional_finite_float(value: Any, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite, got {value!r}.")
    return numeric


@dataclass(frozen=True)
class CandidateSnapshotRow:
    """One row of a pre-truncation or truncated historical candidate snapshot."""

    source_row_index: int
    entity_id: str
    initial_rank: int | None
    score: float | None
    network_evidence: str
    snapshot_sha256: str
    scope_flag: str
    species: str = ""
    study_status: str = ""

    def __post_init__(self) -> None:
        idx = _require_int(self.source_row_index, field="source_row_index", minimum=0)
        entity = _require_non_empty_str(self.entity_id, field="entity_id")
        scope = _require_non_empty_str(self.scope_flag, field="scope_flag")
        if scope not in VALID_SCOPE_FLAGS:
            raise ValueError(
                f"scope_flag must be one of {sorted(VALID_SCOPE_FLAGS)}, got {scope!r}."
            )
        rank = _require_int(
            self.initial_rank, field="initial_rank", minimum=1, allow_none=True
        )
        score = _require_optional_finite_float(self.score, field="score")
        evidence = _require_optional_str(self.network_evidence, field="network_evidence")
        digest = _require_optional_str(self.snapshot_sha256, field="snapshot_sha256")
        if digest:
            digest = audit_common.validate_sha256_hex(digest)
        species = _require_optional_str(self.species, field="species")
        study_status = _require_optional_str(self.study_status, field="study_status")

        object.__setattr__(self, "source_row_index", idx)
        object.__setattr__(self, "entity_id", entity)
        object.__setattr__(self, "initial_rank", rank)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "network_evidence", evidence)
        object.__setattr__(self, "snapshot_sha256", digest)
        object.__setattr__(self, "scope_flag", scope)
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "study_status", study_status)


@dataclass(frozen=True)
class FilterEvent:
    """One deterministic selection, exclusion, or reranking step event."""

    step_seq: int
    entity_id: str
    action: str
    reason: str
    stage: str = ""
    new_rank: int | None = None
    new_score: float | None = None
    expected_remaining_count: int | None = None

    def __post_init__(self) -> None:
        step = _require_int(self.step_seq, field="step_seq", minimum=1)
        entity = _require_non_empty_str(self.entity_id, field="entity_id")
        action = _require_non_empty_str(self.action, field="action").lower()
        if action not in VALID_FILTER_ACTIONS:
            raise ValueError(
                f"action must be one of {sorted(VALID_FILTER_ACTIONS)}, got {action!r}."
            )
        reason = _require_non_empty_str(self.reason, field="reason")
        stage = _require_optional_str(self.stage, field="stage")
        new_rank = _require_int(
            self.new_rank, field="new_rank", minimum=1, allow_none=True
        )
        new_score = _require_optional_finite_float(self.new_score, field="new_score")
        expected_remaining = _require_int(
            self.expected_remaining_count,
            field="expected_remaining_count",
            minimum=0,
            allow_none=True,
        )

        object.__setattr__(self, "step_seq", step)
        object.__setattr__(self, "entity_id", entity)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "new_rank", new_rank)
        object.__setattr__(self, "new_score", new_score)
        object.__setattr__(self, "expected_remaining_count", expected_remaining)


@dataclass(frozen=True)
class ManualAddition:
    """Explicit manual candidate addition or reinstatement record."""

    entity_id: str
    reason: str
    step_seq: int | None = None
    target_rank: int | None = None
    score: float | None = None
    network_evidence: str = ""
    source_ref: str = ""

    def __post_init__(self) -> None:
        entity = _require_non_empty_str(self.entity_id, field="entity_id")
        reason = _require_non_empty_str(self.reason, field="reason")
        step = _require_int(self.step_seq, field="step_seq", minimum=1, allow_none=True)
        target_rank = _require_int(
            self.target_rank, field="target_rank", minimum=1, allow_none=True
        )
        score = _require_optional_finite_float(self.score, field="score")
        evidence = _require_optional_str(self.network_evidence, field="network_evidence")
        source_ref = _require_optional_str(self.source_ref, field="source_ref")

        object.__setattr__(self, "entity_id", entity)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "step_seq", step)
        object.__setattr__(self, "target_rank", target_rank)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "network_evidence", evidence)
        object.__setattr__(self, "source_ref", source_ref)


@dataclass(frozen=True)
class CandidateSnapshot:
    """Complete schema container for snapshot-based candidate selection replay."""

    snapshot_id: str
    scope_flag: str
    candidates: tuple[CandidateSnapshotRow, ...]
    filter_events: tuple[FilterEvent, ...] = ()
    manual_additions: tuple[ManualAddition, ...] = ()
    snapshot_sha256: str | None = None
    pre_truncation_total: int | None = None
    expected_stages: tuple[str, ...] = ()
    step_expected_counts: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        snapshot_id = _require_non_empty_str(self.snapshot_id, field="snapshot_id")
        scope = _require_non_empty_str(self.scope_flag, field="scope_flag")
        if scope not in VALID_SCOPE_FLAGS:
            raise ValueError(
                f"scope_flag must be one of {sorted(VALID_SCOPE_FLAGS)}, got {scope!r}."
            )
        candidates = tuple(self.candidates)
        if not candidates:
            raise ValueError("candidates cannot be empty.")
        for row in candidates:
            if not isinstance(row, CandidateSnapshotRow):
                raise TypeError("candidates must contain CandidateSnapshotRow instances.")

        events = tuple(self.filter_events)
        for event in events:
            if not isinstance(event, FilterEvent):
                raise TypeError("filter_events must contain FilterEvent instances.")

        additions = tuple(self.manual_additions)
        for addition in additions:
            if not isinstance(addition, ManualAddition):
                raise TypeError("manual_additions must contain ManualAddition instances.")

        digest: str | None
        if self.snapshot_sha256 is None or not str(self.snapshot_sha256).strip():
            digest = None
        else:
            digest = audit_common.validate_sha256_hex(str(self.snapshot_sha256).strip())

        pre_total = _require_int(
            self.pre_truncation_total,
            field="pre_truncation_total",
            minimum=1,
            allow_none=True,
        )
        stages = tuple(
            _require_non_empty_str(stage, field="expected_stages")
            for stage in self.expected_stages
        )
        step_counts: dict[int, int] | None = None
        if self.step_expected_counts is not None:
            step_counts = {}
            for raw_step, raw_count in self.step_expected_counts.items():
                step = _require_int(raw_step, field="step_expected_counts key", minimum=1)
                count = _require_int(
                    raw_count, field="step_expected_counts value", minimum=0
                )
                assert step is not None and count is not None
                step_counts[step] = count

        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "scope_flag", scope)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "filter_events", events)
        object.__setattr__(self, "manual_additions", additions)
        object.__setattr__(self, "snapshot_sha256", digest)
        object.__setattr__(self, "pre_truncation_total", pre_total)
        object.__setattr__(self, "expected_stages", stages)
        object.__setattr__(self, "step_expected_counts", step_counts)


def compute_candidate_table_sha256(
    candidates: Sequence[CandidateSnapshotRow],
) -> str:
    """Compute a deterministic canonical SHA-256 digest of snapshot rows."""
    ordered = sorted(candidates, key=lambda row: (row.source_row_index, row.entity_id))
    payload = [
        {
            "source_row_index": row.source_row_index,
            "entity_id": row.entity_id,
            "initial_rank": row.initial_rank,
            "score": row.score,
            "network_evidence": row.network_evidence,
            "scope_flag": row.scope_flag,
        }
        for row in ordered
    ]
    return audit_common.canonical_json_digest(payload)


def validate_candidate_snapshot(snapshot: CandidateSnapshot) -> list[dict[str, Any]]:
    """Validate structural invariants on a CandidateSnapshot without I/O.

    Raises ValueError on structurally invalid duplicate keys, and returns a list
    of audit anomalies for provenance, completeness, or digest issues.
    """
    if not isinstance(snapshot, CandidateSnapshot):
        raise TypeError("snapshot must be a CandidateSnapshot instance.")

    seen_rows: set[int] = set()
    seen_entities: set[str] = set()
    for row in snapshot.candidates:
        if row.source_row_index in seen_rows:
            raise ValueError(
                f"Duplicate source_row_index in candidate snapshot: {row.source_row_index}"
            )
        seen_rows.add(row.source_row_index)
        if row.entity_id in seen_entities:
            raise ValueError(
                f"Duplicate entity_id in candidate snapshot: {row.entity_id!r}"
            )
        seen_entities.add(row.entity_id)

    seen_manual: set[str] = set()
    for addition in snapshot.manual_additions:
        if addition.entity_id in seen_manual:
            raise ValueError(
                f"Duplicate manual_addition entity_id: {addition.entity_id!r}"
            )
        seen_manual.add(addition.entity_id)

    anomalies: list[dict[str, Any]] = []

    row_scopes = {row.scope_flag for row in snapshot.candidates}
    if row_scopes != {snapshot.scope_flag}:
        anomalies.append(
            {
                "anomaly_type": "scope_flag_conflict",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": (
                    f"Row scope flags {sorted(row_scopes)} conflict with snapshot "
                    f"scope_flag {snapshot.scope_flag!r}."
                ),
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )

    row_digests = {row.snapshot_sha256 for row in snapshot.candidates if row.snapshot_sha256}
    if len(row_digests) > 1:
        anomalies.append(
            {
                "anomaly_type": "snapshot_digest_conflict",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": "Candidate rows contain conflicting snapshot_sha256 values.",
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )
    elif snapshot.snapshot_sha256 and row_digests and snapshot.snapshot_sha256 not in row_digests:
        anomalies.append(
            {
                "anomaly_type": "snapshot_digest_mismatch",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": "Expected snapshot_sha256 does not match candidate row snapshot_sha256.",
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )
    elif not row_digests and not snapshot.snapshot_sha256:
        anomalies.append(
            {
                "anomaly_type": "missing_snapshot_digest",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": "Snapshot lacks a verified snapshot_sha256 digest.",
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )

    if snapshot.scope_flag == SCOPE_TRUNCATED_ONLY:
        anomalies.append(
            {
                "anomaly_type": "truncated_snapshot",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": (
                    "Input is marked truncated_only; full selection rate and "
                    "pre-truncation rank inference are blocked."
                ),
                "status": audit_common.STATUS_TRUNCATED,
            }
        )
        anomalies.append(
            {
                "anomaly_type": "missing_pre_truncation_denominator",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": "Pre-truncation denominator is absent on truncated_only input.",
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )
    else:
        missing_rank_rows = [
            row.entity_id for row in snapshot.candidates if row.initial_rank is None
        ]
        if missing_rank_rows:
            anomalies.append(
                {
                    "anomaly_type": "missing_initial_rank",
                    "severity": "error",
                    "entity_id": ",".join(missing_rank_rows[:5]),
                    "step_seq": None,
                    "details": (
                        f"{len(missing_rank_rows)} candidate(s) in full_snapshot lack "
                        "initial_rank; rank back-filling is refused."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )
        else:
            ranks = [row.initial_rank for row in snapshot.candidates if row.initial_rank is not None]
            if len(set(ranks)) != len(ranks):
                anomalies.append(
                    {
                        "anomaly_type": "duplicate_initial_rank",
                        "severity": "error",
                        "entity_id": "",
                        "step_seq": None,
                        "details": "Full snapshot contains duplicate initial_rank values.",
                        "status": audit_common.STATUS_UNVERIFIED,
                    }
                )
            elif sorted(ranks) != list(range(1, len(snapshot.candidates) + 1)):
                anomalies.append(
                    {
                        "anomaly_type": "non_contiguous_initial_ranks",
                        "severity": "error",
                        "entity_id": "",
                        "step_seq": None,
                        "details": (
                            "Full snapshot initial_rank values are not contiguous 1..N; "
                            "partial truncation suspected."
                        ),
                        "status": audit_common.STATUS_UNVERIFIED,
                    }
                )
        if (
            snapshot.pre_truncation_total is not None
            and snapshot.pre_truncation_total != len(snapshot.candidates)
        ):
            anomalies.append(
                {
                    "anomaly_type": "pre_truncation_count_mismatch",
                    "severity": "error",
                    "entity_id": "",
                    "step_seq": None,
                    "details": (
                        f"Expected pre_truncation_total={snapshot.pre_truncation_total} "
                        f"does not match snapshot row count {len(snapshot.candidates)}."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )

    seen_step_entity: set[tuple[int, str]] = set()
    for event in snapshot.filter_events:
        key = (event.step_seq, event.entity_id)
        if key in seen_step_entity:
            anomalies.append(
                {
                    "anomaly_type": "duplicate_step_event",
                    "severity": "error",
                    "entity_id": event.entity_id,
                    "step_seq": event.step_seq,
                    "details": (
                        f"Multiple filter events share (step_seq={event.step_seq}, "
                        f"entity_id={event.entity_id!r})."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )
        seen_step_entity.add(key)

    if snapshot.filter_events:
        unique_steps = sorted({event.step_seq for event in snapshot.filter_events})
        if unique_steps[0] != 1:
            anomalies.append(
                {
                    "anomaly_type": "missing_stage",
                    "severity": "error",
                    "entity_id": "",
                    "step_seq": 1,
                    "details": f"Filter event step_seq starts at {unique_steps[0]}, expected 1.",
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )
        for prev_step, next_step in zip(unique_steps, unique_steps[1:]):
            if next_step != prev_step + 1:
                anomalies.append(
                    {
                        "anomaly_type": "missing_stage",
                        "severity": "error",
                        "entity_id": "",
                        "step_seq": prev_step + 1,
                        "details": (
                            f"Missing intermediate step_seq between {prev_step} and {next_step}."
                        ),
                        "status": audit_common.STATUS_UNVERIFIED,
                    }
                )
    elif snapshot.expected_stages:
        anomalies.append(
            {
                "anomaly_type": "missing_stage",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": "No filter events supplied while expected stages are declared.",
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )

    if snapshot.expected_stages:
        observed_stages = {event.stage for event in snapshot.filter_events if event.stage}
        for missing_stage in snapshot.expected_stages:
            if missing_stage not in observed_stages:
                anomalies.append(
                    {
                        "anomaly_type": "missing_stage",
                        "severity": "error",
                        "entity_id": "",
                        "step_seq": None,
                        "details": f"Expected stage {missing_stage!r} is missing from filter events.",
                        "status": audit_common.STATUS_UNVERIFIED,
                    }
                )

    return anomalies


@dataclass(frozen=True)
class CandidateReplayResult:
    """In-memory deterministic output of candidate selection replay."""

    snapshot_id: str
    mode: str
    replay_status: str
    scope_flag: str
    snapshot_sha256: str
    computed_table_sha256: str
    summary: dict[str, Any]
    rank_transitions: list[dict[str, Any]]
    added_items: list[dict[str, Any]]
    eliminated_items: list[dict[str, Any]]
    step_counts: list[dict[str, Any]]
    unmatched_records: list[dict[str, Any]]
    anomalies: list[dict[str, Any]]


def _place_ranked_items(
    active_ids: list[str],
    *,
    explicit_targets: dict[str, int],
    fallback_sort_key: Any,
) -> list[str]:
    """Place explicitly ranked items into deterministic 1-based slots."""
    total = len(active_ids)
    slots: list[str | None] = [None] * total

    explicit_items = sorted(
        [eid for eid in active_ids if eid in explicit_targets],
        key=lambda eid: (explicit_targets[eid], fallback_sort_key(eid)),
    )
    for eid in explicit_items:
        desired_idx = min(max(explicit_targets[eid] - 1, 0), total - 1)
        pos = desired_idx
        while pos < total and slots[pos] is not None:
            pos += 1
        if pos >= total:
            pos = desired_idx - 1
            while pos >= 0 and slots[pos] is not None:
                pos -= 1
        slots[pos] = eid

    remaining = sorted(
        [eid for eid in active_ids if eid not in explicit_targets],
        key=fallback_sort_key,
    )
    rem_iter = iter(remaining)
    for idx in range(total):
        if slots[idx] is None:
            slots[idx] = next(rem_iter)
    return [eid for eid in slots if eid is not None]


def replay_candidate_selection(
    snapshot: CandidateSnapshot,
    *,
    mode: str = MODE_AUTO,
    expected_content_sha256: str | None = None,
) -> CandidateReplayResult:
    """Replay candidate selection deterministically from a validated snapshot."""
    if mode not in VALID_CLI_MODES:
        raise ValueError(f"Unsupported replay mode: {mode!r}")
    if expected_content_sha256 is not None:
        expected_content_sha256 = audit_common.validate_sha256_hex(expected_content_sha256)

    anomalies = validate_candidate_snapshot(snapshot)
    computed_table_sha256 = compute_candidate_table_sha256(snapshot.candidates)

    if (
        expected_content_sha256 is not None
        and computed_table_sha256 != expected_content_sha256
    ):
        anomalies.append(
            {
                "anomaly_type": "content_digest_mismatch",
                "severity": "error",
                "entity_id": "",
                "step_seq": None,
                "details": (
                    "Computed canonical snapshot table SHA-256 differs from "
                    "expected_content_sha256."
                ),
                "status": audit_common.STATUS_UNVERIFIED,
            }
        )

    row_digests = sorted(
        {row.snapshot_sha256 for row in snapshot.candidates if row.snapshot_sha256}
    )
    resolved_snapshot_sha256 = (
        snapshot.snapshot_sha256
        if snapshot.snapshot_sha256 is not None
        else (row_digests[0] if len(row_digests) == 1 else "")
    )

    state_by_entity: dict[str, dict[str, Any]] = {}
    ordered_initial_rows = sorted(
        snapshot.candidates,
        key=lambda row: (
            row.initial_rank if row.initial_rank is not None else sys.maxsize,
            row.source_row_index,
            row.entity_id,
        ),
    )
    for row in ordered_initial_rows:
        state_by_entity[row.entity_id] = {
            "entity_id": row.entity_id,
            "origin": "snapshot",
            "source_row_index": row.source_row_index,
            "initial_rank": row.initial_rank,
            "current_rank": row.initial_rank,
            "initial_score": row.score,
            "current_score": row.score,
            "network_evidence": row.network_evidence,
            "active": True,
            "exclusion_step": None,
            "exclusion_reason": "",
            "reinstated_by_manual_addition": False,
            "rationale_trail": [],
            "species": row.species,
            "study_status": row.study_status,
        }

    sorted_events = sorted(
        snapshot.filter_events,
        key=lambda ev: (ev.step_seq, ev.entity_id, ev.action, ev.reason),
    )
    sorted_additions = sorted(
        snapshot.manual_additions,
        key=lambda add: (
            add.step_seq if add.step_seq is not None else sys.maxsize,
            add.entity_id,
            add.reason,
        ),
    )

    events_by_step: dict[int, list[FilterEvent]] = {}
    for event in sorted_events:
        events_by_step.setdefault(event.step_seq, []).append(event)

    additions_by_step: dict[int, list[ManualAddition]] = {}
    post_filter_additions: list[ManualAddition] = []
    for addition in sorted_additions:
        if addition.step_seq is not None:
            additions_by_step.setdefault(addition.step_seq, []).append(addition)
        else:
            post_filter_additions.append(addition)

    all_steps = sorted(set(events_by_step) | set(additions_by_step))
    unmatched_records: list[dict[str, Any]] = []
    eliminated_by_entity: dict[str, dict[str, Any]] = {}
    added_items: list[dict[str, Any]] = []
    step_counts: list[dict[str, Any]] = []

    def _apply_addition(addition: ManualAddition, step_label: int | None) -> None:
        existing = state_by_entity.get(addition.entity_id)
        if existing is None:
            state_by_entity[addition.entity_id] = {
                "entity_id": addition.entity_id,
                "origin": "manual_addition",
                "source_row_index": None,
                "initial_rank": None,
                "current_rank": None,
                "initial_score": addition.score,
                "current_score": addition.score,
                "network_evidence": addition.network_evidence,
                "active": True,
                "exclusion_step": None,
                "exclusion_reason": "",
                "reinstated_by_manual_addition": False,
                "rationale_trail": [f"manual_add: {addition.reason}"],
                "target_rank": addition.target_rank,
                "species": "",
                "study_status": "",
            }
            added_items.append(
                {
                    "entity_id": addition.entity_id,
                    "addition_type": "new_manual_addition",
                    "step_seq": step_label,
                    "target_rank": addition.target_rank,
                    "final_rank": None,
                    "score": addition.score,
                    "network_evidence": addition.network_evidence,
                    "reason": addition.reason,
                    "source_ref": addition.source_ref,
                }
            )
            return

        if existing["active"]:
            existing["rationale_trail"].append(f"manual_note: {addition.reason}")
            anomalies.append(
                {
                    "anomaly_type": "redundant_manual_addition",
                    "severity": "warning",
                    "entity_id": addition.entity_id,
                    "step_seq": step_label,
                    "details": (
                        f"Manual addition targets already-active candidate {addition.entity_id!r}."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )
            added_items.append(
                {
                    "entity_id": addition.entity_id,
                    "addition_type": "already_active",
                    "step_seq": step_label,
                    "target_rank": addition.target_rank,
                    "final_rank": None,
                    "score": addition.score if addition.score is not None else existing["current_score"],
                    "network_evidence": addition.network_evidence or existing["network_evidence"],
                    "reason": addition.reason,
                    "source_ref": addition.source_ref,
                }
            )
            return

        existing["active"] = True
        existing["origin"] = "snapshot_manually_reinstated"
        existing["reinstated_by_manual_addition"] = True
        if addition.score is not None:
            existing["current_score"] = addition.score
        if addition.network_evidence:
            existing["network_evidence"] = addition.network_evidence
        if addition.target_rank is not None:
            existing["target_rank"] = addition.target_rank
        existing["rationale_trail"].append(f"manual_reinstate: {addition.reason}")
        if addition.entity_id in eliminated_by_entity:
            eliminated_by_entity[addition.entity_id]["reinstated_by_manual_addition"] = True
        added_items.append(
            {
                "entity_id": addition.entity_id,
                "addition_type": "reinstated_excluded",
                "step_seq": step_label,
                "target_rank": addition.target_rank,
                "final_rank": None,
                "score": existing["current_score"],
                "network_evidence": existing["network_evidence"],
                "reason": addition.reason,
                "source_ref": addition.source_ref,
            }
        )

    for step_seq in all_steps:
        step_events = events_by_step.get(step_seq, [])
        step_additions = additions_by_step.get(step_seq, [])
        active_before = sum(1 for item in state_by_entity.values() if item["active"])
        excluded_in_step = 0
        reranked_in_step = 0
        kept_in_step = 0
        unmatched_in_step = 0
        explicit_targets: dict[str, int] = {}
        score_updated_in_step = False
        declared_counts: set[int] = set()
        step_stages = sorted({ev.stage for ev in step_events if ev.stage})

        if snapshot.step_expected_counts and step_seq in snapshot.step_expected_counts:
            declared_counts.add(snapshot.step_expected_counts[step_seq])

        for event in step_events:
            if event.expected_remaining_count is not None:
                declared_counts.add(event.expected_remaining_count)

            item = state_by_entity.get(event.entity_id)
            if item is None:
                unmatched_in_step += 1
                unmatched_records.append(
                    {
                        "record_type": "filter_event",
                        "step_seq": step_seq,
                        "entity_id": event.entity_id,
                        "action": event.action,
                        "reason": event.reason,
                        "status": audit_common.STATUS_UNMATCHED,
                    }
                )
                continue

            if event.action == ACTION_EXCLUDE:
                if not item["active"]:
                    anomalies.append(
                        {
                            "anomaly_type": "already_excluded",
                            "severity": "warning",
                            "entity_id": event.entity_id,
                            "step_seq": step_seq,
                            "details": (
                                f"Candidate {event.entity_id!r} excluded again at step {step_seq}."
                            ),
                            "status": audit_common.STATUS_UNVERIFIED,
                        }
                    )
                    item["rationale_trail"].append(
                        f"step {step_seq} exclude(repeat): {event.reason}"
                    )
                else:
                    item["active"] = False
                    item["current_rank"] = None
                    item["exclusion_step"] = step_seq
                    item["exclusion_reason"] = event.reason
                    item["rationale_trail"].append(
                        f"step {step_seq} exclude: {event.reason}"
                    )
                    excluded_in_step += 1
                    eliminated_by_entity[event.entity_id] = {
                        "entity_id": event.entity_id,
                        "source_row_index": item["source_row_index"],
                        "initial_rank": item["initial_rank"],
                        "initial_score": item["initial_score"],
                        "exclusion_step": step_seq,
                        "exclusion_reason": event.reason,
                        "network_evidence": item["network_evidence"],
                        "reinstated_by_manual_addition": False,
                    }
            elif event.action == ACTION_KEEP:
                if not item["active"]:
                    anomalies.append(
                        {
                            "anomaly_type": "keep_after_exclude",
                            "severity": "error",
                            "entity_id": event.entity_id,
                            "step_seq": step_seq,
                            "details": (
                                f"Excluded candidate {event.entity_id!r} cannot be kept at step {step_seq}."
                            ),
                            "status": audit_common.STATUS_UNVERIFIED,
                        }
                    )
                else:
                    item["rationale_trail"].append(f"step {step_seq} keep: {event.reason}")
                    kept_in_step += 1
            elif event.action == ACTION_RERANK:
                if not item["active"]:
                    anomalies.append(
                        {
                            "anomaly_type": "rerank_after_exclude",
                            "severity": "error",
                            "entity_id": event.entity_id,
                            "step_seq": step_seq,
                            "details": (
                                f"Excluded candidate {event.entity_id!r} cannot be reranked at step {step_seq}."
                            ),
                            "status": audit_common.STATUS_UNVERIFIED,
                        }
                    )
                else:
                    if event.new_rank is not None:
                        explicit_targets[event.entity_id] = event.new_rank
                    if event.new_score is not None:
                        item["current_score"] = event.new_score
                        score_updated_in_step = True
                    item["rationale_trail"].append(
                        f"step {step_seq} rerank: {event.reason}"
                    )
                    reranked_in_step += 1

        for addition in step_additions:
            _apply_addition(addition, step_seq)
            added_item = state_by_entity[addition.entity_id]
            if addition.target_rank is not None and added_item["active"]:
                explicit_targets[addition.entity_id] = addition.target_rank

        active_ids = [eid for eid, item in state_by_entity.items() if item["active"]]
        if snapshot.scope_flag == SCOPE_FULL_SNAPSHOT and all(
            item["initial_rank"] is not None or item["origin"] == "manual_addition"
            for item in (state_by_entity[eid] for eid in active_ids)
        ):
            def _step_sort_key(eid: str) -> tuple[Any, ...]:
                item = state_by_entity[eid]
                if score_updated_in_step:
                    score_val = item["current_score"]
                    return (
                        -(score_val if score_val is not None else -math.inf),
                        item["current_rank"] if item["current_rank"] is not None else sys.maxsize,
                        item["initial_rank"] if item["initial_rank"] is not None else sys.maxsize,
                        eid,
                    )
                return (
                    item["current_rank"] if item["current_rank"] is not None else sys.maxsize,
                    item["initial_rank"] if item["initial_rank"] is not None else sys.maxsize,
                    eid,
                )

            ordered_active = _place_ranked_items(
                active_ids,
                explicit_targets=explicit_targets,
                fallback_sort_key=_step_sort_key,
            )
            for pos, eid in enumerate(ordered_active, start=1):
                state_by_entity[eid]["current_rank"] = pos

        active_after = len(active_ids)
        expected_count: int | None = None
        count_verified = True
        if len(declared_counts) > 1:
            count_verified = False
            anomalies.append(
                {
                    "anomaly_type": "step_count_conflict",
                    "severity": "error",
                    "entity_id": "",
                    "step_seq": step_seq,
                    "details": (
                        f"Conflicting expected counts {sorted(declared_counts)} at step {step_seq}."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )
        elif len(declared_counts) == 1:
            expected_count = next(iter(declared_counts))
            if active_after != expected_count:
                count_verified = False
                anomalies.append(
                    {
                        "anomaly_type": "step_count_mismatch",
                        "severity": "error",
                        "entity_id": "",
                        "step_seq": step_seq,
                        "details": (
                            f"Step {step_seq} active candidate count {active_after} "
                            f"!= expected {expected_count}."
                        ),
                        "status": audit_common.STATUS_UNVERIFIED,
                    }
                )

        step_counts.append(
            {
                "step_seq": step_seq,
                "stages": ",".join(step_stages),
                "events_processed": len(step_events),
                "active_before": active_before,
                "excluded_in_step": excluded_in_step,
                "reranked_in_step": reranked_in_step,
                "kept_in_step": kept_in_step,
                "unmatched_in_step": unmatched_in_step,
                "active_after": active_after,
                "expected_count": expected_count,
                "count_verified": count_verified,
            }
        )

    for addition in post_filter_additions:
        _apply_addition(addition, None)

    has_blocking_anomaly = any(a["severity"] == "error" for a in anomalies)
    can_compute_verified_ranks = (
        snapshot.scope_flag == SCOPE_FULL_SNAPSHOT
        and not has_blocking_anomaly
        and mode != MODE_UNVERIFIED_HISTORICAL
    )

    if post_filter_additions and can_compute_verified_ranks:
        active_ids = [eid for eid, item in state_by_entity.items() if item["active"]]
        post_targets = {
            eid: state_by_entity[eid]["target_rank"]
            for eid in active_ids
            if state_by_entity[eid].get("target_rank") is not None
        }

        def _final_sort_key(eid: str) -> tuple[Any, ...]:
            item = state_by_entity[eid]
            is_manual_only = 1 if item["origin"] == "manual_addition" else 0
            return (
                is_manual_only,
                item["current_rank"] if item["current_rank"] is not None else sys.maxsize,
                -(item["current_score"] if item["current_score"] is not None else -math.inf),
                eid,
            )

        ordered_final = _place_ranked_items(
            active_ids,
            explicit_targets=post_targets,
            fallback_sort_key=_final_sort_key,
        )
        for pos, eid in enumerate(ordered_final, start=1):
            state_by_entity[eid]["current_rank"] = pos

    if can_compute_verified_ranks:
        replay_status = audit_common.STATUS_VERIFIED
        if mode == MODE_FRESH_REPRODUCTION:
            resolved_mode = MODE_FRESH_REPRODUCTION
        else:
            resolved_mode = MODE_VERIFIED_REPLAY
    else:
        replay_status = audit_common.STATUS_UNVERIFIED
        resolved_mode = MODE_UNVERIFIED_HISTORICAL
        if mode in (MODE_VERIFIED_REPLAY, MODE_FRESH_REPRODUCTION):
            anomalies.append(
                {
                    "anomaly_type": "mode_downgraded_unverified",
                    "severity": "error",
                    "entity_id": "",
                    "step_seq": None,
                    "details": (
                        f"Requested mode {mode!r} cannot verify due to snapshot/stage/digest errors; "
                        "downgraded to unverified_historical."
                    ),
                    "status": audit_common.STATUS_UNVERIFIED,
                }
            )

    item_status = (
        audit_common.STATUS_VERIFIED
        if replay_status == audit_common.STATUS_VERIFIED
        else (
            audit_common.STATUS_TRUNCATED
            if snapshot.scope_flag == SCOPE_TRUNCATED_ONLY
            else audit_common.STATUS_UNVERIFIED
        )
    )
    for anomaly in anomalies:
        if "status" not in anomaly:
            anomaly["status"] = item_status

    final_rank_by_entity = {
        eid: (
            item["current_rank"]
            if (can_compute_verified_ranks and item["active"])
            else None
        )
        for eid, item in state_by_entity.items()
    }
    for added in added_items:
        added["final_rank"] = final_rank_by_entity.get(added["entity_id"])
        added["status"] = item_status

    eliminated_items: list[dict[str, Any]] = []
    for eid in sorted(
        eliminated_by_entity,
        key=lambda k: (
            eliminated_by_entity[k]["exclusion_step"],
            eliminated_by_entity[k]["source_row_index"]
            if eliminated_by_entity[k]["source_row_index"] is not None
            else sys.maxsize,
            k,
        ),
    ):
        rec = dict(eliminated_by_entity[eid])
        rec["status"] = item_status
        eliminated_items.append(rec)

    rank_transitions: list[dict[str, Any]] = []
    sorted_entities = sorted(
        state_by_entity.values(),
        key=lambda item: (
            0 if item["active"] else 1,
            final_rank_by_entity[item["entity_id"]]
            if final_rank_by_entity[item["entity_id"]] is not None
            else sys.maxsize,
            item["initial_rank"] if item["initial_rank"] is not None else sys.maxsize,
            item["source_row_index"] if item["source_row_index"] is not None else sys.maxsize,
            item["entity_id"],
        ),
    )
    for item in sorted_entities:
        eid = item["entity_id"]
        final_rank = final_rank_by_entity[eid]
        initial_rank = item["initial_rank"]
        if (
            can_compute_verified_ranks
            and initial_rank is not None
            and final_rank is not None
        ):
            rank_delta: int | None = final_rank - initial_rank
        else:
            rank_delta = None

        if not item["active"]:
            final_state = "eliminated"
        elif item["origin"] == "manual_addition":
            final_state = "manually_added"
        else:
            final_state = "selected"

        rank_transitions.append(
            {
                "entity_id": eid,
                "origin": item["origin"],
                "source_row_index": item["source_row_index"],
                "initial_rank": initial_rank,
                "final_rank": final_rank,
                "rank_delta": rank_delta,
                "initial_score": item["initial_score"],
                "final_score": item["current_score"],
                "network_evidence": item["network_evidence"],
                "final_state": final_state,
                "status": item_status,
                "decision_rationale": "; ".join(item["rationale_trail"]),
                "species": item["species"],
                "study_status": item["study_status"],
            }
        )

    snapshot_retained_count = sum(
        1
        for item in state_by_entity.values()
        if item["active"] and item["origin"] != "manual_addition"
    )
    manual_additions_count = sum(
        1
        for item in state_by_entity.values()
        if item["active"] and item["origin"] in {"manual_addition", "snapshot_manually_reinstated"}
    )
    final_selected_count = sum(1 for item in state_by_entity.values() if item["active"])
    eliminated_count = sum(1 for item in state_by_entity.values() if not item["active"])

    if can_compute_verified_ranks:
        pre_truncation_denominator: int | None = len(snapshot.candidates)
        full_selection_rate: float | None = (
            snapshot_retained_count / pre_truncation_denominator
        )
    else:
        pre_truncation_denominator = None
        full_selection_rate = None

    summary = {
        "snapshot_id": snapshot.snapshot_id,
        "mode": resolved_mode,
        "replay_status": replay_status,
        "scope_flag": snapshot.scope_flag,
        "snapshot_sha256": resolved_snapshot_sha256,
        "computed_table_sha256": computed_table_sha256,
        "pre_truncation_denominator": pre_truncation_denominator,
        "snapshot_retained_count": snapshot_retained_count,
        "eliminated_count": eliminated_count,
        "manual_additions_count": manual_additions_count,
        "final_selected_count": final_selected_count,
        "full_selection_rate": full_selection_rate,
        "unmatched_count": len(unmatched_records),
        "anomaly_count": len(anomalies),
        "rule_version": RULE_VERSION,
    }

    return CandidateReplayResult(
        snapshot_id=snapshot.snapshot_id,
        mode=resolved_mode,
        replay_status=replay_status,
        scope_flag=snapshot.scope_flag,
        snapshot_sha256=resolved_snapshot_sha256,
        computed_table_sha256=computed_table_sha256,
        summary=summary,
        rank_transitions=rank_transitions,
        added_items=added_items,
        eliminated_items=eliminated_items,
        step_counts=step_counts,
        unmatched_records=unmatched_records,
        anomalies=anomalies,
    )


def _parse_optional_int_text(raw: str, *, field: str) -> int | None:
    text = raw.strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError as error:
        raise ValueError(f"Invalid integer for {field}: {raw!r}") from error


def _parse_optional_float_text(raw: str, *, field: str) -> float | None:
    text = raw.strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"Invalid float for {field}: {raw!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float for {field}: {raw!r}")
    return value


def _read_tabular(path: Path) -> Any:
    import pandas as pd

    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    sep = "," if path.suffix.lower() == ".csv" else "\t"
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def _load_gene_category_map(path: Path) -> dict[str, tuple[str, str]]:
    from scripts.freeze_fig2_gene_metrics import load_gene_categories

    frame = load_gene_categories(path)
    return {
        str(row.Gene): (str(row.Species), str(row.StudyStatus))
        for row in frame.itertuples(index=False)
    }


def load_candidate_snapshot_from_files(
    *,
    snapshot_path: Path,
    events_path: Path,
    manual_additions_path: Path | None = None,
    step_expected_counts_path: Path | None = None,
    gene_categories_path: Path | None = None,
    snapshot_id: str = "default",
    expected_snapshot_sha256: str | None = None,
    expected_pre_truncation_total: int | None = None,
    expected_stages: Sequence[str] = (),
) -> CandidateSnapshot:
    """Load CandidateSnapshot from TSV/CSV files using lazy pandas import."""
    snap_df = _read_tabular(snapshot_path)
    required_snap_cols = {
        "source_row_index",
        "entity_id",
        "initial_rank",
        "score",
        "network_evidence",
        "snapshot_sha256",
        "scope_flag",
    }
    missing_snap = sorted(required_snap_cols - set(snap_df.columns))
    if missing_snap:
        raise ValueError(f"Snapshot table missing required columns: {missing_snap}")

    category_map: dict[str, tuple[str, str]] = (
        _load_gene_category_map(gene_categories_path)
        if gene_categories_path is not None
        else {}
    )

    candidate_rows: list[CandidateSnapshotRow] = []
    for record in snap_df.to_dict(orient="records"):
        entity_id = str(record["entity_id"]).strip()
        species = str(record.get("species", "")).strip()
        study_status = str(record.get("study_status", "")).strip()
        if entity_id in category_map:
            cat_species, cat_status = category_map[entity_id]
            species = species or cat_species
            study_status = study_status or cat_status
        candidate_rows.append(
            CandidateSnapshotRow(
                source_row_index=_parse_optional_int_text(
                    str(record["source_row_index"]), field="source_row_index"
                ),  # type: ignore[arg-type]
                entity_id=entity_id,
                initial_rank=_parse_optional_int_text(
                    str(record["initial_rank"]), field="initial_rank"
                ),
                score=_parse_optional_float_text(str(record["score"]), field="score"),
                network_evidence=str(record["network_evidence"]),
                snapshot_sha256=str(record["snapshot_sha256"]),
                scope_flag=str(record["scope_flag"]),
                species=species,
                study_status=study_status,
            )
        )
    if not candidate_rows:
        raise ValueError("Snapshot table contains no rows.")

    inferred_scope = candidate_rows[0].scope_flag

    events_df = _read_tabular(events_path)
    required_event_cols = {"step_seq", "entity_id", "action", "reason"}
    missing_events = sorted(required_event_cols - set(events_df.columns))
    if missing_events:
        raise ValueError(f"Filter events table missing required columns: {missing_events}")
    filter_events: list[FilterEvent] = []
    for record in events_df.to_dict(orient="records"):
        filter_events.append(
            FilterEvent(
                step_seq=_parse_optional_int_text(
                    str(record["step_seq"]), field="step_seq"
                ),  # type: ignore[arg-type]
                entity_id=str(record["entity_id"]),
                action=str(record["action"]),
                reason=str(record["reason"]),
                stage=str(record.get("stage", "")),
                new_rank=_parse_optional_int_text(
                    str(record.get("new_rank", "")), field="new_rank"
                ),
                new_score=_parse_optional_float_text(
                    str(record.get("new_score", "")), field="new_score"
                ),
                expected_remaining_count=_parse_optional_int_text(
                    str(record.get("expected_remaining_count", "")),
                    field="expected_remaining_count",
                ),
            )
        )

    manual_additions: list[ManualAddition] = []
    if manual_additions_path is not None:
        add_df = _read_tabular(manual_additions_path)
        required_add_cols = {"entity_id", "reason"}
        missing_add = sorted(required_add_cols - set(add_df.columns))
        if missing_add:
            raise ValueError(
                f"Manual additions table missing required columns: {missing_add}"
            )
        for record in add_df.to_dict(orient="records"):
            manual_additions.append(
                ManualAddition(
                    entity_id=str(record["entity_id"]),
                    reason=str(record["reason"]),
                    step_seq=_parse_optional_int_text(
                        str(record.get("step_seq", "")), field="step_seq"
                    ),
                    target_rank=_parse_optional_int_text(
                        str(record.get("target_rank", "")), field="target_rank"
                    ),
                    score=_parse_optional_float_text(
                        str(record.get("score", "")), field="score"
                    ),
                    network_evidence=str(record.get("network_evidence", "")),
                    source_ref=str(record.get("source_ref", "")),
                )
            )

    step_expected_counts: dict[int, int] | None = None
    if step_expected_counts_path is not None:
        if not step_expected_counts_path.is_file():
            raise FileNotFoundError(
                f"Step expected counts file does not exist: {step_expected_counts_path}"
            )
        if step_expected_counts_path.suffix.lower() == ".json":
            raw_json = json.loads(step_expected_counts_path.read_text(encoding="utf-8"))
            if not isinstance(raw_json, Mapping):
                raise ValueError("Step expected counts JSON must be an object.")
            step_expected_counts = {
                int(k): int(v) for k, v in raw_json.items()
            }
        else:
            cnt_df = _read_tabular(step_expected_counts_path)
            if not {"step_seq", "expected_count"} <= set(cnt_df.columns):
                raise ValueError(
                    "Step expected counts table requires 'step_seq' and 'expected_count'."
                )
            step_expected_counts = {
                int(str(rec["step_seq"]).strip()): int(str(rec["expected_count"]).strip())
                for rec in cnt_df.to_dict(orient="records")
            }

    return CandidateSnapshot(
        snapshot_id=snapshot_id,
        scope_flag=inferred_scope,
        candidates=tuple(candidate_rows),
        filter_events=tuple(filter_events),
        manual_additions=tuple(manual_additions),
        snapshot_sha256=expected_snapshot_sha256,
        pre_truncation_total=expected_pre_truncation_total,
        expected_stages=tuple(expected_stages),
        step_expected_counts=step_expected_counts,
    )


def _records_to_dataframe(records: list[dict[str, Any]], columns: Sequence[str]) -> Any:
    import pandas as pd

    if not records:
        return pd.DataFrame(columns=list(columns))
    normalized = [
        {col: ("" if row.get(col) is None else row.get(col)) for col in columns}
        for row in records
    ]
    return pd.DataFrame(normalized, columns=list(columns))


def write_replay_outputs(
    result: CandidateReplayResult,
    *,
    output_dir: Path,
    input_paths: Sequence[Path] = (),
    source_sha256: Mapping[str, Path | str] | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Path]:
    """Write replay TSVs and sanitized provenance sidecar into an isolated output dir."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
        repo_root=repo_root,
    )

    table_specs: tuple[tuple[str, list[dict[str, Any]], tuple[str, ...]], ...] = (
        (
            "selection_summary.tsv",
            [result.summary],
            (
                "snapshot_id",
                "mode",
                "replay_status",
                "scope_flag",
                "snapshot_sha256",
                "computed_table_sha256",
                "pre_truncation_denominator",
                "snapshot_retained_count",
                "eliminated_count",
                "manual_additions_count",
                "final_selected_count",
                "full_selection_rate",
                "unmatched_count",
                "anomaly_count",
                "rule_version",
            ),
        ),
        (
            "rank_transitions.tsv",
            result.rank_transitions,
            (
                "entity_id",
                "origin",
                "source_row_index",
                "initial_rank",
                "final_rank",
                "rank_delta",
                "initial_score",
                "final_score",
                "network_evidence",
                "final_state",
                "status",
                "decision_rationale",
                "species",
                "study_status",
            ),
        ),
        (
            "added_items.tsv",
            result.added_items,
            (
                "entity_id",
                "addition_type",
                "step_seq",
                "target_rank",
                "final_rank",
                "score",
                "network_evidence",
                "reason",
                "source_ref",
                "status",
            ),
        ),
        (
            "eliminated_items.tsv",
            result.eliminated_items,
            (
                "entity_id",
                "source_row_index",
                "initial_rank",
                "initial_score",
                "exclusion_step",
                "exclusion_reason",
                "network_evidence",
                "reinstated_by_manual_addition",
                "status",
            ),
        ),
        (
            "step_counts.tsv",
            result.step_counts,
            (
                "step_seq",
                "stages",
                "events_processed",
                "active_before",
                "excluded_in_step",
                "reranked_in_step",
                "kept_in_step",
                "unmatched_in_step",
                "active_after",
                "expected_count",
                "count_verified",
            ),
        ),
        (
            "unmatched_records.tsv",
            result.unmatched_records,
            ("record_type", "step_seq", "entity_id", "action", "reason", "status"),
        ),
        (
            "anomalies.tsv",
            result.anomalies,
            ("anomaly_type", "severity", "entity_id", "step_seq", "details", "status"),
        ),
    )

    written_paths: dict[str, Path] = {}
    output_digests: dict[str, str] = {}
    for filename, records, columns in table_specs:
        target = isolated_dir / filename
        frame = _records_to_dataframe(records, columns)
        output_digests[filename] = audit_common.write_tsv(frame, target)
        written_paths[filename] = target

    prov_sources: dict[str, Path | str] = (
        dict(source_sha256)
        if source_sha256 is not None
        else {"candidate_table": result.computed_table_sha256}
    )
    provenance_path = isolated_dir / "candidate_selection-provenance.json"
    audit_common.write_provenance(
        provenance_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode=result.mode,
        source_sha256=prov_sources,
        outputs=output_digests,
        denominators={
            "pre_truncation_denominator": result.summary["pre_truncation_denominator"],
            "snapshot_retained_count": result.summary["snapshot_retained_count"],
            "manual_additions_count": result.summary["manual_additions_count"],
            "final_selected_count": result.summary["final_selected_count"],
            "full_selection_rate_computable": (
                result.summary["full_selection_rate"] is not None
            ),
        },
        exclusions={
            "eliminated": result.summary["eliminated_count"],
            "unmatched": result.summary["unmatched_count"],
            "anomalies": result.summary["anomaly_count"],
        },
        extra={
            "snapshot_id": result.snapshot_id,
            "replay_status": result.replay_status,
            "scope_flag": result.scope_flag,
            "computed_table_sha256": result.computed_table_sha256,
            "anomaly_types": sorted({a["anomaly_type"] for a in result.anomalies}),
        },
    )
    written_paths["candidate_selection-provenance.json"] = provenance_path
    return written_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay candidate selection from a pre-truncation snapshot.",
        allow_abbrev=False,
    )
    parser.add_argument("--snapshot", type=Path, required=True, help="Snapshot TSV/CSV path.")
    parser.add_argument("--events", type=Path, required=True, help="Filter events TSV/CSV path.")
    parser.add_argument(
        "--manual-additions",
        type=Path,
        default=None,
        help="Optional manual additions TSV/CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory for replay TSVs and provenance JSON.",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_CLI_MODES),
        default=MODE_AUTO,
        help="Replay mode (auto, verified_replay, unverified_historical, fresh_reproduction).",
    )
    parser.add_argument(
        "--snapshot-id",
        default="default",
        help="Identifier for the replayed snapshot.",
    )
    parser.add_argument(
        "--expected-snapshot-sha256",
        default=None,
        help="Expected 64-character lowercase SHA-256 digest of the snapshot.",
    )
    parser.add_argument(
        "--expected-pre-truncation-total",
        type=int,
        default=None,
        help="Expected pre-truncation candidate count.",
    )
    parser.add_argument(
        "--expected-stage",
        dest="expected_stages",
        action="append",
        default=[],
        help="Required stage name that must appear in filter events (repeatable).",
    )
    parser.add_argument(
        "--step-expected-counts",
        type=Path,
        default=None,
        help="Optional TSV/CSV/JSON mapping step_seq to expected active candidate count.",
    )
    parser.add_argument(
        "--gene-categories",
        type=Path,
        default=None,
        help="Optional gene-category TSV loaded via freeze_fig2_gene_metrics.load_gene_categories.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_paths: list[Path] = [args.snapshot, args.events]
    source_sha256: dict[str, Path | str] = {
        "snapshot_table": args.snapshot,
        "filter_events": args.events,
    }
    if args.manual_additions is not None:
        input_paths.append(args.manual_additions)
        source_sha256["manual_additions"] = args.manual_additions
    if args.step_expected_counts is not None:
        input_paths.append(args.step_expected_counts)
        source_sha256["step_expected_counts"] = args.step_expected_counts
    if args.gene_categories is not None:
        input_paths.append(args.gene_categories)
        source_sha256["gene_categories"] = args.gene_categories

    snapshot = load_candidate_snapshot_from_files(
        snapshot_path=args.snapshot,
        events_path=args.events,
        manual_additions_path=args.manual_additions,
        step_expected_counts_path=args.step_expected_counts,
        gene_categories_path=args.gene_categories,
        snapshot_id=args.snapshot_id,
        expected_snapshot_sha256=args.expected_snapshot_sha256,
        expected_pre_truncation_total=args.expected_pre_truncation_total,
        expected_stages=args.expected_stages,
    )
    result = replay_candidate_selection(snapshot, mode=args.mode)
    write_replay_outputs(
        result,
        output_dir=args.output_dir,
        input_paths=input_paths,
        source_sha256=source_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
