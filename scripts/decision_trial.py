#!/usr/bin/env python3
"""Blinded decision trial freezing, locked initial judgment verification, and seeded assignment.

Freezes tasks, data cutoff, visible materials, preset primary endpoints, and equal
time/tool budgets (`input_sha256`); verifies sealed/locked initial judgments prior to
seeded condition assignment across trial arms without repeating a task for any
participant; stores the assignment crosswalk strictly outside the repository with
0600/0700 permissions; and emits blinded review sheets stripped of post-hoc outcomes,
model identities, and arm hints.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

if __package__ in {None, ""}:
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common


SCHEMA_VERSION = 1
RULE_VERSION = "decision-trial-v1"
OUTPUT_TOPIC = "decision-trial"
DEFAULT_SEED = 20260714

TRIAL_ARMS: tuple[str, ...] = (
    "conventional",
    "expert_independent",
    "expert_plus_system",
    "time_matched_second_thought",
)
TIME_MATCHED_BASELINE_ARM = "time_matched_second_thought"

BLIND_SHEET_ALLOWED_COLUMNS: tuple[str, ...] = (
    "blind_assignment_id",
    "task_id",
    "participant_id",
    "data_cutoff",
    "primary_endpoints",
    "time_budget_seconds",
    "tool_budget_json",
    "input_sha256",
    "visible_materials",
    "evidence_ids",
    "initial_judgment",
    "initial_judgment_sha256",
    "final_response",
    "elapsed_seconds",
    "timeout_flag",
    "missing_record_flag",
    "record_status",
    "adjudicated_initial_correct",
    "adjudicated_final_correct",
    "adjudication_notes",
)

_FORBIDDEN_BLIND_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "arm",
        "condition",
        "assigned_arm",
        "arm_hint",
        "model",
        "model_id",
        "model_identity",
        "model_name",
        "gold",
        "gold_answer",
        "standard_answer",
        "post_hoc_outcome",
        "is_correct",
        "final_correct",
        "initial_correct",
        "fixed",
        "regressed",
    }
)


def _clean_required_str(value: Any, *, field: str) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    return text


def _clean_optional_str(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return ""
    return text


def _require_positive_finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Field {field!r} must be a positive finite number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field {field!r} must be a positive finite number.") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"Field {field!r} must be > 0 and finite, got {value!r}.")
    return parsed


def _optional_nonnegative_finite(value: Any, *, field: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"Field {field!r} cannot be boolean.")
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and value.strip().lower() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field {field!r} must be a finite number.") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"Field {field!r} must be >= 0 and finite, got {value!r}.")
    return parsed


def _parse_bool(value: Any, *, field: str, default: bool | None = None) -> bool:
    if value is None or value == "":
        if default is not None:
            return default
        raise ValueError(f"Field {field!r} must be a boolean.")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"Field {field!r} must be a boolean, got {value!r}.")


def _normalize_string_tuple(value: Any, *, field: str, allow_empty: bool = False) -> tuple[str, ...]:
    if value is None:
        items: list[str] = []
    elif isinstance(value, str):
        items = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        items = [_clean_required_str(item, field=field) for item in value]
    else:
        raise ValueError(f"Field {field!r} must be a string or sequence of strings.")
    if not allow_empty and not items:
        raise ValueError(f"Field {field!r} cannot be empty.")
    return tuple(items)


def _normalize_tool_budget(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("tool_budget JSON string is invalid.") from exc
    if not isinstance(value, Mapping) or not value:
        raise ValueError("tool_budget must be a non-empty mapping.")
    normalized = json.loads(audit_common.canonical_json_bytes(dict(value)).decode("utf-8"))
    if not isinstance(normalized, dict) or not normalized:
        raise ValueError("tool_budget must serialize to a non-empty JSON object.")
    return normalized


def _normalize_visible_materials(value: Any) -> str:
    if isinstance(value, Mapping) or (
        isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
    ):
        return audit_common.canonical_json_bytes(value).decode("utf-8")
    return _clean_required_str(value, field="visible_materials")


def compute_task_input_sha256(
    *,
    task_id: str,
    data_cutoff: str,
    visible_materials: str,
    primary_endpoints: Sequence[str],
    time_budget_seconds: float,
    tool_budget: Mapping[str, Any],
    evidence_ids: Sequence[str] = (),
) -> str:
    """Compute canonical SHA-256 of frozen visible task inputs and budgets."""
    payload = {
        "task_id": task_id,
        "data_cutoff": data_cutoff,
        "visible_materials": visible_materials,
        "primary_endpoints": list(primary_endpoints),
        "time_budget_seconds": float(time_budget_seconds),
        "tool_budget": dict(tool_budget),
        "evidence_ids": list(evidence_ids),
    }
    return audit_common.canonical_json_digest(payload)


def compute_protocol_sha256(
    *,
    protocol_id: str,
    data_cutoff: str,
    primary_endpoints: Sequence[str],
    arms: Sequence[str],
    time_budget_seconds: float,
    tool_budget: Mapping[str, Any],
    tasks: Sequence[FrozenTaskSpec],
) -> str:
    """Compute canonical SHA-256 of the entire frozen trial protocol."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "protocol_id": protocol_id,
        "data_cutoff": data_cutoff,
        "primary_endpoints": list(primary_endpoints),
        "arms": list(arms),
        "time_budget_seconds": float(time_budget_seconds),
        "tool_budget": dict(tool_budget),
        "tasks": [
            {"task_id": task.task_id, "input_sha256": task.input_sha256}
            for task in sorted(tasks, key=lambda t: t.task_id)
        ],
    }
    return audit_common.canonical_json_digest(payload)


def compute_initial_judgment_sha256(
    *,
    task_id: str,
    participant_id: str,
    input_sha256: str,
    initial_judgment: str,
) -> str:
    """Compute canonical SHA-256 for a single participant-task initial judgment."""
    payload = {
        "task_id": task_id,
        "participant_id": participant_id,
        "input_sha256": audit_common.validate_sha256_hex(input_sha256),
        "initial_judgment": initial_judgment,
    }
    return audit_common.canonical_json_digest(payload)


def compute_lock_seal_sha256(
    *,
    protocol_sha256: str,
    records: Sequence[InitialJudgmentRecord],
) -> str:
    """Compute canonical lock seal SHA-256 over all sealed initial judgments."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "locked": True,
        "protocol_sha256": audit_common.validate_sha256_hex(protocol_sha256),
        "records": [
            {
                "task_id": rec.task_id,
                "participant_id": rec.participant_id,
                "input_sha256": rec.input_sha256,
                "initial_judgment_sha256": rec.initial_judgment_sha256,
            }
            for rec in sorted(records, key=lambda r: (r.task_id, r.participant_id))
        ],
    }
    return audit_common.canonical_json_digest(payload)


@dataclass(frozen=True)
class FrozenTaskSpec:
    """Frozen visible task specification and pre-registered input digest."""

    task_id: str
    visible_materials: str
    data_cutoff: str
    primary_endpoints: tuple[str, ...]
    time_budget_seconds: float
    tool_budget: dict[str, Any]
    evidence_ids: tuple[str, ...] = ()
    input_sha256: str = ""

    def __post_init__(self) -> None:
        task_id = _clean_required_str(self.task_id, field="task_id")
        visible = _normalize_visible_materials(self.visible_materials)
        cutoff = _clean_required_str(self.data_cutoff, field="data_cutoff")
        endpoints = _normalize_string_tuple(self.primary_endpoints, field="primary_endpoints")
        time_budget = _require_positive_finite(self.time_budget_seconds, field="time_budget_seconds")
        tool_budget = _normalize_tool_budget(self.tool_budget)
        evidence_ids = _normalize_string_tuple(
            self.evidence_ids, field="evidence_ids", allow_empty=True
        )
        expected_digest = compute_task_input_sha256(
            task_id=task_id,
            data_cutoff=cutoff,
            visible_materials=visible,
            primary_endpoints=endpoints,
            time_budget_seconds=time_budget,
            tool_budget=tool_budget,
            evidence_ids=evidence_ids,
        )
        if self.input_sha256:
            supplied = audit_common.validate_sha256_hex(self.input_sha256)
            if supplied != expected_digest:
                raise ValueError(
                    f"Task {task_id!r} input_sha256 mismatch: expected {expected_digest}, got {supplied}."
                )
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "visible_materials", visible)
        object.__setattr__(self, "data_cutoff", cutoff)
        object.__setattr__(self, "primary_endpoints", endpoints)
        object.__setattr__(self, "time_budget_seconds", time_budget)
        object.__setattr__(self, "tool_budget", tool_budget)
        object.__setattr__(self, "evidence_ids", evidence_ids)
        object.__setattr__(self, "input_sha256", expected_digest)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "visible_materials": self.visible_materials,
            "data_cutoff": self.data_cutoff,
            "primary_endpoints": list(self.primary_endpoints),
            "time_budget_seconds": self.time_budget_seconds,
            "tool_budget": self.tool_budget,
            "evidence_ids": list(self.evidence_ids),
            "input_sha256": self.input_sha256,
        }


@dataclass(frozen=True)
class FrozenTrialProtocol:
    """Frozen decision trial protocol enforcing equal budgets and endpoints."""

    protocol_id: str
    data_cutoff: str
    primary_endpoints: tuple[str, ...]
    time_budget_seconds: float
    tool_budget: dict[str, Any]
    tasks: tuple[FrozenTaskSpec, ...]
    arms: tuple[str, ...] = TRIAL_ARMS
    protocol_sha256: str = ""

    def __post_init__(self) -> None:
        protocol_id = _clean_required_str(self.protocol_id, field="protocol_id")
        cutoff = _clean_required_str(self.data_cutoff, field="data_cutoff")
        endpoints = _normalize_string_tuple(self.primary_endpoints, field="primary_endpoints")
        time_budget = _require_positive_finite(self.time_budget_seconds, field="time_budget_seconds")
        tool_budget = _normalize_tool_budget(self.tool_budget)
        arms = _normalize_string_tuple(self.arms, field="arms")
        if len(arms) != len(set(arms)):
            raise ValueError("Trial arms must be unique.")
        unknown_arms = [arm for arm in arms if arm not in TRIAL_ARMS]
        if unknown_arms:
            raise ValueError(f"Unsupported trial arms {unknown_arms!r}; expected subset of {TRIAL_ARMS}.")
        if len(arms) < 2:
            raise ValueError("At least 2 trial arms are required.")

        if not self.tasks:
            raise ValueError("FrozenTrialProtocol requires at least one task.")
        seen_task_ids: set[str] = set()
        validated_tasks: list[FrozenTaskSpec] = []
        for task in self.tasks:
            if not isinstance(task, FrozenTaskSpec):
                raise TypeError("All tasks must be FrozenTaskSpec instances.")
            if task.task_id in seen_task_ids:
                raise ValueError(f"Duplicate task_id in protocol: {task.task_id!r}")
            if task.data_cutoff != cutoff:
                raise ValueError(
                    f"Task {task.task_id!r} data_cutoff {task.data_cutoff!r} does not match protocol {cutoff!r}."
                )
            if task.primary_endpoints != endpoints:
                raise ValueError(
                    f"Task {task.task_id!r} primary_endpoints differ from protocol preset endpoints."
                )
            if task.time_budget_seconds != time_budget or task.tool_budget != tool_budget:
                raise ValueError(
                    f"Task {task.task_id!r} budgets must equal protocol time_budget_seconds and tool_budget."
                )
            seen_task_ids.add(task.task_id)
            validated_tasks.append(task)

        ordered_tasks = tuple(sorted(validated_tasks, key=lambda t: t.task_id))
        expected_protocol_sha = compute_protocol_sha256(
            protocol_id=protocol_id,
            data_cutoff=cutoff,
            primary_endpoints=endpoints,
            arms=arms,
            time_budget_seconds=time_budget,
            tool_budget=tool_budget,
            tasks=ordered_tasks,
        )
        if self.protocol_sha256:
            supplied = audit_common.validate_sha256_hex(self.protocol_sha256)
            if supplied != expected_protocol_sha:
                raise ValueError(
                    f"protocol_sha256 mismatch: expected {expected_protocol_sha}, got {supplied}."
                )

        object.__setattr__(self, "protocol_id", protocol_id)
        object.__setattr__(self, "data_cutoff", cutoff)
        object.__setattr__(self, "primary_endpoints", endpoints)
        object.__setattr__(self, "time_budget_seconds", time_budget)
        object.__setattr__(self, "tool_budget", tool_budget)
        object.__setattr__(self, "arms", arms)
        object.__setattr__(self, "tasks", ordered_tasks)
        object.__setattr__(self, "protocol_sha256", expected_protocol_sha)

    def task_map(self) -> dict[str, FrozenTaskSpec]:
        return {task.task_id: task for task in self.tasks}

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "rule_version": RULE_VERSION,
            "protocol_id": self.protocol_id,
            "data_cutoff": self.data_cutoff,
            "primary_endpoints": list(self.primary_endpoints),
            "arms": list(self.arms),
            "time_budget_seconds": self.time_budget_seconds,
            "tool_budget": self.tool_budget,
            "protocol_sha256": self.protocol_sha256,
            "tasks": [task.to_public_dict() for task in self.tasks],
        }


@dataclass(frozen=True)
class InitialJudgmentRecord:
    """Sealed pre-assignment initial judgment for a (task_id, participant_id) pair."""

    task_id: str
    participant_id: str
    initial_judgment: str
    input_sha256: str
    initial_judgment_sha256: str
    recorded_at: str = ""

    def __post_init__(self) -> None:
        task_id = _clean_required_str(self.task_id, field="task_id")
        participant_id = _clean_required_str(self.participant_id, field="participant_id")
        judgment = _clean_required_str(self.initial_judgment, field="initial_judgment")
        input_sha = audit_common.validate_sha256_hex(self.input_sha256)
        expected_sha = compute_initial_judgment_sha256(
            task_id=task_id,
            participant_id=participant_id,
            input_sha256=input_sha,
            initial_judgment=judgment,
        )
        supplied_sha = audit_common.validate_sha256_hex(self.initial_judgment_sha256)
        if supplied_sha != expected_sha:
            raise ValueError(
                f"Tampered initial_judgment_sha256 for ({task_id}, {participant_id}): "
                f"expected {expected_sha}, got {supplied_sha}."
            )
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "participant_id", participant_id)
        object.__setattr__(self, "initial_judgment", judgment)
        object.__setattr__(self, "input_sha256", input_sha)
        object.__setattr__(self, "initial_judgment_sha256", expected_sha)
        object.__setattr__(self, "recorded_at", _clean_optional_str(self.recorded_at))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "participant_id": self.participant_id,
            "initial_judgment": self.initial_judgment,
            "input_sha256": self.input_sha256,
            "initial_judgment_sha256": self.initial_judgment_sha256,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class InitialJudgmentLock:
    """Locked and sealed initial judgment bundle required before arm assignment."""

    locked: bool
    lock_timestamp: str
    protocol_sha256: str
    lock_seal_sha256: str
    records: tuple[InitialJudgmentRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.locked, bool) or not self.locked:
            raise ValueError("Initial judgments must be locked (locked=True) before condition assignment.")
        lock_ts = _clean_required_str(self.lock_timestamp, field="lock_timestamp")
        proto_sha = audit_common.validate_sha256_hex(self.protocol_sha256)
        if not self.records:
            raise ValueError("Initial judgment lock bundle cannot be empty.")
        seen: set[tuple[str, str]] = set()
        for rec in self.records:
            if not isinstance(rec, InitialJudgmentRecord):
                raise TypeError("All lock records must be InitialJudgmentRecord instances.")
            key = (rec.task_id, rec.participant_id)
            if key in seen:
                raise ValueError(f"Duplicate initial judgment record for {key!r}.")
            seen.add(key)
        expected_seal = compute_lock_seal_sha256(protocol_sha256=proto_sha, records=self.records)
        supplied_seal = audit_common.validate_sha256_hex(self.lock_seal_sha256)
        if supplied_seal != expected_seal:
            raise ValueError(
                f"Tampered initial judgment lock seal: expected {expected_seal}, got {supplied_seal}."
            )
        object.__setattr__(self, "locked", True)
        object.__setattr__(self, "lock_timestamp", lock_ts)
        object.__setattr__(self, "protocol_sha256", proto_sha)
        object.__setattr__(self, "lock_seal_sha256", expected_seal)
        object.__setattr__(
            self,
            "records",
            tuple(sorted(self.records, key=lambda r: (r.task_id, r.participant_id))),
        )

    def by_pair(self) -> dict[tuple[str, str], InitialJudgmentRecord]:
        return {(rec.task_id, rec.participant_id): rec for rec in self.records}


@dataclass(frozen=True)
class TrialAssignment:
    """Single blinded task-participant-arm assignment record."""

    blind_assignment_id: str
    task_id: str
    participant_id: str
    arm: str
    model_identity: str
    input_sha256: str
    initial_judgment_sha256: str
    lock_seal_sha256: str

    def to_crosswalk_dict(self) -> dict[str, Any]:
        return {
            "blind_assignment_id": self.blind_assignment_id,
            "task_id": self.task_id,
            "participant_id": self.participant_id,
            "arm": self.arm,
            "model_identity": self.model_identity,
            "input_sha256": self.input_sha256,
            "initial_judgment_sha256": self.initial_judgment_sha256,
            "lock_seal_sha256": self.lock_seal_sha256,
        }


def freeze_trial_protocol(raw: Mapping[str, Any] | FrozenTrialProtocol) -> FrozenTrialProtocol:
    """Validate and freeze a trial protocol with equal time/tool budgets across all arms."""
    if isinstance(raw, FrozenTrialProtocol):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("Protocol payload must be a mapping.")

    protocol_id = _clean_required_str(raw.get("protocol_id", "trial-protocol-v1"), field="protocol_id")
    cutoff = _clean_required_str(raw.get("data_cutoff"), field="data_cutoff")
    endpoints = _normalize_string_tuple(raw.get("primary_endpoints"), field="primary_endpoints")
    time_budget = _require_positive_finite(raw.get("time_budget_seconds"), field="time_budget_seconds")
    tool_budget = _normalize_tool_budget(raw.get("tool_budget"))
    arms = _normalize_string_tuple(raw.get("arms", TRIAL_ARMS), field="arms")

    arm_budgets = raw.get("arm_budgets")
    if arm_budgets is not None:
        if not isinstance(arm_budgets, Mapping):
            raise ValueError("arm_budgets must be a mapping when provided.")
        for arm in arms:
            if arm not in arm_budgets:
                raise ValueError(f"arm_budgets is missing budget declaration for arm {arm!r}.")
            entry = arm_budgets[arm]
            if not isinstance(entry, Mapping):
                raise ValueError(f"arm_budgets[{arm!r}] must be a mapping.")
            arm_time = _require_positive_finite(
                entry.get("time_budget_seconds"), field=f"arm_budgets[{arm}].time_budget_seconds"
            )
            arm_tools = _normalize_tool_budget(entry.get("tool_budget"))
            if arm_time != time_budget or arm_tools != tool_budget:
                raise ValueError(
                    f"Unequal budget detected for arm {arm!r}: all arms must share identical "
                    f"time_budget_seconds={time_budget} and tool_budget={tool_budget}."
                )

    raw_tasks = raw.get("tasks")
    if not isinstance(raw_tasks, Sequence) or isinstance(raw_tasks, (str, bytes)) or not raw_tasks:
        raise ValueError("Protocol requires a non-empty 'tasks' sequence.")

    frozen_tasks: list[FrozenTaskSpec] = []
    for entry in raw_tasks:
        if isinstance(entry, FrozenTaskSpec):
            frozen_tasks.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise ValueError("Each task entry must be a mapping.")
        task_cutoff = _clean_optional_str(entry.get("data_cutoff")) or cutoff
        task_endpoints = (
            _normalize_string_tuple(entry["primary_endpoints"], field="task.primary_endpoints")
            if entry.get("primary_endpoints") is not None
            else endpoints
        )
        task_time = (
            _require_positive_finite(entry["time_budget_seconds"], field="task.time_budget_seconds")
            if entry.get("time_budget_seconds") is not None
            else time_budget
        )
        task_tools = (
            _normalize_tool_budget(entry["tool_budget"])
            if entry.get("tool_budget") is not None
            else tool_budget
        )
        frozen_tasks.append(
            FrozenTaskSpec(
                task_id=entry.get("task_id"),  # type: ignore[arg-type]
                visible_materials=entry.get("visible_materials"),  # type: ignore[arg-type]
                data_cutoff=task_cutoff,
                primary_endpoints=task_endpoints,
                time_budget_seconds=task_time,
                tool_budget=task_tools,
                evidence_ids=_normalize_string_tuple(
                    entry.get("evidence_ids"), field="task.evidence_ids", allow_empty=True
                ),
                input_sha256=_clean_optional_str(entry.get("input_sha256")),
            )
        )

    return FrozenTrialProtocol(
        protocol_id=protocol_id,
        data_cutoff=cutoff,
        primary_endpoints=endpoints,
        time_budget_seconds=time_budget,
        tool_budget=tool_budget,
        tasks=tuple(frozen_tasks),
        arms=arms,
        protocol_sha256=_clean_optional_str(raw.get("protocol_sha256")),
    )


def seal_initial_judgments(
    protocol: FrozenTrialProtocol | Mapping[str, Any],
    judgments: Sequence[Mapping[str, Any] | InitialJudgmentRecord],
    *,
    locked: bool = True,
    lock_timestamp: str = "2026-07-14T00:00:00Z",
) -> dict[str, Any]:
    """Seal and optionally lock initial judgments against frozen task digests."""
    frozen = freeze_trial_protocol(protocol)
    task_lookup = frozen.task_map()
    if not judgments:
        raise ValueError("Cannot seal an empty initial judgment list.")

    sealed_records: list[InitialJudgmentRecord] = []
    for entry in judgments:
        if isinstance(entry, InitialJudgmentRecord):
            task_id = entry.task_id
            participant_id = entry.participant_id
            judgment_text = entry.initial_judgment
            recorded_at = entry.recorded_at
            supplied_input_sha = entry.input_sha256
        elif isinstance(entry, Mapping):
            task_id = _clean_required_str(entry.get("task_id"), field="task_id")
            participant_id = _clean_required_str(entry.get("participant_id"), field="participant_id")
            judgment_text = _clean_required_str(entry.get("initial_judgment"), field="initial_judgment")
            recorded_at = _clean_optional_str(entry.get("recorded_at"))
            supplied_input_sha = _clean_optional_str(entry.get("input_sha256"))
        else:
            raise ValueError("Each initial judgment entry must be a mapping.")

        task = task_lookup.get(task_id)
        if task is None:
            raise ValueError(f"Initial judgment references unknown task_id: {task_id!r}")
        if supplied_input_sha and supplied_input_sha != task.input_sha256:
            raise ValueError(
                f"Initial judgment input_sha256 mismatch for task {task_id!r}: "
                f"expected {task.input_sha256}, got {supplied_input_sha}."
            )
        digest = compute_initial_judgment_sha256(
            task_id=task_id,
            participant_id=participant_id,
            input_sha256=task.input_sha256,
            initial_judgment=judgment_text,
        )
        sealed_records.append(
            InitialJudgmentRecord(
                task_id=task_id,
                participant_id=participant_id,
                initial_judgment=judgment_text,
                input_sha256=task.input_sha256,
                initial_judgment_sha256=digest,
                recorded_at=recorded_at,
            )
        )

    lock_seal = compute_lock_seal_sha256(
        protocol_sha256=frozen.protocol_sha256,
        records=sealed_records,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "locked": bool(locked),
        "lock_timestamp": _clean_required_str(lock_timestamp, field="lock_timestamp"),
        "protocol_sha256": frozen.protocol_sha256,
        "lock_seal_sha256": lock_seal,
        "records": [rec.to_dict() for rec in sorted(sealed_records, key=lambda r: (r.task_id, r.participant_id))],
    }


def validate_locked_initial_judgments(
    lock_payload: Mapping[str, Any] | InitialJudgmentLock,
    protocol: FrozenTrialProtocol,
) -> InitialJudgmentLock:
    """Verify initial judgments are locked, untampered, and bound to frozen task inputs."""
    task_lookup = protocol.task_map()
    if isinstance(lock_payload, InitialJudgmentLock):
        lock_obj = lock_payload
    elif isinstance(lock_payload, Mapping):
        if lock_payload.get("locked") is not True:
            raise ValueError(
                "Initial judgments are unlocked; condition assignment requires locked=True."
            )
        raw_records = lock_payload.get("records")
        if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)) or not raw_records:
            raise ValueError("Initial judgment lock bundle requires a non-empty 'records' list.")

        records: list[InitialJudgmentRecord] = []
        for entry in raw_records:
            if isinstance(entry, InitialJudgmentRecord):
                rec = entry
            elif isinstance(entry, Mapping):
                rec = InitialJudgmentRecord(
                    task_id=entry.get("task_id"),  # type: ignore[arg-type]
                    participant_id=entry.get("participant_id"),  # type: ignore[arg-type]
                    initial_judgment=entry.get("initial_judgment"),  # type: ignore[arg-type]
                    input_sha256=entry.get("input_sha256", ""),  # type: ignore[arg-type]
                    initial_judgment_sha256=entry.get("initial_judgment_sha256", ""),  # type: ignore[arg-type]
                    recorded_at=_clean_optional_str(entry.get("recorded_at")),
                )
            else:
                raise ValueError("Each initial judgment record must be a mapping.")
            records.append(rec)

        lock_obj = InitialJudgmentLock(
            locked=bool(lock_payload.get("locked")),
            lock_timestamp=_clean_required_str(
                lock_payload.get("lock_timestamp"), field="lock_timestamp"
            ),
            protocol_sha256=_clean_required_str(
                lock_payload.get("protocol_sha256", protocol.protocol_sha256),
                field="protocol_sha256",
            ),
            lock_seal_sha256=_clean_required_str(
                lock_payload.get("lock_seal_sha256"), field="lock_seal_sha256"
            ),
            records=tuple(records),
        )
    else:
        raise ValueError("initial_judgments must be a mapping or InitialJudgmentLock.")

    if lock_obj.protocol_sha256 != protocol.protocol_sha256:
        raise ValueError(
            f"Initial judgment lock protocol_sha256 mismatch: expected {protocol.protocol_sha256}, "
            f"got {lock_obj.protocol_sha256}."
        )
    for rec in lock_obj.records:
        task = task_lookup.get(rec.task_id)
        if task is None:
            raise ValueError(f"Locked initial judgment references unknown task_id {rec.task_id!r}.")
        if rec.input_sha256 != task.input_sha256:
            raise ValueError(
                f"Post-hoc input mismatch detected for task {rec.task_id!r}: "
                f"expected {task.input_sha256}, got {rec.input_sha256}."
            )
    return lock_obj


def _derive_seed(base_seed: int, label: str) -> int:
    token = f"{base_seed}|{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def assign_trial_conditions(
    protocol: FrozenTrialProtocol | Mapping[str, Any],
    initial_lock: InitialJudgmentLock | Mapping[str, Any],
    participants: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    replicates_per_cell: int = 1,
    require_all_arms_per_participant: bool = False,
    max_tasks_per_participant: int | None = None,
    model_identities_by_arm: Mapping[str, str] | None = None,
) -> tuple[list[TrialAssignment], InitialJudgmentLock]:
    """Deterministically assign participants to trial arms without repeating tasks.

    Fails loudly if initial judgments are unlocked/tampered or if the task count
    or participant pool makes non-repeating cross-arm assignment infeasible.
    """
    frozen = freeze_trial_protocol(protocol)
    validated_lock = validate_locked_initial_judgments(initial_lock, frozen)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if isinstance(replicates_per_cell, bool) or not isinstance(replicates_per_cell, int) or replicates_per_cell < 1:
        raise ValueError("replicates_per_cell must be an integer >= 1.")
    if max_tasks_per_participant is not None and (
        isinstance(max_tasks_per_participant, bool)
        or not isinstance(max_tasks_per_participant, int)
        or max_tasks_per_participant < 1
    ):
        raise ValueError("max_tasks_per_participant must be an integer >= 1.")

    clean_participants = [_clean_required_str(p, field="participant_id") for p in participants]
    if not clean_participants:
        raise ValueError("Participant pool cannot be empty.")
    if len(clean_participants) != len(set(clean_participants)):
        raise ValueError("Participant IDs must be unique.")
    sorted_participants = sorted(clean_participants)

    num_tasks = len(frozen.tasks)
    num_arms = len(frozen.arms)
    slots_per_task = num_arms * replicates_per_cell
    total_slots = num_tasks * slots_per_task

    if len(sorted_participants) < slots_per_task:
        raise ValueError(
            "Infeasible non-repeating cross-arm assignment: "
            f"{len(sorted_participants)} participants cannot cover {num_arms} arms x "
            f"{replicates_per_cell} replicates ({slots_per_task} distinct participants per task) "
            "without repeating the same task for a participant."
        )
    if require_all_arms_per_participant and num_tasks < num_arms:
        raise ValueError(
            "Infeasible balanced cross-arm assignment: "
            f"{num_tasks} tasks < {num_arms} arms makes it impossible for each participant "
            "to experience all arms without repeating a task."
        )
    if require_all_arms_per_participant and num_tasks * replicates_per_cell < len(sorted_participants):
        raise ValueError(
            "Infeasible balanced cross-arm assignment: insufficient total task slots "
            f"({total_slots}) for {len(sorted_participants)} participants to cover all {num_arms} arms."
        )
    if max_tasks_per_participant is not None and total_slots > len(sorted_participants) * max_tasks_per_participant:
        raise ValueError(
            f"Infeasible assignment: {total_slots} total slots exceed capacity "
            f"{len(sorted_participants) * max_tasks_per_participant} (max_tasks_per_participant={max_tasks_per_participant})."
        )

    lock_by_pair = validated_lock.by_pair()
    eligible_by_task: dict[str, list[str]] = {}
    for task in frozen.tasks:
        eligible = [p for p in sorted_participants if (task.task_id, p) in lock_by_pair]
        if len(eligible) < slots_per_task:
            raise ValueError(
                f"Infeasible non-repeating assignment for task {task.task_id!r}: only {len(eligible)} "
                f"participants have locked initial judgments, need at least {slots_per_task}."
            )
        eligible_by_task[task.task_id] = eligible

    rng = random.Random(_derive_seed(seed, "assign"))
    ordered_tasks = sorted(frozen.tasks, key=lambda t: t.task_id)
    rng.shuffle(ordered_tasks)

    participant_total_load: Counter[str] = Counter()
    participant_arm_load: dict[str, Counter[str]] = {p: Counter() for p in sorted_participants}
    raw_assignments: list[tuple[str, str, str]] = []

    for task in ordered_tasks:
        eligible = list(eligible_by_task[task.task_id])
        rng.shuffle(eligible)
        if max_tasks_per_participant is not None:
            eligible = [p for p in eligible if participant_total_load[p] < max_tasks_per_participant]
            if len(eligible) < slots_per_task:
                raise ValueError(
                    f"Infeasible assignment for task {task.task_id!r} under max_tasks_per_participant={max_tasks_per_participant}."
                )
        # Prefer lower-loaded participants while keeping seeded stochastic tie-breaks.
        eligible.sort(key=lambda p: participant_total_load[p])
        chosen_participants = eligible[:slots_per_task]

        arm_slots = [arm for arm in frozen.arms for _ in range(replicates_per_cell)]
        rng.shuffle(arm_slots)

        # Pair chosen participants with arm slots minimizing per-participant arm skew.
        remaining_participants = list(chosen_participants)
        for arm in arm_slots:
            rng.shuffle(remaining_participants)
            best_p = min(
                remaining_participants,
                key=lambda p: (participant_arm_load[p][arm], participant_total_load[p]),
            )
            remaining_participants.remove(best_p)
            participant_total_load[best_p] += 1
            participant_arm_load[best_p][arm] += 1
            raw_assignments.append((task.task_id, best_p, arm))

    # Strict post-assignment non-repeating cross-arm verification.
    seen_task_participant: set[tuple[str, str]] = set()
    for task_id, participant_id, _ in raw_assignments:
        if (task_id, participant_id) in seen_task_participant:
            raise AssertionError(f"Repeated (task_id, participant_id) assignment: {(task_id, participant_id)}")
        seen_task_participant.add((task_id, participant_id))

    if require_all_arms_per_participant:
        for p in sorted_participants:
            missing_arms = [arm for arm in frozen.arms if participant_arm_load[p][arm] == 0]
            if missing_arms:
                raise ValueError(
                    f"Infeasible balanced assignment: participant {p!r} lacks arms {missing_arms!r}."
                )

    # Shuffle order for opaque blind_assignment_id generation so IDs never leak arm/task order.
    blind_indices = list(range(len(raw_assignments)))
    blind_rng = random.Random(_derive_seed(seed, "blind_ids"))
    raw_assignments_sorted = sorted(raw_assignments, key=lambda row: (row[0], row[1], row[2]))
    blind_rng.shuffle(blind_indices)

    task_map = frozen.task_map()
    model_map = dict(model_identities_by_arm or {})
    assignments: list[TrialAssignment] = []
    for blind_pos, idx in enumerate(blind_indices, start=1):
        task_id, participant_id, arm = raw_assignments_sorted[idx]
        task = task_map[task_id]
        init_rec = lock_by_pair[(task_id, participant_id)]
        model_id = _clean_optional_str(model_map.get(arm))
        assignments.append(
            TrialAssignment(
                blind_assignment_id=f"BLIND-{blind_pos:05d}",
                task_id=task_id,
                participant_id=participant_id,
                arm=arm,
                model_identity=model_id,
                input_sha256=task.input_sha256,
                initial_judgment_sha256=init_rec.initial_judgment_sha256,
                lock_seal_sha256=validated_lock.lock_seal_sha256,
            )
        )

    return assignments, validated_lock


def build_blind_review_sheet(
    protocol: FrozenTrialProtocol,
    initial_lock: InitialJudgmentLock,
    assignments: Sequence[TrialAssignment],
    *,
    session_records: Sequence[Mapping[str, Any]] | None = None,
) -> Any:
    """Build a blinded review DataFrame stripping outcomes, models, and arm hints."""
    import pandas as pd

    task_map = protocol.task_map()
    lock_by_pair = initial_lock.by_pair()

    session_by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    if session_records is not None:
        for entry in session_records:
            if not isinstance(entry, Mapping):
                raise ValueError("Each session record must be a mapping.")
            t_id = _clean_required_str(entry.get("task_id"), field="session.task_id")
            p_id = _clean_required_str(entry.get("participant_id"), field="session.participant_id")
            key = (t_id, p_id)
            if key in session_by_pair:
                raise ValueError(f"Duplicate session record for {key!r}.")
            session_by_pair[key] = entry

    rows: list[dict[str, Any]] = []
    # Preserve blinded assignment order (already shuffled by blind_assignment_id).
    for item in sorted(assignments, key=lambda a: a.blind_assignment_id):
        task = task_map[item.task_id]
        init_rec = lock_by_pair[(item.task_id, item.participant_id)]
        sess = session_by_pair.get((item.task_id, item.participant_id))

        # Preserve timeouts, missing records, elapsed times, and evidence IDs while
        # dropping any arm/model/post-hoc outcome fields.
        if sess is None:
            elapsed: float | str = ""
            timeout_flag = False
            missing_flag = True if session_records is not None else False
            record_status = (
                audit_common.STATUS_NOT_MEASURED if session_records is not None else "assigned"
            )
            evidence_ids = list(task.evidence_ids)
            final_response = ""
        else:
            parsed_elapsed = _optional_nonnegative_finite(
                sess.get("elapsed_seconds"), field="session.elapsed_seconds"
            )
            elapsed = parsed_elapsed if parsed_elapsed is not None else ""
            timeout_flag = _parse_bool(sess.get("timeout_flag"), field="session.timeout_flag", default=False)
            missing_flag = _parse_bool(
                sess.get("missing_record_flag"), field="session.missing_record_flag", default=False
            )
            if sess.get("evidence_ids") is not None:
                sess_ev = _normalize_string_tuple(
                    sess.get("evidence_ids"), field="session.evidence_ids", allow_empty=True
                )
                evidence_ids = list(dict.fromkeys([*task.evidence_ids, *sess_ev]))
            else:
                evidence_ids = list(task.evidence_ids)
            final_response = _clean_optional_str(sess.get("final_response"))
            raw_status = _clean_optional_str(sess.get("record_status"))
            if missing_flag:
                record_status = audit_common.STATUS_NOT_MEASURED
            elif raw_status:
                record_status = raw_status
            elif timeout_flag:
                record_status = audit_common.STATUS_TRUNCATED
            else:
                record_status = audit_common.STATUS_MEASURED

        row = {
            "blind_assignment_id": item.blind_assignment_id,
            "task_id": item.task_id,
            "participant_id": item.participant_id,
            "data_cutoff": task.data_cutoff,
            "primary_endpoints": ";".join(task.primary_endpoints),
            "time_budget_seconds": task.time_budget_seconds,
            "tool_budget_json": audit_common.canonical_json_bytes(task.tool_budget).decode("utf-8"),
            "input_sha256": task.input_sha256,
            "visible_materials": task.visible_materials,
            "evidence_ids": ";".join(evidence_ids),
            "initial_judgment": init_rec.initial_judgment,
            "initial_judgment_sha256": init_rec.initial_judgment_sha256,
            "final_response": final_response,
            "elapsed_seconds": elapsed,
            "timeout_flag": timeout_flag,
            "missing_record_flag": missing_flag,
            "record_status": record_status,
            "adjudicated_initial_correct": "",
            "adjudicated_final_correct": "",
            "adjudication_notes": "",
        }
        # Belt-and-suspenders guard against leaking forbidden keys.
        leaked = _FORBIDDEN_BLIND_METADATA_KEYS.intersection(row.keys())
        if leaked:
            raise AssertionError(f"Blinded sheet leaked forbidden columns: {sorted(leaked)}")
        rows.append(row)

    frame = pd.DataFrame.from_records(rows, columns=BLIND_SHEET_ALLOWED_COLUMNS)
    if tuple(frame.columns) != BLIND_SHEET_ALLOWED_COLUMNS:
        raise AssertionError("Blinded review sheet violated whitelisted columns.")
    return frame


def export_decision_trial(
    protocol: FrozenTrialProtocol | Mapping[str, Any],
    initial_lock: InitialJudgmentLock | Mapping[str, Any],
    participants: Sequence[str],
    *,
    output_dir: Path,
    crosswalk_path: Path,
    seed: int = DEFAULT_SEED,
    replicates_per_cell: int = 1,
    require_all_arms_per_participant: bool = False,
    max_tasks_per_participant: int | None = None,
    model_identities_by_arm: Mapping[str, str] | None = None,
    session_records: Sequence[Mapping[str, Any]] | None = None,
    input_paths: Sequence[Path] = (),
    source_sha256: Mapping[str, Path | str] | None = None,
    require_private_parent: bool = True,
) -> dict[str, Any]:
    """Run blinded assignment, persist external private crosswalk, and emit blind sheets."""
    frozen = freeze_trial_protocol(protocol)
    assignments, validated_lock = assign_trial_conditions(
        frozen,
        initial_lock,
        participants,
        seed=seed,
        replicates_per_cell=replicates_per_cell,
        require_all_arms_per_participant=require_all_arms_per_participant,
        max_tasks_per_participant=max_tasks_per_participant,
        model_identities_by_arm=model_identities_by_arm,
    )

    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )

    crosswalk_payload = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "blind_locked": True,
        "assignment_seed": seed,
        "replicates_per_cell": replicates_per_cell,
        "protocol_id": frozen.protocol_id,
        "protocol_sha256": frozen.protocol_sha256,
        "lock_seal_sha256": validated_lock.lock_seal_sha256,
        "data_cutoff": frozen.data_cutoff,
        "primary_endpoints": list(frozen.primary_endpoints),
        "arms": list(frozen.arms),
        "time_budget_seconds": frozen.time_budget_seconds,
        "tool_budget": frozen.tool_budget,
        "assignments": [a.to_crosswalk_dict() for a in assignments],
    }
    crosswalk_bytes = audit_common.canonical_json_bytes(crosswalk_payload)
    written_crosswalk = audit_common.write_exclusive_private_file(
        crosswalk_path,
        crosswalk_bytes,
        require_private_parent=require_private_parent,
    )
    crosswalk_sha = audit_common.sha256_bytes(crosswalk_bytes)

    blind_df = build_blind_review_sheet(
        frozen,
        validated_lock,
        assignments,
        session_records=session_records,
    )
    blind_sheet_path = isolated_dir / "blind_review_sheet.tsv"
    blind_sha = audit_common.write_tsv(blind_df, blind_sheet_path)

    public_protocol_payload = frozen.to_public_dict()
    public_protocol_payload["blind_locked"] = True
    public_protocol_payload["lock_seal_sha256"] = validated_lock.lock_seal_sha256
    protocol_bytes = (
        json.dumps(public_protocol_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    protocol_path = isolated_dir / "frozen_protocol.json"
    audit_common._atomic_write_bytes(protocol_path, protocol_bytes)
    protocol_file_sha = audit_common.sha256_bytes(protocol_bytes)

    default_sources = {
        "protocol_sha256": frozen.protocol_sha256,
        "initial_judgment_lock": validated_lock.lock_seal_sha256,
    }
    prov_path = isolated_dir / "decision_trial_provenance.json"
    audit_common.write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="blind_trial_setup",
        source_sha256=source_sha256 or default_sources,
        outputs={
            "blind_review_sheet.tsv": blind_sha,
            "frozen_protocol.json": protocol_file_sha,
            "external_crosswalk": crosswalk_sha,
        },
        denominators={
            "tasks": len(frozen.tasks),
            "participants": len(set(participants)),
            "arms": len(frozen.arms),
            "assignments": len(assignments),
            "replicates_per_cell": replicates_per_cell,
        },
        extra={
            "blind_locked": True,
            "seed": seed,
            "arms": list(frozen.arms),
            "time_budget_seconds": frozen.time_budget_seconds,
            "data_cutoff": frozen.data_cutoff,
            "primary_endpoints": list(frozen.primary_endpoints),
        },
    )

    return {
        "output_dir": isolated_dir,
        "blind_review_sheet_path": blind_sheet_path,
        "frozen_protocol_path": protocol_path,
        "provenance_path": prov_path,
        "crosswalk_path": written_crosswalk,
        "crosswalk_sha256": crosswalk_sha,
        "protocol_sha256": frozen.protocol_sha256,
        "lock_seal_sha256": validated_lock.lock_seal_sha256,
        "assignments": assignments,
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze decision trial protocol, verify locked initial judgments, perform "
            "non-repeating seeded arm assignment, write external private crosswalk, "
            "and emit blinded review sheets."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        required=True,
        help="Path to frozen trial protocol JSON.",
    )
    parser.add_argument(
        "--initial-judgments",
        type=Path,
        required=True,
        help="Path to locked initial judgments JSON.",
    )
    parser.add_argument(
        "--participants",
        type=Path,
        required=True,
        help="Path to JSON array of participant IDs.",
    )
    parser.add_argument(
        "--crosswalk-path",
        type=Path,
        required=True,
        help="External (out-of-repo) private crosswalk JSON path (created 0600 inside 0700 dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (external or local_exports/decision-trial/<run>).",
    )
    parser.add_argument(
        "--session-records",
        type=Path,
        default=None,
        help="Optional JSON list of session logs (timeouts, missing flags, elapsed times, evidence IDs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic assignment seed.",
    )
    parser.add_argument(
        "--replicates-per-cell",
        type=int,
        default=1,
        help="Number of distinct participants per (task_id, arm).",
    )
    parser.add_argument(
        "--require-all-arms-per-participant",
        action="store_true",
        help="Fail unless every participant is assigned to every arm without repeating tasks.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    protocol_path = Path(args.protocol)
    judgments_path = Path(args.initial_judgments)
    participants_path = Path(args.participants)
    input_paths = [protocol_path, judgments_path, participants_path]
    source_sha256: dict[str, Path] = {
        "protocol": protocol_path,
        "initial_judgments": judgments_path,
        "participants": participants_path,
    }
    session_records = None
    if args.session_records is not None:
        session_path = Path(args.session_records)
        input_paths.append(session_path)
        source_sha256["session_records"] = session_path
        session_records = _load_json(session_path)

    participants_raw = _load_json(participants_path)
    if not isinstance(participants_raw, list):
        raise ValueError("participants file must be a JSON array.")

    export_decision_trial(
        _load_json(protocol_path),
        _load_json(judgments_path),
        participants_raw,
        output_dir=args.output_dir,
        crosswalk_path=args.crosswalk_path,
        seed=args.seed,
        replicates_per_cell=args.replicates_per_cell,
        require_all_arms_per_participant=args.require_all_arms_per_participant,
        session_records=session_records,
        input_paths=input_paths,
        source_sha256=source_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
