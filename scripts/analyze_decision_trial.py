#!/usr/bin/env python3
"""Unblinding verification and directional transition analysis for blinded decision trials.

Requires a locked external crosswalk (0600/0700 private permissions) and locked
initial judgments; blocks primary analysis on unlocked blinds, tampered initial
judgments, post-hoc input_sha256 swaps, or unequal budget caps; isolates unmatched
records; reports all transition directions (fixed, regressed, stayed_correct,
stayed_wrong, unadjudicated, missing) alongside incremental time/cost and
task/participant-clustered comparisons against time_matched_second_thought.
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
import sys
from typing import Any

if __package__ in {None, ""}:
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common


SCHEMA_VERSION = 1
RULE_VERSION = "decision-trial-analysis-v1"
OUTPUT_TOPIC = "decision-trial-analysis"
BASELINE_ARM = "time_matched_second_thought"
DEFAULT_BOOTSTRAP_SEED = 20260714
DEFAULT_BOOTSTRAP_REPS = 2000

VALID_TRANSITIONS: tuple[str, ...] = (
    "fixed",
    "regressed",
    "stayed_correct",
    "stayed_wrong",
    "unadjudicated",
    "missing",
    "excluded_over_budget",
)

ITEM_OUTCOMES_COLUMNS: tuple[str, ...] = (
    "blind_assignment_id",
    "task_id",
    "participant_id",
    "arm",
    "model_identity",
    "input_sha256",
    "initial_judgment_sha256",
    "initial_correct",
    "final_correct",
    "transition",
    "net_delta",
    "adjudication_status",
    "record_status",
    "timeout_flag",
    "missing_record_flag",
    "over_budget_flag",
    "incremental_time_seconds",
    "incremental_cost",
    "elapsed_seconds",
)

ARM_SUMMARY_COLUMNS: tuple[str, ...] = (
    "arm",
    "assigned_n",
    "matched_n",
    "adjudicated_n",
    "fixed",
    "regressed",
    "stayed_correct",
    "stayed_wrong",
    "unadjudicated",
    "missing",
    "timeout_count",
    "over_budget_count",
    "net_improvement",
    "net_improvement_rate",
    "initial_accuracy",
    "final_accuracy",
    "time_observation_n",
    "mean_incremental_time_seconds",
    "total_incremental_time_seconds",
    "cost_observation_n",
    "mean_incremental_cost",
    "total_incremental_cost",
)

CLUSTERED_COMPARISON_COLUMNS: tuple[str, ...] = (
    "arm",
    "baseline_arm",
    "arm_adjudicated_n",
    "baseline_adjudicated_n",
    "arm_net_improvement",
    "baseline_net_improvement",
    "arm_net_improvement_rate",
    "baseline_net_improvement_rate",
    "n_common_tasks",
    "n_task_clusters_arm",
    "n_task_clusters_baseline",
    "task_clustered_delta",
    "task_clustered_se",
    "task_clustered_ci_low",
    "task_clustered_ci_high",
    "task_clustered_final_acc_delta",
    "participant_cluster_mode",
    "n_common_participants",
    "n_participant_clusters_arm",
    "n_participant_clusters_baseline",
    "participant_clustered_delta",
    "participant_clustered_se",
    "participant_clustered_ci_low",
    "participant_clustered_ci_high",
    "bootstrap_reps",
    "bootstrap_seed",
)

UNMATCHED_COLUMNS: tuple[str, ...] = (
    "side",
    "status",
    "unmatched_reason",
    "task_id",
    "participant_id",
    "blind_assignment_id",
    "details",
)

_FORBIDDEN_TIMING_INFERENCE_KEYS: frozenset[str] = frozenset(
    {
        "infer_historical_first_submission_timing",
        "inferred_historical_first_submission_seconds",
        "historical_first_submission_timing_inferred",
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


def _parse_optional_bool(value: Any, *, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        raise ValueError(f"Invalid boolean numeric value in {field!r}: {value!r}")
    text = str(value).strip().lower()
    if text in {"", "na", "n/a", "nan", "none", "null", "unadjudicated", "unverified", "missing"}:
        return None
    if text in {"true", "t", "1", "yes", "y", "correct", "right"}:
        return True
    if text in {"false", "f", "0", "no", "n", "incorrect", "wrong"}:
        return False
    raise ValueError(f"Invalid boolean value in {field!r}: {value!r}")


def _parse_flag_bool(value: Any, *, field: str, default: bool = False) -> bool:
    parsed = _parse_optional_bool(value, field=field)
    return default if parsed is None else parsed


def _parse_optional_finite_float(value: Any, *, field: str) -> float | None:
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
        raise ValueError(f"Field {field!r} must be a finite float.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Field {field!r} must be finite (no NaN/Inf).")
    return parsed


def _compute_initial_judgment_sha256(
    *,
    task_id: str,
    participant_id: str,
    input_sha256: str,
    initial_judgment: str,
) -> str:
    return audit_common.canonical_json_digest(
        {
            "task_id": task_id,
            "participant_id": participant_id,
            "input_sha256": audit_common.validate_sha256_hex(input_sha256),
            "initial_judgment": initial_judgment,
        }
    )


def _compute_lock_seal_sha256(
    *,
    protocol_sha256: str,
    records: Sequence[Mapping[str, str]],
) -> str:
    return audit_common.canonical_json_digest(
        {
            "schema_version": 1,
            "locked": True,
            "protocol_sha256": audit_common.validate_sha256_hex(protocol_sha256),
            "records": [
                {
                    "task_id": rec["task_id"],
                    "participant_id": rec["participant_id"],
                    "input_sha256": rec["input_sha256"],
                    "initial_judgment_sha256": rec["initial_judgment_sha256"],
                }
                for rec in sorted(records, key=lambda r: (r["task_id"], r["participant_id"]))
            ],
        }
    )


@dataclass(frozen=True)
class CrosswalkEntry:
    """Validated entry from the locked external assignment crosswalk."""

    blind_assignment_id: str
    task_id: str
    participant_id: str
    arm: str
    model_identity: str
    input_sha256: str
    initial_judgment_sha256: str
    lock_seal_sha256: str


@dataclass(frozen=True)
class ValidatedCrosswalk:
    """Locked external trial crosswalk."""

    protocol_id: str
    protocol_sha256: str
    lock_seal_sha256: str
    time_budget_seconds: float
    tool_budget: dict[str, Any]
    arms: tuple[str, ...]
    entries: tuple[CrosswalkEntry, ...]


@dataclass(frozen=True)
class TrialOutcomeRecord:
    """Validated trial outcome & adjudication row prior to unblinding join."""

    task_id: str
    participant_id: str
    blind_assignment_id: str
    input_sha256: str
    initial_judgment: str
    initial_judgment_sha256: str
    initial_correct: bool | None
    final_correct: bool | None
    adjudication_status: str
    record_status: str
    timeout_flag: bool
    missing_record_flag: bool
    over_budget_flag: bool
    budget_cap_seconds: float | None
    elapsed_seconds: float | None
    tool_calls_used: float | None
    incremental_time_seconds: float | None
    incremental_cost: float | None


def load_and_validate_crosswalk(
    crosswalk_path: Path,
    *,
    require_private_permissions: bool = True,
    frozen_protocol: Mapping[str, Any] | None = None,
    initial_lock: Mapping[str, Any] | None = None,
) -> ValidatedCrosswalk:
    """Load and verify the locked external crosswalk before any primary analysis."""
    validated_path = audit_common.validate_external_secret_path(
        crosswalk_path,
        must_exist=True,
        require_private_permissions=require_private_permissions,
    )
    payload = json.loads(validated_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Crosswalk payload must be a JSON object.")

    if payload.get("blind_locked") is not True:
        raise ValueError(
            "Primary analysis blocked: blinding record is unlocked (blind_locked must be True)."
        )

    protocol_id = _clean_required_str(payload.get("protocol_id"), field="crosswalk.protocol_id")
    protocol_sha = audit_common.validate_sha256_hex(str(payload.get("protocol_sha256", "")))
    lock_seal_sha = audit_common.validate_sha256_hex(str(payload.get("lock_seal_sha256", "")))
    time_budget = _parse_optional_finite_float(
        payload.get("time_budget_seconds"), field="crosswalk.time_budget_seconds"
    )
    if time_budget is None or time_budget <= 0:
        raise ValueError("Crosswalk time_budget_seconds must be > 0.")

    tool_budget = payload.get("tool_budget")
    if not isinstance(tool_budget, Mapping) or not tool_budget:
        raise ValueError("Crosswalk tool_budget must be a non-empty mapping.")
    arms_raw = payload.get("arms")
    if not isinstance(arms_raw, Sequence) or isinstance(arms_raw, (str, bytes)) or not arms_raw:
        raise ValueError("Crosswalk arms must be a non-empty sequence.")
    arms = tuple(_clean_required_str(a, field="crosswalk.arms") for a in arms_raw)

    raw_assignments = payload.get("assignments")
    if (
        not isinstance(raw_assignments, Sequence)
        or isinstance(raw_assignments, (str, bytes))
        or not raw_assignments
    ):
        raise ValueError("Crosswalk must contain a non-empty 'assignments' list.")

    entries: list[CrosswalkEntry] = []
    seen_pairs: set[tuple[str, str]] = set()
    seen_blind_ids: set[str] = set()
    for row in raw_assignments:
        if not isinstance(row, Mapping):
            raise ValueError("Each crosswalk assignment must be a mapping.")
        blind_id = _clean_required_str(row.get("blind_assignment_id"), field="blind_assignment_id")
        task_id = _clean_required_str(row.get("task_id"), field="task_id")
        participant_id = _clean_required_str(row.get("participant_id"), field="participant_id")
        arm = _clean_required_str(row.get("arm"), field="arm")
        if arm not in arms:
            raise ValueError(f"Crosswalk arm {arm!r} is not declared in crosswalk.arms.")
        input_sha = audit_common.validate_sha256_hex(str(row.get("input_sha256", "")))
        init_sha = audit_common.validate_sha256_hex(str(row.get("initial_judgment_sha256", "")))
        row_seal = audit_common.validate_sha256_hex(str(row.get("lock_seal_sha256", lock_seal_sha)))
        if row_seal != lock_seal_sha:
            raise ValueError("Crosswalk entry lock_seal_sha256 disagrees with crosswalk header.")
        if (task_id, participant_id) in seen_pairs:
            raise ValueError(f"Duplicate (task_id, participant_id) in crosswalk: {(task_id, participant_id)!r}")
        if blind_id in seen_blind_ids:
            raise ValueError(f"Duplicate blind_assignment_id in crosswalk: {blind_id!r}")
        seen_pairs.add((task_id, participant_id))
        seen_blind_ids.add(blind_id)
        entries.append(
            CrosswalkEntry(
                blind_assignment_id=blind_id,
                task_id=task_id,
                participant_id=participant_id,
                arm=arm,
                model_identity=_clean_optional_str(row.get("model_identity")),
                input_sha256=input_sha,
                initial_judgment_sha256=init_sha,
                lock_seal_sha256=row_seal,
            )
        )

    if frozen_protocol is not None:
        if frozen_protocol.get("blind_locked") is False:
            raise ValueError("Primary analysis blocked: frozen_protocol indicates blind_locked=False.")
        proto_sha_check = _clean_optional_str(frozen_protocol.get("protocol_sha256"))
        if proto_sha_check and proto_sha_check != protocol_sha:
            raise ValueError(
                f"Post-hoc protocol mismatch: expected {protocol_sha}, got {proto_sha_check}."
            )
        proto_time = _parse_optional_finite_float(
            frozen_protocol.get("time_budget_seconds"), field="frozen_protocol.time_budget_seconds"
        )
        if proto_time is not None and proto_time != time_budget:
            raise ValueError(
                f"Budget cap mismatch between crosswalk ({time_budget}) and protocol ({proto_time})."
            )
        if isinstance(frozen_protocol.get("tasks"), Sequence):
            task_digests = {
                _clean_required_str(t.get("task_id"), field="task.task_id"): audit_common.validate_sha256_hex(
                    str(t.get("input_sha256", ""))
                )
                for t in frozen_protocol["tasks"]
                if isinstance(t, Mapping)
            }
            for entry in entries:
                expected_digest = task_digests.get(entry.task_id)
                if expected_digest is not None and expected_digest != entry.input_sha256:
                    raise ValueError(
                        f"Post-hoc input swap detected for task {entry.task_id!r}: "
                        f"crosswalk={entry.input_sha256}, protocol={expected_digest}."
                    )

    if initial_lock is not None:
        if initial_lock.get("locked") is not True:
            raise ValueError(
                "Primary analysis blocked: initial_judgments bundle is unlocked (locked != True)."
            )
        lock_proto_sha = audit_common.validate_sha256_hex(
            str(initial_lock.get("protocol_sha256", protocol_sha))
        )
        if lock_proto_sha != protocol_sha:
            raise ValueError("Initial judgment lock protocol_sha256 does not match crosswalk.")
        raw_recs = initial_lock.get("records")
        if not isinstance(raw_recs, Sequence) or isinstance(raw_recs, (str, bytes)) or not raw_recs:
            raise ValueError("Initial judgment lock records cannot be empty.")
        verified_recs: list[dict[str, str]] = []
        lock_by_pair: dict[tuple[str, str], str] = {}
        for rec in raw_recs:
            if not isinstance(rec, Mapping):
                raise ValueError("Initial judgment lock record must be a mapping.")
            t_id = _clean_required_str(rec.get("task_id"), field="initial_lock.task_id")
            p_id = _clean_required_str(rec.get("participant_id"), field="initial_lock.participant_id")
            in_sha = audit_common.validate_sha256_hex(str(rec.get("input_sha256", "")))
            init_text = _clean_required_str(
                rec.get("initial_judgment"), field="initial_lock.initial_judgment"
            )
            init_sha = audit_common.validate_sha256_hex(str(rec.get("initial_judgment_sha256", "")))
            recomputed = _compute_initial_judgment_sha256(
                task_id=t_id,
                participant_id=p_id,
                input_sha256=in_sha,
                initial_judgment=init_text,
            )
            if recomputed != init_sha:
                raise ValueError(
                    f"Tampered initial judgment detected in lock bundle for {(t_id, p_id)!r}."
                )
            verified_recs.append(
                {
                    "task_id": t_id,
                    "participant_id": p_id,
                    "input_sha256": in_sha,
                    "initial_judgment_sha256": init_sha,
                }
            )
            lock_by_pair[(t_id, p_id)] = init_sha
        recomputed_seal = _compute_lock_seal_sha256(
            protocol_sha256=lock_proto_sha,
            records=verified_recs,
        )
        supplied_seal = audit_common.validate_sha256_hex(str(initial_lock.get("lock_seal_sha256", "")))
        if recomputed_seal != supplied_seal or supplied_seal != lock_seal_sha:
            raise ValueError(
                "Primary analysis blocked: initial judgment lock seal tampered or mismatched."
            )
        for entry in entries:
            locked_sha = lock_by_pair.get((entry.task_id, entry.participant_id))
            if locked_sha != entry.initial_judgment_sha256:
                raise ValueError(
                    f"Tampered initial judgment digest for {(entry.task_id, entry.participant_id)!r}."
                )

    return ValidatedCrosswalk(
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha,
        lock_seal_sha256=lock_seal_sha,
        time_budget_seconds=time_budget,
        tool_budget=dict(tool_budget),
        arms=arms,
        entries=tuple(entries),
    )


def validate_outcome_records(
    raw_records: Sequence[Mapping[str, Any]],
) -> list[TrialOutcomeRecord]:
    """Validate outcome/adjudication records using stdlib primitives only."""
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
        raise ValueError("outcome_records must be a sequence of mappings.")

    validated: list[TrialOutcomeRecord] = []
    seen_pairs: set[tuple[str, str]] = set()
    for entry in raw_records:
        if not isinstance(entry, Mapping):
            raise ValueError("Each outcome record must be a mapping.")
        for forbidden_key in _FORBIDDEN_TIMING_INFERENCE_KEYS:
            if entry.get(forbidden_key) not in (None, False, "", 0):
                raise ValueError(
                    "Prohibited operation: inferring historical first-submission timing "
                    f"from new trial data ({forbidden_key!r}) is not permitted."
                )

        if entry.get("blind_locked") is False:
            raise ValueError("Primary analysis blocked: outcome record reports blind_locked=False.")

        task_id = _clean_required_str(entry.get("task_id"), field="task_id")
        participant_id = _clean_required_str(entry.get("participant_id"), field="participant_id")
        pair = (task_id, participant_id)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate outcome record for (task_id, participant_id)={pair!r}.")
        seen_pairs.add(pair)

        blind_id = _clean_optional_str(entry.get("blind_assignment_id"))
        input_sha = _clean_optional_str(entry.get("input_sha256"))
        if input_sha:
            input_sha = audit_common.validate_sha256_hex(input_sha)
        init_text = _clean_optional_str(entry.get("initial_judgment"))
        init_sha = _clean_optional_str(entry.get("initial_judgment_sha256"))
        if init_sha:
            init_sha = audit_common.validate_sha256_hex(init_sha)

        initial_correct = _parse_optional_bool(
            entry.get("initial_correct", entry.get("adjudicated_initial_correct")),
            field="initial_correct",
        )
        final_correct = _parse_optional_bool(
            entry.get("final_correct", entry.get("adjudicated_final_correct")),
            field="final_correct",
        )
        raw_adj_status = _clean_optional_str(entry.get("adjudication_status")).lower()
        raw_rec_status = _clean_optional_str(entry.get("record_status")).lower()
        timeout_flag = _parse_flag_bool(entry.get("timeout_flag"), field="timeout_flag", default=False)
        missing_flag = _parse_flag_bool(
            entry.get("missing_record_flag"), field="missing_record_flag", default=False
        )
        over_budget_flag = _parse_flag_bool(
            entry.get("over_budget_flag", entry.get("over_budget")),
            field="over_budget_flag",
            default=False,
        )
        budget_cap = _parse_optional_finite_float(
            entry.get("budget_cap_seconds", entry.get("time_budget_seconds")),
            field="budget_cap_seconds",
        )
        elapsed = _parse_optional_finite_float(
            entry.get("elapsed_seconds"), field="elapsed_seconds"
        )
        tool_calls = _parse_optional_finite_float(
            entry.get("tool_calls_used"), field="tool_calls_used"
        )
        inc_time = _parse_optional_finite_float(
            entry.get("incremental_time_seconds"), field="incremental_time_seconds"
        )
        if inc_time is None:
            init_time = _parse_optional_finite_float(
                entry.get("initial_time_seconds"), field="initial_time_seconds"
            )
            final_time = _parse_optional_finite_float(
                entry.get("final_time_seconds"), field="final_time_seconds"
            )
            if init_time is not None and final_time is not None:
                inc_time = final_time - init_time
            elif elapsed is not None:
                inc_time = elapsed

        inc_cost = _parse_optional_finite_float(
            entry.get("incremental_cost"), field="incremental_cost"
        )
        if inc_cost is None:
            init_cost = _parse_optional_finite_float(
                entry.get("initial_cost"), field="initial_cost"
            )
            final_cost = _parse_optional_finite_float(
                entry.get("final_cost"), field="final_cost"
            )
            if init_cost is not None and final_cost is not None:
                inc_cost = final_cost - init_cost
            else:
                total_cost = _parse_optional_finite_float(entry.get("cost"), field="cost")
                if total_cost is not None:
                    inc_cost = total_cost

        validated.append(
            TrialOutcomeRecord(
                task_id=task_id,
                participant_id=participant_id,
                blind_assignment_id=blind_id,
                input_sha256=input_sha,
                initial_judgment=init_text,
                initial_judgment_sha256=init_sha,
                initial_correct=initial_correct,
                final_correct=final_correct,
                adjudication_status=raw_adj_status,
                record_status=raw_rec_status,
                timeout_flag=timeout_flag,
                missing_record_flag=missing_flag,
                over_budget_flag=over_budget_flag,
                budget_cap_seconds=budget_cap,
                elapsed_seconds=elapsed,
                tool_calls_used=tool_calls,
                incremental_time_seconds=inc_time,
                incremental_cost=inc_cost,
            )
        )

    return validated


def _derive_seed(base_seed: int, *parts: str) -> int:
    token = "|".join([str(base_seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _paired_cluster_bootstrap_ci(
    cluster_diffs: Sequence[float],
    *,
    seed: int,
    reps: int,
) -> tuple[float, float, float]:
    """Return (se, ci_low, ci_high) via deterministic cluster bootstrap."""
    n = len(cluster_diffs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    import numpy as np

    arr = np.asarray(cluster_diffs, dtype=float)
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return se, float(ci_low), float(ci_high)


def _independent_cluster_bootstrap_ci(
    arm_cluster_means: Sequence[float],
    base_cluster_means: Sequence[float],
    *,
    seed: int,
    reps: int,
) -> tuple[float, float, float]:
    """Return (se, ci_low, ci_high) for independent arm vs baseline clusters."""
    na = len(arm_cluster_means)
    nb = len(base_cluster_means)
    if na == 0 or nb == 0:
        return float("nan"), float("nan"), float("nan")
    import numpy as np

    arr_a = np.asarray(arm_cluster_means, dtype=float)
    arr_b = np.asarray(base_cluster_means, dtype=float)
    var_a = float(np.var(arr_a, ddof=1) / na) if na > 1 else float("nan")
    var_b = float(np.var(arr_b, ddof=1) / nb) if nb > 1 else float("nan")
    se = math.sqrt(var_a + var_b) if (math.isfinite(var_a) and math.isfinite(var_b)) else float("nan")

    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, na, size=(reps, na))
    idx_b = rng.integers(0, nb, size=(reps, nb))
    boot_deltas = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    return se, float(ci_low), float(ci_high)


def _classify_transition(
    rec: TrialOutcomeRecord | None,
    *,
    time_budget_seconds: float,
    max_tool_calls: float | None,
) -> tuple[str, float | None, bool, str]:
    """Classify a matched assigned item into a mutually exclusive transition bucket."""
    if rec is None:
        return "missing", None, False, audit_common.STATUS_NOT_MEASURED

    if rec.missing_record_flag or rec.record_status in {"missing", audit_common.STATUS_NOT_MEASURED}:
        return "missing", None, False, audit_common.STATUS_NOT_MEASURED

    over_budget = rec.over_budget_flag
    if rec.elapsed_seconds is not None and rec.elapsed_seconds > time_budget_seconds + 1e-9:
        over_budget = True
    if max_tool_calls is not None and rec.tool_calls_used is not None and rec.tool_calls_used > max_tool_calls:
        over_budget = True
    if over_budget:
        return "excluded_over_budget", None, True, "over_budget"

    non_scorable_adj = (
        rec.adjudication_status in audit_common.NON_SCORABLE_STATUSES
        or rec.record_status in audit_common.NON_SCORABLE_STATUSES
    )
    if non_scorable_adj or rec.initial_correct is None or rec.final_correct is None:
        status_label = (
            rec.adjudication_status
            or rec.record_status
            or audit_common.STATUS_UNADJUDICATED
        )
        return "unadjudicated", None, False, status_label

    if not rec.initial_correct and rec.final_correct:
        return "fixed", 1.0, False, audit_common.STATUS_VERIFIED
    if rec.initial_correct and not rec.final_correct:
        return "regressed", -1.0, False, audit_common.STATUS_VERIFIED
    if rec.initial_correct and rec.final_correct:
        return "stayed_correct", 0.0, False, audit_common.STATUS_VERIFIED
    return "stayed_wrong", 0.0, False, audit_common.STATUS_VERIFIED


def analyze_decision_trial(
    outcome_records: Sequence[Mapping[str, Any]],
    *,
    crosswalk_path: Path,
    frozen_protocol: Mapping[str, Any] | None = None,
    initial_lock: Mapping[str, Any] | None = None,
    require_private_permissions: bool = True,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> dict[str, Any]:
    """Unblind trial outcomes, verify cryptographic seals, and compute clustered summaries."""
    import pandas as pd

    if isinstance(bootstrap_reps, bool) or bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be >= 1.")

    crosswalk = load_and_validate_crosswalk(
        crosswalk_path,
        require_private_permissions=require_private_permissions,
        frozen_protocol=frozen_protocol,
        initial_lock=initial_lock,
    )
    validated_outcomes = validate_outcome_records(outcome_records)

    max_tool_calls_raw = crosswalk.tool_budget.get("max_tool_calls")
    max_tool_calls = (
        float(max_tool_calls_raw)
        if isinstance(max_tool_calls_raw, (int, float)) and not isinstance(max_tool_calls_raw, bool)
        else None
    )

    crosswalk_by_pair: dict[tuple[str, str], CrosswalkEntry] = {
        (entry.task_id, entry.participant_id): entry for entry in crosswalk.entries
    }
    outcome_by_pair: dict[tuple[str, str], TrialOutcomeRecord] = {}
    unmatched_rows: list[dict[str, Any]] = []

    for rec in validated_outcomes:
        pair = (rec.task_id, rec.participant_id)
        entry = crosswalk_by_pair.get(pair)
        if entry is None:
            unmatched_rows.append(
                {
                    "side": "right_outcome_not_in_crosswalk",
                    "status": audit_common.STATUS_UNMATCHED,
                    "unmatched_reason": "pair_not_in_crosswalk",
                    "task_id": rec.task_id,
                    "participant_id": rec.participant_id,
                    "blind_assignment_id": rec.blind_assignment_id,
                    "details": "Outcome record isolated; not present in locked crosswalk.",
                }
            )
            continue

        if rec.blind_assignment_id and rec.blind_assignment_id != entry.blind_assignment_id:
            unmatched_rows.append(
                {
                    "side": "right_blind_id_mismatch",
                    "status": audit_common.STATUS_UNMATCHED,
                    "unmatched_reason": "blind_assignment_id_mismatch",
                    "task_id": rec.task_id,
                    "participant_id": rec.participant_id,
                    "blind_assignment_id": rec.blind_assignment_id,
                    "details": f"expected={entry.blind_assignment_id}",
                }
            )
            continue

        # Integrity gates: block primary analysis on post-hoc input swap, budget cap drift,
        # or tampered initial judgment.
        if rec.input_sha256 and rec.input_sha256 != entry.input_sha256:
            raise ValueError(
                f"Primary analysis blocked: post-hoc input_sha256 swap for {pair!r} "
                f"(expected {entry.input_sha256}, got {rec.input_sha256})."
            )
        if rec.budget_cap_seconds is not None and rec.budget_cap_seconds != crosswalk.time_budget_seconds:
            raise ValueError(
                f"Primary analysis blocked: budget_cap mismatch for {pair!r} "
                f"(expected {crosswalk.time_budget_seconds}, got {rec.budget_cap_seconds})."
            )
        if rec.initial_judgment_sha256 and rec.initial_judgment_sha256 != entry.initial_judgment_sha256:
            raise ValueError(
                f"Primary analysis blocked: tampered initial_judgment_sha256 for {pair!r} "
                f"(expected {entry.initial_judgment_sha256}, got {rec.initial_judgment_sha256})."
            )
        if rec.initial_judgment:
            recomputed_init = _compute_initial_judgment_sha256(
                task_id=rec.task_id,
                participant_id=rec.participant_id,
                input_sha256=entry.input_sha256,
                initial_judgment=rec.initial_judgment,
            )
            if recomputed_init != entry.initial_judgment_sha256:
                raise ValueError(
                    f"Primary analysis blocked: initial_judgment text tampered after sealing for {pair!r}."
                )

        outcome_by_pair[pair] = rec

    item_rows: list[dict[str, Any]] = []
    for entry in sorted(crosswalk.entries, key=lambda e: (e.arm, e.task_id, e.participant_id)):
        pair = (entry.task_id, entry.participant_id)
        rec = outcome_by_pair.get(pair)
        if rec is None:
            unmatched_rows.append(
                {
                    "side": "left_crosswalk_without_outcome",
                    "status": audit_common.STATUS_UNMATCHED,
                    "unmatched_reason": "missing_outcome_record",
                    "task_id": entry.task_id,
                    "participant_id": entry.participant_id,
                    "blind_assignment_id": entry.blind_assignment_id,
                    "details": f"arm={entry.arm}",
                }
            )

        transition, net_delta, over_budget, adj_status = _classify_transition(
            rec,
            time_budget_seconds=crosswalk.time_budget_seconds,
            max_tool_calls=max_tool_calls,
        )
        item_rows.append(
            {
                "blind_assignment_id": entry.blind_assignment_id,
                "task_id": entry.task_id,
                "participant_id": entry.participant_id,
                "arm": entry.arm,
                "model_identity": entry.model_identity,
                "input_sha256": entry.input_sha256,
                "initial_judgment_sha256": entry.initial_judgment_sha256,
                "initial_correct": rec.initial_correct if rec is not None else None,
                "final_correct": rec.final_correct if rec is not None else None,
                "transition": transition,
                "net_delta": net_delta,
                "adjudication_status": adj_status,
                "record_status": (
                    rec.record_status or adj_status
                    if rec is not None
                    else audit_common.STATUS_NOT_MEASURED
                ),
                "timeout_flag": rec.timeout_flag if rec is not None else False,
                "missing_record_flag": (
                    True if rec is None or transition == "missing" else rec.missing_record_flag
                ),
                "over_budget_flag": over_budget,
                "incremental_time_seconds": rec.incremental_time_seconds if rec is not None else None,
                "incremental_cost": rec.incremental_cost if rec is not None else None,
                "elapsed_seconds": rec.elapsed_seconds if rec is not None else None,
            }
        )

    arm_summary_rows: list[dict[str, Any]] = []
    adjudicated_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in crosswalk.arms}
    for arm in crosswalk.arms:
        arm_items = [r for r in item_rows if r["arm"] == arm]
        counts = Counter(r["transition"] for r in arm_items)
        fixed = counts["fixed"]
        regressed = counts["regressed"]
        stayed_correct = counts["stayed_correct"]
        stayed_wrong = counts["stayed_wrong"]
        unadjudicated = counts["unadjudicated"]
        missing = counts["missing"]
        over_budget_count = counts["excluded_over_budget"]
        adjudicated_n = fixed + regressed + stayed_correct + stayed_wrong
        matched_n = sum(
            1 for r in arm_items if (r["task_id"], r["participant_id"]) in outcome_by_pair
        )
        timeout_count = sum(1 for r in arm_items if r["timeout_flag"])
        net_imp = fixed - regressed

        if adjudicated_n > 0:
            net_rate = net_imp / adjudicated_n
            init_acc = (regressed + stayed_correct) / adjudicated_n
            final_acc = (fixed + stayed_correct) / adjudicated_n
        else:
            net_rate = float("nan")
            init_acc = float("nan")
            final_acc = float("nan")

        times = [
            float(r["incremental_time_seconds"])
            for r in arm_items
            if r["incremental_time_seconds"] is not None
        ]
        costs = [
            float(r["incremental_cost"])
            for r in arm_items
            if r["incremental_cost"] is not None
        ]

        arm_summary_rows.append(
            {
                "arm": arm,
                "assigned_n": len(arm_items),
                "matched_n": matched_n,
                "adjudicated_n": adjudicated_n,
                "fixed": fixed,
                "regressed": regressed,
                "stayed_correct": stayed_correct,
                "stayed_wrong": stayed_wrong,
                "unadjudicated": unadjudicated,
                "missing": missing,
                "timeout_count": timeout_count,
                "over_budget_count": over_budget_count,
                "net_improvement": net_imp,
                "net_improvement_rate": net_rate,
                "initial_accuracy": init_acc,
                "final_accuracy": final_acc,
                "time_observation_n": len(times),
                "mean_incremental_time_seconds": (sum(times) / len(times)) if times else float("nan"),
                "total_incremental_time_seconds": sum(times) if times else float("nan"),
                "cost_observation_n": len(costs),
                "mean_incremental_cost": (sum(costs) / len(costs)) if costs else float("nan"),
                "total_incremental_cost": sum(costs) if costs else float("nan"),
            }
        )
        adjudicated_by_arm[arm] = [
            r for r in arm_items if r["transition"] in {"fixed", "regressed", "stayed_correct", "stayed_wrong"}
        ]

    # Clustered comparisons against time_matched_second_thought
    comparison_rows: list[dict[str, Any]] = []
    if BASELINE_ARM in crosswalk.arms:
        base_items = adjudicated_by_arm[BASELINE_ARM]
        base_by_task: dict[str, list[float]] = {}
        base_final_by_task: dict[str, list[float]] = {}
        base_by_part: dict[str, list[float]] = {}
        for r in base_items:
            base_by_task.setdefault(r["task_id"], []).append(float(r["net_delta"]))
            base_final_by_task.setdefault(r["task_id"], []).append(1.0 if r["final_correct"] else 0.0)
            base_by_part.setdefault(r["participant_id"], []).append(float(r["net_delta"]))

        base_net = sum(float(r["net_delta"]) for r in base_items)
        base_rate = base_net / len(base_items) if base_items else float("nan")

        for arm in crosswalk.arms:
            if arm == BASELINE_ARM:
                continue
            arm_items = adjudicated_by_arm[arm]
            arm_net = sum(float(r["net_delta"]) for r in arm_items)
            arm_rate = arm_net / len(arm_items) if arm_items else float("nan")

            arm_by_task: dict[str, list[float]] = {}
            arm_final_by_task: dict[str, list[float]] = {}
            arm_by_part: dict[str, list[float]] = {}
            for r in arm_items:
                arm_by_task.setdefault(r["task_id"], []).append(float(r["net_delta"]))
                arm_final_by_task.setdefault(r["task_id"], []).append(1.0 if r["final_correct"] else 0.0)
                arm_by_part.setdefault(r["participant_id"], []).append(float(r["net_delta"]))

            common_tasks = sorted(set(arm_by_task) & set(base_by_task))
            task_diffs = [
                (sum(arm_by_task[t]) / len(arm_by_task[t])) - (sum(base_by_task[t]) / len(base_by_task[t]))
                for t in common_tasks
            ]
            task_final_diffs = [
                (sum(arm_final_by_task[t]) / len(arm_final_by_task[t]))
                - (sum(base_final_by_task[t]) / len(base_final_by_task[t]))
                for t in common_tasks
            ]
            task_delta = sum(task_diffs) / len(task_diffs) if task_diffs else float("nan")
            task_final_delta = (
                sum(task_final_diffs) / len(task_final_diffs) if task_final_diffs else float("nan")
            )
            task_se, task_ci_low, task_ci_high = _paired_cluster_bootstrap_ci(
                task_diffs,
                seed=_derive_seed(bootstrap_seed, arm, "task"),
                reps=bootstrap_reps,
            )

            common_parts = sorted(set(arm_by_part) & set(base_by_part))
            if common_parts:
                part_mode = "paired_crossover"
                part_diffs = [
                    (sum(arm_by_part[p]) / len(arm_by_part[p])) - (sum(base_by_part[p]) / len(base_by_part[p]))
                    for p in common_parts
                ]
                part_delta = sum(part_diffs) / len(part_diffs)
                part_se, part_ci_low, part_ci_high = _paired_cluster_bootstrap_ci(
                    part_diffs,
                    seed=_derive_seed(bootstrap_seed, arm, "participant_paired"),
                    reps=bootstrap_reps,
                )
            else:
                part_mode = "independent_arms"
                arm_part_means = [
                    sum(vals) / len(vals) for _, vals in sorted(arm_by_part.items())
                ]
                base_part_means = [
                    sum(vals) / len(vals) for _, vals in sorted(base_by_part.items())
                ]
                if arm_part_means and base_part_means:
                    part_delta = (sum(arm_part_means) / len(arm_part_means)) - (
                        sum(base_part_means) / len(base_part_means)
                    )
                else:
                    part_delta = float("nan")
                part_se, part_ci_low, part_ci_high = _independent_cluster_bootstrap_ci(
                    arm_part_means,
                    base_part_means,
                    seed=_derive_seed(bootstrap_seed, arm, "participant_indep"),
                    reps=bootstrap_reps,
                )

            comparison_rows.append(
                {
                    "arm": arm,
                    "baseline_arm": BASELINE_ARM,
                    "arm_adjudicated_n": len(arm_items),
                    "baseline_adjudicated_n": len(base_items),
                    "arm_net_improvement": int(arm_net),
                    "baseline_net_improvement": int(base_net),
                    "arm_net_improvement_rate": arm_rate,
                    "baseline_net_improvement_rate": base_rate,
                    "n_common_tasks": len(common_tasks),
                    "n_task_clusters_arm": len(arm_by_task),
                    "n_task_clusters_baseline": len(base_by_task),
                    "task_clustered_delta": task_delta,
                    "task_clustered_se": task_se,
                    "task_clustered_ci_low": task_ci_low,
                    "task_clustered_ci_high": task_ci_high,
                    "task_clustered_final_acc_delta": task_final_delta,
                    "participant_cluster_mode": part_mode,
                    "n_common_participants": len(common_parts),
                    "n_participant_clusters_arm": len(arm_by_part),
                    "n_participant_clusters_baseline": len(base_by_part),
                    "participant_clustered_delta": part_delta,
                    "participant_clustered_se": part_se,
                    "participant_clustered_ci_low": part_ci_low,
                    "participant_clustered_ci_high": part_ci_high,
                    "bootstrap_reps": bootstrap_reps,
                    "bootstrap_seed": bootstrap_seed,
                }
            )

    item_df = pd.DataFrame.from_records(item_rows, columns=ITEM_OUTCOMES_COLUMNS)
    summary_df = pd.DataFrame.from_records(arm_summary_rows, columns=ARM_SUMMARY_COLUMNS)
    comparison_df = pd.DataFrame.from_records(comparison_rows, columns=CLUSTERED_COMPARISON_COLUMNS)
    unmatched_df = pd.DataFrame.from_records(unmatched_rows, columns=UNMATCHED_COLUMNS)

    total_transitions = Counter(r["transition"] for r in item_rows)
    denominators = {
        "crosswalk_assignments": len(crosswalk.entries),
        "submitted_outcomes": len(validated_outcomes),
        "matched_assigned": sum(r["matched_n"] for r in arm_summary_rows),
        "adjudicated_total": sum(r["adjudicated_n"] for r in arm_summary_rows),
        "fixed_total": total_transitions["fixed"],
        "regressed_total": total_transitions["regressed"],
        "stayed_correct_total": total_transitions["stayed_correct"],
        "stayed_wrong_total": total_transitions["stayed_wrong"],
        "unadjudicated_total": total_transitions["unadjudicated"],
        "missing_total": total_transitions["missing"],
        "over_budget_total": total_transitions["excluded_over_budget"],
        "unmatched_total": len(unmatched_rows),
    }

    return {
        "item_outcomes": item_df,
        "arm_summary": summary_df,
        "clustered_comparisons": comparison_df,
        "unmatched_records": unmatched_df,
        "denominators": denominators,
        "crosswalk": crosswalk,
    }


def export_decision_trial_analysis(
    outcome_records: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    crosswalk_path: Path,
    frozen_protocol: Mapping[str, Any] | None = None,
    initial_lock: Mapping[str, Any] | None = None,
    require_private_permissions: bool = True,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    input_paths: Sequence[Path] = (),
    source_sha256: Mapping[str, Path | str] | None = None,
) -> dict[str, Any]:
    """Run unblinding verification + analysis and write isolated TSVs and provenance."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )
    analysis = analyze_decision_trial(
        outcome_records,
        crosswalk_path=crosswalk_path,
        frozen_protocol=frozen_protocol,
        initial_lock=initial_lock,
        require_private_permissions=require_private_permissions,
        bootstrap_seed=bootstrap_seed,
        bootstrap_reps=bootstrap_reps,
    )

    output_tables = {
        "item_outcomes.tsv": analysis["item_outcomes"],
        "arm_summary.tsv": analysis["arm_summary"],
        "clustered_comparisons.tsv": analysis["clustered_comparisons"],
        "unmatched_records.tsv": analysis["unmatched_records"],
    }
    written_paths: dict[str, Path] = {}
    output_digests: dict[str, str] = {}
    for filename, frame in output_tables.items():
        dest = isolated_dir / filename
        output_digests[filename] = audit_common.write_tsv(frame, dest)
        written_paths[filename] = dest

    default_sources: dict[str, Path | str] = {
        "crosswalk": audit_common.sha256_file(crosswalk_path),
        "outcomes_payload": audit_common.canonical_json_digest(list(outcome_records)),
    }
    prov_path = isolated_dir / "decision_trial_analysis_provenance.json"
    audit_common.write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="unblinding_analysis",
        source_sha256=source_sha256 or default_sources,
        outputs=output_digests,
        denominators=analysis["denominators"],
        exclusions={
            "unadjudicated": analysis["denominators"]["unadjudicated_total"],
            "missing": analysis["denominators"]["missing_total"],
            "over_budget": analysis["denominators"]["over_budget_total"],
            "unmatched": analysis["denominators"]["unmatched_total"],
        },
        extra={
            "blind_locked": True,
            "baseline_arm": BASELINE_ARM,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_reps": bootstrap_reps,
            "historical_first_submission_timing_inferred": False,
        },
    )
    written_paths["provenance"] = prov_path
    return {
        **analysis,
        "output_dir": isolated_dir,
        "paths": written_paths,
    }


def _load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path}")
        return payload
    if suffix in {".tsv", ".csv"}:
        import pandas as pd

        sep = "\t" if suffix == ".tsv" else ","
        frame = pd.read_csv(path, sep=sep, keep_default_na=False)
        return frame.to_dict(orient="records")
    raise ValueError(f"Unsupported records format: {path.suffix}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify locked decision trial blinding and initial judgments, unblind via "
            "external private crosswalk, and compute directional + clustered summaries."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--outcomes", type=Path, required=True, help="Outcome/adjudication records (.json, .tsv, .csv).")
    parser.add_argument("--crosswalk-path", type=Path, required=True, help="External private crosswalk JSON path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output directory.")
    parser.add_argument("--frozen-protocol", type=Path, default=None, help="Optional frozen_protocol.json to cross-verify.")
    parser.add_argument("--initial-judgments", type=Path, default=None, help="Optional locked initial_judgments.json to cross-verify.")
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Cluster bootstrap seed.")
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS, help="Cluster bootstrap replicates.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    outcomes_path = Path(args.outcomes)
    crosswalk_path = Path(args.crosswalk_path)
    input_paths = [outcomes_path]
    source_sha256: dict[str, Path] = {
        "outcomes": outcomes_path,
        "crosswalk": crosswalk_path,
    }
    frozen_protocol = None
    if args.frozen_protocol is not None:
        proto_path = Path(args.frozen_protocol)
        input_paths.append(proto_path)
        source_sha256["frozen_protocol"] = proto_path
        frozen_protocol = json.loads(proto_path.read_text(encoding="utf-8"))

    initial_lock = None
    if args.initial_judgments is not None:
        lock_path = Path(args.initial_judgments)
        input_paths.append(lock_path)
        source_sha256["initial_judgments"] = lock_path
        initial_lock = json.loads(lock_path.read_text(encoding="utf-8"))

    export_decision_trial_analysis(
        _load_records(outcomes_path),
        output_dir=args.output_dir,
        crosswalk_path=crosswalk_path,
        frozen_protocol=frozen_protocol,
        initial_lock=initial_lock,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_reps=args.bootstrap_reps,
        input_paths=input_paths,
        source_sha256=source_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
