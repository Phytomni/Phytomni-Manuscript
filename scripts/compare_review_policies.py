#!/usr/bin/env python3
"""Compare review policies (no_review, fixed_review, conflict_triggered_review).

Implements the stdlib-only `decision_review_protocol` schema and pairs policies by
`(task_id, replicate, input_sha256)` under identical budget caps. Reports `triggered`,
`stop_reason`, `actual_cost`, `fixed`, `regressed`, `unchanged`, `unadjudicated`,
both full-cohort and triggered-subset denominators, common-task vs unmatched counts,
task-clustered intervals, and isolates input-digest mismatches, over-budget runs,
and unadjudicated items into `excluded_items.tsv`.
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
RULE_VERSION = "review-policy-comparison-v1"
OUTPUT_TOPIC = "review-policy-comparison"
DEFAULT_BOOTSTRAP_SEED = 20260714
DEFAULT_BOOTSTRAP_REPS = 2000

REVIEW_POLICIES: tuple[str, ...] = (
    "no_review",
    "fixed_review",
    "conflict_triggered_review",
)

POLICY_PAIRS: tuple[tuple[str, str], ...] = (
    ("no_review", "fixed_review"),
    ("no_review", "conflict_triggered_review"),
    ("fixed_review", "conflict_triggered_review"),
)

POLICY_ITEMS_COLUMNS: tuple[str, ...] = (
    "task_id",
    "replicate",
    "policy",
    "input_sha256",
    "budget_cap",
    "actual_cost",
    "over_budget",
    "triggered",
    "stop_reason",
    "initial_correct",
    "final_correct",
    "transition",
    "net_delta",
    "adjudication_status",
    "attributable",
    "exclusion_reason",
)

POLICY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "policy",
    "denominator_scope",
    "budget_cap",
    "total_submitted_n",
    "excluded_n",
    "excluded_digest_mismatch_n",
    "excluded_over_budget_n",
    "unadjudicated_n",
    "attributable_n",
    "fixed",
    "regressed",
    "unchanged",
    "stayed_correct",
    "stayed_wrong",
    "net_improvement",
    "net_improvement_rate",
    "triggered_n",
    "triggered_total_n",
    "trigger_rate",
    "common_task_count",
    "common_pair_count",
    "unmatched_count",
    "missing_arm_count",
    "mean_actual_cost",
    "total_actual_cost",
)

POLICY_COMPARISON_COLUMNS: tuple[str, ...] = (
    "policy_a",
    "policy_b",
    "budget_cap",
    "common_pair_count",
    "common_task_count",
    "unmatched_count",
    "missing_from_policy_a_count",
    "missing_from_policy_b_count",
    "policy_a_fixed",
    "policy_a_regressed",
    "policy_a_unchanged",
    "policy_a_net_improvement",
    "policy_b_fixed",
    "policy_b_regressed",
    "policy_b_unchanged",
    "policy_b_net_improvement",
    "delta_net_improvement_rate",
    "task_clustered_delta",
    "task_clustered_se",
    "task_clustered_ci_low",
    "task_clustered_ci_high",
    "policy_a_mean_cost",
    "policy_b_mean_cost",
    "delta_mean_cost",
    "delta_cost_ci_low",
    "delta_cost_ci_high",
    "bootstrap_reps",
    "bootstrap_seed",
)

EXCLUDED_ITEMS_COLUMNS: tuple[str, ...] = (
    "task_id",
    "replicate",
    "policy",
    "input_sha256",
    "exclusion_reason",
    "triggered",
    "stop_reason",
    "budget_cap",
    "actual_cost",
    "adjudication_status",
    "details",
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


def _require_nonnegative_finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Field {field!r} must be a non-negative finite number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field {field!r} must be a non-negative finite number.") from exc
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
        if low in {"true", "t", "1", "yes", "y"}:
            return True
        if low in {"false", "f", "0", "no", "n"}:
            return False
    raise ValueError(f"Field {field!r} must be a boolean, got {value!r}.")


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


@dataclass(frozen=True)
class DecisionReviewProtocol:
    """Validated `decision_review_protocol` enforcing identical budget caps across policies."""

    protocol_id: str
    budget_cap: float
    policies: tuple[str, ...] = REVIEW_POLICIES
    task_input_digests: dict[str, str] | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {self.schema_version!r}")
        protocol_id = _clean_required_str(self.protocol_id, field="protocol_id")
        budget_cap = _require_positive_finite(self.budget_cap, field="budget_cap")
        policies = tuple(_clean_required_str(p, field="policies") for p in self.policies)
        if not policies or len(policies) != len(set(policies)):
            raise ValueError("Protocol policies must be unique and non-empty.")
        unknown = [p for p in policies if p not in REVIEW_POLICIES]
        if unknown:
            raise ValueError(f"Unsupported review policies {unknown!r}; expected {REVIEW_POLICIES}.")
        normalized_digests: dict[str, str] | None = None
        if self.task_input_digests is not None:
            normalized_digests = {}
            for t_id, digest in self.task_input_digests.items():
                clean_tid = _clean_required_str(t_id, field="task_input_digests.task_id")
                normalized_digests[clean_tid] = audit_common.validate_sha256_hex(digest)
        object.__setattr__(self, "protocol_id", protocol_id)
        object.__setattr__(self, "budget_cap", budget_cap)
        object.__setattr__(self, "policies", policies)
        object.__setattr__(self, "task_input_digests", normalized_digests)


@dataclass(frozen=True)
class PolicyRunRecord:
    """Validated run record for a `(task_id, replicate, policy)` observation."""

    task_id: str
    replicate: str
    policy: str
    input_sha256: str
    budget_cap: float
    triggered: bool
    stop_reason: str
    actual_cost: float
    initial_correct: bool | None
    final_correct: bool | None
    adjudication_status: str
    over_budget: bool = False
    expected_input_sha256: str = ""

    def __post_init__(self) -> None:
        task_id = _clean_required_str(self.task_id, field="task_id")
        replicate = _clean_required_str(self.replicate, field="replicate")
        policy = _clean_required_str(self.policy, field="policy")
        if policy not in REVIEW_POLICIES:
            raise ValueError(f"Unsupported policy {policy!r}; expected {REVIEW_POLICIES}.")
        input_sha = audit_common.validate_sha256_hex(self.input_sha256)
        budget_cap = _require_positive_finite(self.budget_cap, field="budget_cap")
        triggered = _parse_bool(self.triggered, field="triggered")
        if policy == "no_review" and triggered:
            raise ValueError("Policy 'no_review' cannot record triggered=True.")
        stop_reason = _clean_required_str(self.stop_reason, field="stop_reason")
        actual_cost = _require_nonnegative_finite(self.actual_cost, field="actual_cost")
        adj_status = _clean_optional_str(self.adjudication_status).lower()
        if not adj_status:
            adj_status = (
                audit_common.STATUS_UNADJUDICATED
                if (self.initial_correct is None or self.final_correct is None)
                else audit_common.STATUS_VERIFIED
            )
        expected_sha = _clean_optional_str(self.expected_input_sha256)
        if expected_sha:
            expected_sha = audit_common.validate_sha256_hex(expected_sha)

        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "replicate", replicate)
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "input_sha256", input_sha)
        object.__setattr__(self, "budget_cap", budget_cap)
        object.__setattr__(self, "triggered", triggered)
        object.__setattr__(self, "stop_reason", stop_reason)
        object.__setattr__(self, "actual_cost", actual_cost)
        object.__setattr__(self, "adjudication_status", adj_status)
        object.__setattr__(self, "over_budget", bool(self.over_budget))
        object.__setattr__(self, "expected_input_sha256", expected_sha)


def validate_decision_review_protocol(
    raw: Mapping[str, Any] | DecisionReviewProtocol,
) -> DecisionReviewProtocol:
    """Validate a `decision_review_protocol` mapping using stdlib only."""
    if isinstance(raw, DecisionReviewProtocol):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("decision_review_protocol must be a mapping.")

    budget_cap = _require_positive_finite(raw.get("budget_cap"), field="protocol.budget_cap")
    policies_raw = raw.get("policies", REVIEW_POLICIES)
    if not isinstance(policies_raw, Sequence) or isinstance(policies_raw, (str, bytes)):
        raise ValueError("protocol.policies must be a sequence of policy names.")
    policies = tuple(_clean_required_str(p, field="protocol.policies") for p in policies_raw)

    policy_budgets = raw.get("policy_budgets")
    if policy_budgets is not None:
        if not isinstance(policy_budgets, Mapping):
            raise ValueError("protocol.policy_budgets must be a mapping when supplied.")
        for pol in policies:
            if pol not in policy_budgets:
                raise ValueError(f"protocol.policy_budgets missing budget cap for {pol!r}.")
            pol_cap = _require_positive_finite(
                policy_budgets[pol], field=f"policy_budgets[{pol}]"
            )
            if pol_cap != budget_cap:
                raise ValueError(
                    f"Unequal policy budget cap for {pol!r}: {pol_cap} != {budget_cap}. "
                    "All review policies must operate under identical budget caps."
                )

    raw_digests = raw.get("task_input_digests")
    digests: dict[str, str] | None = None
    if raw_digests is not None:
        if not isinstance(raw_digests, Mapping):
            raise ValueError("protocol.task_input_digests must be a mapping when supplied.")
        digests = {str(k): str(v) for k, v in raw_digests.items()}

    return DecisionReviewProtocol(
        protocol_id=_clean_required_str(
            raw.get("protocol_id", "decision-review-protocol-v1"), field="protocol_id"
        ),
        budget_cap=budget_cap,
        policies=policies,
        task_input_digests=digests,
        schema_version=raw.get("schema_version", SCHEMA_VERSION),
    )


def validate_policy_records(
    raw_records: Sequence[Mapping[str, Any] | PolicyRunRecord],
    *,
    default_budget_cap: float,
) -> list[PolicyRunRecord]:
    """Validate policy run records using stdlib only."""
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
        raise ValueError("policy_records must be a sequence.")

    records: list[PolicyRunRecord] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for entry in raw_records:
        if isinstance(entry, PolicyRunRecord):
            rec = entry
        elif isinstance(entry, Mapping):
            rec = PolicyRunRecord(
                task_id=entry.get("task_id"),  # type: ignore[arg-type]
                replicate=str(entry.get("replicate", "")),
                policy=entry.get("policy"),  # type: ignore[arg-type]
                input_sha256=entry.get("input_sha256", ""),  # type: ignore[arg-type]
                budget_cap=(
                    entry["budget_cap"] if entry.get("budget_cap") is not None else default_budget_cap
                ),
                triggered=entry.get("triggered"),  # type: ignore[arg-type]
                stop_reason=entry.get("stop_reason"),  # type: ignore[arg-type]
                actual_cost=entry.get("actual_cost"),  # type: ignore[arg-type]
                initial_correct=_parse_optional_bool(
                    entry.get("initial_correct"), field="initial_correct"
                ),
                final_correct=_parse_optional_bool(
                    entry.get("final_correct"), field="final_correct"
                ),
                adjudication_status=_clean_optional_str(entry.get("adjudication_status")),
                over_budget=_parse_bool(entry.get("over_budget"), field="over_budget", default=False),
                expected_input_sha256=_clean_optional_str(entry.get("expected_input_sha256")),
            )
        else:
            raise ValueError("Each policy record must be a mapping or PolicyRunRecord.")

        key = (rec.task_id, rec.replicate, rec.policy)
        if key in seen_keys:
            raise ValueError(f"Duplicate (task_id, replicate, policy) record: {key!r}")
        seen_keys.add(key)
        records.append(rec)

    return records


def _derive_seed(base_seed: int, *parts: str) -> int:
    token = "|".join([str(base_seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _task_clustered_bootstrap_ci(
    task_diffs: Sequence[float],
    *,
    seed: int,
    reps: int,
) -> tuple[float, float, float]:
    n = len(task_diffs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    import numpy as np

    arr = np.asarray(task_diffs, dtype=float)
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return se, float(ci_low), float(ci_high)


def _summarize_attributable_subset(
    items: Sequence[dict[str, Any]],
    *,
    policy: str,
    denominator_scope: str,
    budget_cap: float,
    total_submitted_n: int,
    excluded_digest_mismatch_n: int,
    excluded_over_budget_n: int,
    unadjudicated_n: int,
    triggered_total_n: int,
    common_task_count: int,
    common_pair_count: int,
    unmatched_count: int,
    missing_arm_count: int,
) -> dict[str, Any]:
    counts = Counter(r["transition"] for r in items)
    fixed = counts["fixed"]
    regressed = counts["regressed"]
    stayed_correct = counts["stayed_correct"]
    stayed_wrong = counts["stayed_wrong"]
    unchanged = stayed_correct + stayed_wrong
    attributable_n = fixed + regressed + unchanged
    net_imp = fixed - regressed
    triggered_n = sum(1 for r in items if r["triggered"])

    if attributable_n > 0:
        net_rate = net_imp / attributable_n
        trig_rate = triggered_n / attributable_n
        costs = [float(r["actual_cost"]) for r in items]
        mean_cost = sum(costs) / len(costs)
        total_cost = sum(costs)
    else:
        net_rate = float("nan")
        trig_rate = float("nan")
        mean_cost = float("nan")
        total_cost = 0.0 if denominator_scope == "triggered_subset" else float("nan")

    return {
        "policy": policy,
        "denominator_scope": denominator_scope,
        "budget_cap": budget_cap,
        "total_submitted_n": total_submitted_n,
        "excluded_n": excluded_digest_mismatch_n + excluded_over_budget_n + unadjudicated_n,
        "excluded_digest_mismatch_n": excluded_digest_mismatch_n,
        "excluded_over_budget_n": excluded_over_budget_n,
        "unadjudicated_n": unadjudicated_n,
        "attributable_n": attributable_n,
        "fixed": fixed,
        "regressed": regressed,
        "unchanged": unchanged,
        "stayed_correct": stayed_correct,
        "stayed_wrong": stayed_wrong,
        "net_improvement": net_imp,
        "net_improvement_rate": net_rate,
        "triggered_n": triggered_n,
        "triggered_total_n": triggered_total_n,
        "trigger_rate": trig_rate,
        "common_task_count": common_task_count,
        "common_pair_count": common_pair_count,
        "unmatched_count": unmatched_count,
        "missing_arm_count": missing_arm_count,
        "mean_actual_cost": mean_cost,
        "total_actual_cost": total_cost,
    }


def compare_review_policies(
    protocol_input: Mapping[str, Any] | DecisionReviewProtocol,
    records_input: Sequence[Mapping[str, Any] | PolicyRunRecord],
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> dict[str, Any]:
    """Compare review policies paired by `(task_id, replicate, input_sha256)`."""
    import pandas as pd

    if isinstance(bootstrap_reps, bool) or bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be >= 1.")

    protocol = validate_decision_review_protocol(protocol_input)
    records = validate_policy_records(records_input, default_budget_cap=protocol.budget_cap)

    # First pass: identify reference-digest mismatches and over-budget exclusions.
    initial_exclusions: dict[tuple[str, str, str], tuple[str, str]] = {}
    candidate_digests_by_task_rep: dict[tuple[str, str], set[str]] = {}
    for rec in records:
        if rec.policy not in protocol.policies:
            raise ValueError(
                f"Record policy {rec.policy!r} is not declared in protocol.policies={protocol.policies!r}."
            )
        key = (rec.task_id, rec.replicate, rec.policy)
        expected_digest = (
            protocol.task_input_digests.get(rec.task_id)
            if protocol.task_input_digests is not None
            else None
        )
        if not expected_digest and rec.expected_input_sha256:
            expected_digest = rec.expected_input_sha256

        if expected_digest and rec.input_sha256 != expected_digest:
            initial_exclusions[key] = (
                "input_digest_mismatch",
                f"expected={expected_digest};actual={rec.input_sha256}",
            )
            continue

        if rec.budget_cap != protocol.budget_cap:
            initial_exclusions[key] = (
                "over_budget",
                f"budget_cap_mismatch:{rec.budget_cap}!={protocol.budget_cap}",
            )
            continue
        if rec.over_budget or rec.actual_cost > protocol.budget_cap + 1e-9:
            initial_exclusions[key] = (
                "over_budget",
                f"actual_cost={rec.actual_cost}>budget_cap={protocol.budget_cap}",
            )
            continue

        candidate_digests_by_task_rep.setdefault((rec.task_id, rec.replicate), set()).add(
            rec.input_sha256
        )

    # Cross-policy digest agreement on (task_id, replicate).
    conflicting_task_reps = {
        tr for tr, digests in candidate_digests_by_task_rep.items() if len(digests) > 1
    }

    item_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    attributable_by_policy: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {
        pol: {} for pol in protocol.policies
    }
    all_records_by_policy: dict[str, list[dict[str, Any]]] = {
        pol: [] for pol in protocol.policies
    }

    for rec in sorted(records, key=lambda r: (r.policy, r.task_id, r.replicate)):
        key = (rec.task_id, rec.replicate, rec.policy)
        over_budget_flag = (
            rec.over_budget
            or rec.budget_cap != protocol.budget_cap
            or rec.actual_cost > protocol.budget_cap + 1e-9
        )

        excl_reason = ""
        excl_detail = ""
        if key in initial_exclusions:
            excl_reason, excl_detail = initial_exclusions[key]
        elif (rec.task_id, rec.replicate) in conflicting_task_reps:
            excl_reason = "input_digest_mismatch"
            excl_detail = "cross_policy_digest_conflict"
        elif (
            rec.adjudication_status in audit_common.NON_SCORABLE_STATUSES
            or rec.initial_correct is None
            or rec.final_correct is None
        ):
            excl_reason = (
                rec.adjudication_status
                if rec.adjudication_status in audit_common.NON_SCORABLE_STATUSES
                else audit_common.STATUS_UNADJUDICATED
            )
            excl_detail = f"status={rec.adjudication_status}"

        if excl_reason:
            transition = excl_reason
            net_delta: float | None = None
            attributable = False
            excluded_rows.append(
                {
                    "task_id": rec.task_id,
                    "replicate": rec.replicate,
                    "policy": rec.policy,
                    "input_sha256": rec.input_sha256,
                    "exclusion_reason": excl_reason,
                    "triggered": rec.triggered,
                    "stop_reason": rec.stop_reason,
                    "budget_cap": rec.budget_cap,
                    "actual_cost": rec.actual_cost,
                    "adjudication_status": rec.adjudication_status,
                    "details": excl_detail,
                }
            )
        else:
            attributable = True
            if not rec.initial_correct and rec.final_correct:
                transition = "fixed"
                net_delta = 1.0
            elif rec.initial_correct and not rec.final_correct:
                transition = "regressed"
                net_delta = -1.0
            elif rec.initial_correct and rec.final_correct:
                transition = "stayed_correct"
                net_delta = 0.0
            else:
                transition = "stayed_wrong"
                net_delta = 0.0

        row = {
            "task_id": rec.task_id,
            "replicate": rec.replicate,
            "policy": rec.policy,
            "input_sha256": rec.input_sha256,
            "budget_cap": rec.budget_cap,
            "actual_cost": rec.actual_cost,
            "over_budget": over_budget_flag,
            "triggered": rec.triggered,
            "stop_reason": rec.stop_reason,
            "initial_correct": rec.initial_correct,
            "final_correct": rec.final_correct,
            "transition": transition,
            "net_delta": net_delta,
            "adjudication_status": rec.adjudication_status,
            "attributable": attributable,
            "exclusion_reason": excl_reason,
        }
        item_rows.append(row)
        all_records_by_policy[rec.policy].append(row)
        if attributable:
            pair_key = (rec.task_id, rec.replicate, rec.input_sha256)
            attributable_by_policy[rec.policy][pair_key] = row

    # Common attributable pair keys across all policies in protocol
    non_empty_sets = [set(attributable_by_policy[pol]) for pol in protocol.policies]
    all_union_keys = set().union(*non_empty_sets) if non_empty_sets else set()
    common_all_keys = set.intersection(*non_empty_sets) if non_empty_sets else set()
    common_all_tasks = {k[0] for k in common_all_keys}

    summary_rows: list[dict[str, Any]] = []
    for pol in protocol.policies:
        pol_all = all_records_by_policy[pol]
        pol_attr = list(attributable_by_policy[pol].values())
        pol_keys = set(attributable_by_policy[pol])
        unmatched_pol_keys = pol_keys - common_all_keys
        missing_arm_keys = all_union_keys - pol_keys

        digest_mismatch_n = sum(1 for r in pol_all if r["exclusion_reason"] == "input_digest_mismatch")
        over_budget_n = sum(1 for r in pol_all if r["exclusion_reason"] == "over_budget")
        unadj_full_n = sum(
            1
            for r in pol_all
            if not r["attributable"]
            and r["exclusion_reason"] not in {"input_digest_mismatch", "over_budget"}
        )
        trig_total_n = sum(1 for r in pol_all if r["triggered"])

        summary_rows.append(
            _summarize_attributable_subset(
                pol_attr,
                policy=pol,
                denominator_scope="full_cohort",
                budget_cap=protocol.budget_cap,
                total_submitted_n=len(pol_all),
                excluded_digest_mismatch_n=digest_mismatch_n,
                excluded_over_budget_n=over_budget_n,
                unadjudicated_n=unadj_full_n,
                triggered_total_n=trig_total_n,
                common_task_count=len(common_all_tasks),
                common_pair_count=len(common_all_keys),
                unmatched_count=len(unmatched_pol_keys),
                missing_arm_count=len(missing_arm_keys),
            )
        )

        # Triggered subset denominator (items where triggered == True)
        pol_trig_attr = [r for r in pol_attr if r["triggered"]]
        pol_trig_unadj = sum(
            1
            for r in pol_all
            if r["triggered"]
            and not r["attributable"]
            and r["exclusion_reason"] not in {"input_digest_mismatch", "over_budget"}
        )
        pol_trig_digest = sum(
            1 for r in pol_all if r["triggered"] and r["exclusion_reason"] == "input_digest_mismatch"
        )
        pol_trig_budget = sum(
            1 for r in pol_all if r["triggered"] and r["exclusion_reason"] == "over_budget"
        )
        pol_trig_keys = {(r["task_id"], r["replicate"], r["input_sha256"]) for r in pol_trig_attr}
        summary_rows.append(
            _summarize_attributable_subset(
                pol_trig_attr,
                policy=pol,
                denominator_scope="triggered_subset",
                budget_cap=protocol.budget_cap,
                total_submitted_n=trig_total_n,
                excluded_digest_mismatch_n=pol_trig_digest,
                excluded_over_budget_n=pol_trig_budget,
                unadjudicated_n=pol_trig_unadj,
                triggered_total_n=trig_total_n,
                common_task_count=len({k[0] for k in (pol_trig_keys & common_all_keys)}),
                common_pair_count=len(pol_trig_keys & common_all_keys),
                unmatched_count=len(pol_trig_keys - common_all_keys),
                missing_arm_count=len(missing_arm_keys),
            )
        )

    # Pairwise comparisons on (task_id, replicate, input_sha256)
    comparison_rows: list[dict[str, Any]] = []
    for pol_a, pol_b in POLICY_PAIRS:
        if pol_a not in protocol.policies or pol_b not in protocol.policies:
            continue
        map_a = attributable_by_policy[pol_a]
        map_b = attributable_by_policy[pol_b]
        keys_a = set(map_a)
        keys_b = set(map_b)
        common_keys = sorted(keys_a & keys_b)
        missing_from_a = sorted(keys_b - keys_a)
        missing_from_b = sorted(keys_a - keys_b)

        for key in missing_from_a:
            rec_b = map_b[key]
            excluded_rows.append(
                {
                    "task_id": rec_b["task_id"],
                    "replicate": rec_b["replicate"],
                    "policy": pol_b,
                    "input_sha256": rec_b["input_sha256"],
                    "exclusion_reason": "unmatched_missing_partner_arm",
                    "triggered": rec_b["triggered"],
                    "stop_reason": rec_b["stop_reason"],
                    "budget_cap": rec_b["budget_cap"],
                    "actual_cost": rec_b["actual_cost"],
                    "adjudication_status": rec_b["adjudication_status"],
                    "details": f"missing_arm={pol_a}",
                }
            )
        for key in missing_from_b:
            rec_a = map_a[key]
            excluded_rows.append(
                {
                    "task_id": rec_a["task_id"],
                    "replicate": rec_a["replicate"],
                    "policy": pol_a,
                    "input_sha256": rec_a["input_sha256"],
                    "exclusion_reason": "unmatched_missing_partner_arm",
                    "triggered": rec_a["triggered"],
                    "stop_reason": rec_a["stop_reason"],
                    "budget_cap": rec_a["budget_cap"],
                    "actual_cost": rec_a["actual_cost"],
                    "adjudication_status": rec_a["adjudication_status"],
                    "details": f"missing_arm={pol_b}",
                }
            )

        common_a = [map_a[k] for k in common_keys]
        common_b = [map_b[k] for k in common_keys]
        cnt_a = Counter(r["transition"] for r in common_a)
        cnt_b = Counter(r["transition"] for r in common_b)

        # Group paired differences by task_id for task-clustered intervals.
        diffs_by_task: dict[str, list[float]] = {}
        cost_diffs_by_task: dict[str, list[float]] = {}
        for k in common_keys:
            ra = map_a[k]
            rb = map_b[k]
            diffs_by_task.setdefault(k[0], []).append(float(rb["net_delta"]) - float(ra["net_delta"]))
            cost_diffs_by_task.setdefault(k[0], []).append(
                float(rb["actual_cost"]) - float(ra["actual_cost"])
            )

        common_tasks = sorted(diffs_by_task)
        task_means = [sum(diffs_by_task[t]) / len(diffs_by_task[t]) for t in common_tasks]
        cost_task_means = [
            sum(cost_diffs_by_task[t]) / len(cost_diffs_by_task[t]) for t in common_tasks
        ]

        if common_keys:
            delta_rate = sum(
                float(map_b[k]["net_delta"]) - float(map_a[k]["net_delta"]) for k in common_keys
            ) / len(common_keys)
            mean_cost_a = sum(float(r["actual_cost"]) for r in common_a) / len(common_a)
            mean_cost_b = sum(float(r["actual_cost"]) for r in common_b) / len(common_b)
            delta_cost = mean_cost_b - mean_cost_a
            task_delta = sum(task_means) / len(task_means)
        else:
            delta_rate = float("nan")
            mean_cost_a = float("nan")
            mean_cost_b = float("nan")
            delta_cost = float("nan")
            task_delta = float("nan")

        task_se, ci_low, ci_high = _task_clustered_bootstrap_ci(
            task_means,
            seed=_derive_seed(bootstrap_seed, pol_a, pol_b, "net_delta"),
            reps=bootstrap_reps,
        )
        _, cost_ci_low, cost_ci_high = _task_clustered_bootstrap_ci(
            cost_task_means,
            seed=_derive_seed(bootstrap_seed, pol_a, pol_b, "cost"),
            reps=bootstrap_reps,
        )

        comparison_rows.append(
            {
                "policy_a": pol_a,
                "policy_b": pol_b,
                "budget_cap": protocol.budget_cap,
                "common_pair_count": len(common_keys),
                "common_task_count": len(common_tasks),
                "unmatched_count": len(missing_from_a) + len(missing_from_b),
                "missing_from_policy_a_count": len(missing_from_a),
                "missing_from_policy_b_count": len(missing_from_b),
                "policy_a_fixed": cnt_a["fixed"],
                "policy_a_regressed": cnt_a["regressed"],
                "policy_a_unchanged": cnt_a["stayed_correct"] + cnt_a["stayed_wrong"],
                "policy_a_net_improvement": cnt_a["fixed"] - cnt_a["regressed"],
                "policy_b_fixed": cnt_b["fixed"],
                "policy_b_regressed": cnt_b["regressed"],
                "policy_b_unchanged": cnt_b["stayed_correct"] + cnt_b["stayed_wrong"],
                "policy_b_net_improvement": cnt_b["fixed"] - cnt_b["regressed"],
                "delta_net_improvement_rate": delta_rate,
                "task_clustered_delta": task_delta,
                "task_clustered_se": task_se,
                "task_clustered_ci_low": ci_low,
                "task_clustered_ci_high": ci_high,
                "policy_a_mean_cost": mean_cost_a,
                "policy_b_mean_cost": mean_cost_b,
                "delta_mean_cost": delta_cost,
                "delta_cost_ci_low": cost_ci_low,
                "delta_cost_ci_high": cost_ci_high,
                "bootstrap_reps": bootstrap_reps,
                "bootstrap_seed": bootstrap_seed,
            }
        )

    items_df = pd.DataFrame.from_records(item_rows, columns=POLICY_ITEMS_COLUMNS)
    summary_df = pd.DataFrame.from_records(summary_rows, columns=POLICY_SUMMARY_COLUMNS)
    comparisons_df = pd.DataFrame.from_records(comparison_rows, columns=POLICY_COMPARISON_COLUMNS)
    excluded_df = pd.DataFrame.from_records(excluded_rows, columns=EXCLUDED_ITEMS_COLUMNS)

    excl_counts = dict(sorted(Counter(r["exclusion_reason"] for r in excluded_rows).items()))
    denominators = {
        "total_submitted_records": len(records),
        "attributable_records": sum(1 for r in item_rows if r["attributable"]),
        "common_all_policy_pairs": len(common_all_keys),
        "common_all_policy_tasks": len(common_all_tasks),
        "excluded_records": len(excluded_rows),
    }

    return {
        "policy_items": items_df,
        "policy_summary": summary_df,
        "policy_comparisons": comparisons_df,
        "excluded_items": excluded_df,
        "denominators": denominators,
        "exclusions": excl_counts,
        "protocol": protocol,
    }


def export_review_policy_comparison(
    protocol_input: Mapping[str, Any] | DecisionReviewProtocol,
    records_input: Sequence[Mapping[str, Any] | PolicyRunRecord],
    *,
    output_dir: Path,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    input_paths: Sequence[Path] = (),
    source_sha256: Mapping[str, Path | str] | None = None,
) -> dict[str, Any]:
    """Run review policy comparison and write isolated TSVs + provenance sidecar."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )
    result = compare_review_policies(
        protocol_input,
        records_input,
        bootstrap_seed=bootstrap_seed,
        bootstrap_reps=bootstrap_reps,
    )

    output_tables = {
        "policy_items.tsv": result["policy_items"],
        "policy_summary.tsv": result["policy_summary"],
        "policy_comparisons.tsv": result["policy_comparisons"],
        "excluded_items.tsv": result["excluded_items"],
    }
    written_paths: dict[str, Path] = {}
    output_digests: dict[str, str] = {}
    for filename, frame in output_tables.items():
        dest = isolated_dir / filename
        output_digests[filename] = audit_common.write_tsv(frame, dest)
        written_paths[filename] = dest

    default_sources = {
        "protocol_id_digest": audit_common.canonical_json_digest(
            {"protocol_id": result["protocol"].protocol_id, "budget_cap": result["protocol"].budget_cap}
        ),
        "records_count": audit_common.canonical_json_digest(
            {"total_submitted_records": result["denominators"]["total_submitted_records"]}
        ),
    }
    prov_path = isolated_dir / "review_policy_comparison_provenance.json"
    audit_common.write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="review_policy_comparison",
        source_sha256=source_sha256 or default_sources,
        outputs=output_digests,
        denominators=result["denominators"],
        exclusions=result["exclusions"],
        extra={
            "policies": list(result["protocol"].policies),
            "budget_cap": result["protocol"].budget_cap,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_reps": bootstrap_reps,
        },
    )
    written_paths["provenance"] = prov_path
    return {
        **result,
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
            "Compare no_review, fixed_review, and conflict_triggered_review policies "
            "paired by (task_id, replicate, input_sha256) under identical budget caps."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--protocol", type=Path, required=True, help="Path to decision_review_protocol JSON.")
    parser.add_argument("--records", type=Path, required=True, help="Path to policy run records (.json, .tsv, .csv).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output directory.")
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Task-cluster bootstrap seed.")
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS, help="Task-cluster bootstrap replicates.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    protocol_path = Path(args.protocol)
    records_path = Path(args.records)
    export_review_policy_comparison(
        json.loads(protocol_path.read_text(encoding="utf-8")),
        _load_records(records_path),
        output_dir=args.output_dir,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_reps=args.bootstrap_reps,
        input_paths=[protocol_path, records_path],
        source_sha256={"protocol": protocol_path, "records": records_path},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
