"""Tests for Manuscript C5 blind pause scope, comparison closure, & release."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_control
from scripts import c5_pause
from scripts import c5_plan


def _as_ns(mapping: Any) -> SimpleNamespace:
    return SimpleNamespace(**dict(mapping))


def _collect_keys_lower(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict) or hasattr(node, "items"):
        for key, value in node.items():
            if isinstance(key, str):
                keys.add(key.lower())
            keys.update(_collect_keys_lower(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            keys.update(_collect_keys_lower(item))
    return keys


def _collect_strings(node: Any) -> list[str]:
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, dict) or hasattr(node, "items"):
        for key, value in node.items():
            if isinstance(key, str):
                out.append(key)
            out.extend(_collect_strings(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            out.extend(_collect_strings(item))
    return out


def _payload_has_private_tokens(
    payload: Any,
    plan: c5_plan.Row,
) -> bool:
    keys_lower = _collect_keys_lower(payload)
    if keys_lower & c5_pause.FORBIDDEN_BLIND_KEYS:
        return True
    if keys_lower & c5_plan.FORBIDDEN_PROJECTION_KEYS:
        return True
    private_tokens: set[str] = set()
    for cmp_row in plan["comparisons"]:
        private_tokens.add(str(cmp_row["comparison_id"]))
    for arm in plan["arms"]:
        private_tokens.add(str(arm["arm_label_private"]))
    for sc in plan["scenarios"]:
        for rev in sc["reviewers"]:
            if isinstance(rev, str):
                private_tokens.add(rev)
        if isinstance(sc["gold"], dict) or hasattr(sc["gold"], "values"):
            for val in sc["gold"].values():
                if isinstance(val, str):
                    private_tokens.add(val)
    for text in _collect_strings(payload):
        low = text.lower()
        for tok in private_tokens:
            if tok.lower() in low:
                return True
    return False


def _make_plan() -> c5_plan.Row:
    """Build a multi-batch, dual-executor frozen C5 plan for pause tests.

    Cells:
      - a: batch-1, bot, arm-alpha (dep-model-a) -> in cmp-1(a,b) & cmp-2(a,c)
      - b: batch-2, manuscript, arm-gamma        -> cross-batch partner of a
      - c: batch-2, bot, arm-beta                -> cross-batch partner of a
      - d: batch-1, bot, arm-alpha (dep-model-a) -> in cmp-3(d,e), early safe
      - e: batch-3, manuscript, arm-gamma        -> unrelated batch partner
    """
    raw: dict[str, Any] = {
        "schema_version": 1,
        "plan_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-pause-01",
        "plan_version": "plan-v1",
        "batches": ["batch-1", "batch-2", "batch-3"],
        "arms": [
            {
                "arm_id": "arm-alpha",
                "arm_label_private": "SecretModelAlphaArm",
                "requested_config": "cfg-alpha-v1",
                "workflow_profile": "wf-data-v1",
                "model_profile": "dep-model-a",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "fixed_evidence",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
            },
            {
                "arm_id": "arm-beta",
                "arm_label_private": "SecretModelBetaArm",
                "requested_config": "cfg-beta-v1",
                "workflow_profile": "wf-data-v1",
                "model_profile": "dep-model-b",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "fixed_evidence",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
            },
            {
                "arm_id": "arm-gamma",
                "arm_label_private": "SecretManuscriptControlArm",
                "requested_config": "cfg-gamma-v1",
                "workflow_profile": "wf-man-nl2sql-v1",
                "model_profile": "dep-nl2sql-c",
                "intervention_scope": "external_nl2sql",
                "stage_key": None,
                "evidence_mode": "fixed_evidence",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
            },
        ],
        "scenarios": [
            {
                "scenario_id": "sc-1",
                "question_id": "q-1",
                "input_source_stratum": "independent",
                "initial_goal_id": "g-1",
                "initial_goal_digest": "1" * 64,
                "material_refs": ["mat-1"],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": {
                    "turn_tool_cap": 2,
                    "scenario_tool_cap": 3,
                    "max_turns": 2,
                    "unit": "actual_outbound_attempt",
                },
                "gold": {"answer_key": "SECRET-GOLD-Q1"},
                "reviewers": ["SECRET-REV-01"],
            },
            {
                "scenario_id": "sc-2",
                "question_id": "q-2",
                "input_source_stratum": "independent",
                "initial_goal_id": "g-2",
                "initial_goal_digest": "2" * 64,
                "material_refs": ["mat-2"],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": {
                    "turn_tool_cap": 2,
                    "scenario_tool_cap": 3,
                    "max_turns": 2,
                    "unit": "actual_outbound_attempt",
                },
                "gold": {"answer_key": "SECRET-GOLD-Q2"},
                "reviewers": ["SECRET-REV-02"],
            },
        ],
        "cells": [
            {
                "cell_id": "a",
                "scenario_id": "sc-1",
                "replicate_id": "rep-1",
                "arm_id": "arm-alpha",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 11,
                "batch_id": "batch-1",
                "executor_repo": "bot",
            },
            {
                "cell_id": "b",
                "scenario_id": "sc-1",
                "replicate_id": "rep-1",
                "arm_id": "arm-gamma",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 11,
                "batch_id": "batch-2",
                "executor_repo": "manuscript",
            },
            {
                "cell_id": "c",
                "scenario_id": "sc-1",
                "replicate_id": "rep-1",
                "arm_id": "arm-beta",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 11,
                "batch_id": "batch-2",
                "executor_repo": "bot",
            },
            {
                "cell_id": "d",
                "scenario_id": "sc-2",
                "replicate_id": "rep-1",
                "arm_id": "arm-alpha",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 22,
                "batch_id": "batch-1",
                "executor_repo": "bot",
            },
            {
                "cell_id": "e",
                "scenario_id": "sc-2",
                "replicate_id": "rep-1",
                "arm_id": "arm-gamma",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 22,
                "batch_id": "batch-3",
                "executor_repo": "manuscript",
            },
        ],
        "comparisons": [
            {
                "comparison_id": "cmp-alpha-vs-gamma",
                "arm_a_id": "arm-alpha",
                "arm_b_id": "arm-gamma",
                "comparison_unit": "single_turn",
                "target_factor": "nl2sql_service",
                "allowed_changed_fields": ["nl2sql_service_version"],
                "expected_direction": "two_sided",
                "applicable_stages": ["data_nl2sql"],
                "non_target_constraints": ["evidence_mode_equal"],
                "planned_cell_pairs": [
                    {"left_cell_id": "a", "right_cell_id": "b"},
                ],
            },
            {
                "comparison_id": "cmp-alpha-vs-beta",
                "arm_a_id": "arm-alpha",
                "arm_b_id": "arm-beta",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": ["bound_model"],
                "expected_direction": "two_sided",
                "applicable_stages": ["data_nl2sql"],
                "non_target_constraints": ["evidence_mode_equal"],
                "planned_cell_pairs": [
                    {"left_cell_id": "a", "right_cell_id": "c"},
                ],
            },
            {
                "comparison_id": "cmp-early-trusted-pair",
                "arm_a_id": "arm-alpha",
                "arm_b_id": "arm-gamma",
                "comparison_unit": "single_turn",
                "target_factor": "nl2sql_service",
                "allowed_changed_fields": ["nl2sql_service_version"],
                "expected_direction": "two_sided",
                "applicable_stages": ["data_nl2sql"],
                "non_target_constraints": ["evidence_mode_equal"],
                "planned_cell_pairs": [
                    {"left_cell_id": "d", "right_cell_id": "e"},
                ],
            },
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 2,
            "canonical_output_role": "final_answer",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-v1",
            "evaluation_form": "single_answer",
            "scorer_version": "scorer-v1",
            "blinding_version": "blind-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 3,
        },
    }
    return c5_plan.freeze_plan(raw)


def _make_ack(
    decision: c5_pause.Row,
    executor_repo: str,
    *,
    decision_version: int | None = None,
    scope_digest: str | None = None,
    paused_confirmed: bool = True,
    pause_all_applied: bool | None = None,
    paused_cells: tuple[str, ...] | None = None,
    holder_reachable: bool = True,
    in_flight_reconciled: bool = True,
    unresolved_in_flight_count: int = 0,
    last_permit_watermark: c5_pause.Row | None = None,
    omit_watermark: bool = False,
    current_decision_version: int | None = None,
    holder_ref: str | None = None,
    authority_generation: int = 1,
) -> c5_pause.Row:
    directive = next(
        d for d in decision["directives"]
        if d["executor_repo"] == executor_repo
    )
    dec_ver = (
        decision["decision_version"]
        if decision_version is None
        else decision_version
    )
    wm: c5_pause.Row | None
    if omit_watermark:
        wm = None
    elif last_permit_watermark is not None:
        wm = last_permit_watermark
    else:
        wm = {
            "authority_generation": authority_generation,
            "issued_permit_count": max(1, unresolved_in_flight_count),
            "last_dispatch_id": f"dp-{executor_repo}-1",
            "unresolved_permit_count": unresolved_in_flight_count,
            "recorded_ts": "2026-12-20T12:05:00.000Z",
        }
    return c5_pause.build_pause_ack(
        experiment_id=decision["experiment_id"],
        plan_digest=decision["plan_digest"],
        executor_repo=executor_repo,
        holder_ref=holder_ref or f"holder-{executor_repo}-1",
        authority_generation=authority_generation,
        decision_version=dec_ver,
        scope_digest=(
            decision["scope_digest"] if scope_digest is None else scope_digest
        ),
        paused_confirmed=paused_confirmed,
        pause_all_applied=(
            bool(directive["pause_all"])
            if pause_all_applied is None
            else pause_all_applied
        ),
        paused_cells=(
            tuple(directive["paused_cells"])
            if paused_cells is None
            else paused_cells
        ),
        holder_reachable=holder_reachable,
        last_permit_watermark=wm,
        in_flight_reconciled=in_flight_reconciled,
        unresolved_in_flight_count=unresolved_in_flight_count,
        current_decision_version=current_decision_version,
        ack_ts="2026-12-20T12:05:01.000Z",
    )


def test_blind_pause_closure() -> None:
    """Plan Task 19 primary test: multi-comparison cross-batch blind closure.

    Cell 'a' belongs to two comparisons (with cross-batch partners 'b' and
    'c'): 'b' has an early trustworthy pre-notice run (preserved as
    pending_audit, not voided) and 'c' has a later indistinguishable version,
    while 'd' (on the same dependency) has early synchronous proof <=
    last_trusted_point and remains releasable alongside 'e'. Missing one
    executor ack blocks resume; replaying a stale release decision after a
    newer pause is rejected.
    """
    plan = _make_plan()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "plan_digest": plan["plan_digest"],
        "alert_id": "alert-drift-001",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "reporter_executor": "bot",
        "dependency_ref": "dep-model-a",
        "expected_version": "model-v1",
        "observed_version": "model-v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "boundary_clear": True,
        "scope_determinable": True,
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "a",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "model-v2",
                "verified_synchronous": True,
                "version_indistinguishable": False,
                "executed": True,
                "executed_ts": "2026-12-20T11:00:00.000Z",
                "run_id": "run-a-1",
            },
            {
                "cell_id": "b",
                "dependency_refs": ["dep-nl2sql-c"],
                "observed_version": "nl2sql-v1",
                "verified_synchronous": True,
                "version_indistinguishable": False,
                "executed": True,
                "executed_ts": "2026-12-20T09:30:00.000Z",
                "run_id": "run-b-1",
            },
            {
                "cell_id": "c",
                "dependency_refs": ["dep-model-a", "dep-model-b"],
                "observed_version": None,
                "verified_synchronous": False,
                "version_indistinguishable": True,
                "executed": True,
                "executed_ts": "2026-12-20T10:45:00.000Z",
                "run_id": "run-c-1",
            },
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "model-v1",
                "verified_synchronous": True,
                "version_indistinguishable": False,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
                "run_id": "run-d-1",
            },
            {
                "cell_id": "e",
                "dependency_refs": ["dep-nl2sql-c"],
                "observed_version": "nl2sql-v1",
                "verified_synchronous": True,
                "version_indistinguishable": False,
                "executed": False,
                "executed_ts": None,
                "run_id": None,
            },
        ],
    }

    directives = c5_pause.pause_scope(plan, alert)
    decision = c5_pause.evaluate_pause_decision(plan, alert)

    assert len(directives) == 2
    by_exec = {d["executor_repo"]: d for d in directives}
    assert set(by_exec) == {"bot", "manuscript"}
    assert set(by_exec["bot"]["paused_cells"]) == {"a", "c"}
    assert set(by_exec["manuscript"]["paused_cells"]) == {"b"}

    paused = set().union(*(d["paused_cells"] for d in directives))
    payload_has_pair_names = _payload_has_private_tokens(directives, plan)

    # M-side private audit tracks each comparison separately with version info
    cmp_by_id = {
        rec["comparison_id"]: rec for rec in decision["comparison_records"]
    }
    assert cmp_by_id["cmp-alpha-vs-gamma"]["affected"] is True
    assert "b" in cmp_by_id["cmp-alpha-vs-gamma"]["early_trusted_cells"]
    assert "b" in cmp_by_id["cmp-alpha-vs-gamma"]["pending_audit_cells"]
    assert cmp_by_id["cmp-alpha-vs-beta"]["affected"] is True
    assert "c" in cmp_by_id["cmp-alpha-vs-beta"]["indistinguishable_cells"]
    assert cmp_by_id["cmp-early-trusted-pair"]["affected"] is False
    assert "d" in decision["trusted_retained_cells"]
    assert set(decision["unrelated_cells"]) == {"d", "e"}

    # Missing Manuscript executor ack blocks release across all partitions
    bot_ack = _make_ack(decision, "bot")
    missing_rows = c5_pause.permit_release(decision, (bot_ack,))
    assert not _payload_has_private_tokens(missing_rows, plan)
    missing_ack = _as_ns(missing_rows[0])
    assert "manuscript" in missing_ack.missing_executors
    assert "missing_executor_ack" in missing_ack.blocking_reasons
    assert all(not r["resumable"] and not r["release_allowed"]
               for r in missing_rows)

    # Full acks allow releasing ONLY proved unrelated cells ('d' and 'e')
    man_ack = _make_ack(decision, "manuscript")
    ok_rows = c5_pause.permit_release(decision, (bot_ack, man_ack))
    assert not _payload_has_private_tokens(ok_rows, plan)
    ok_by_exec = {r["executor_repo"]: r for r in ok_rows}
    assert ok_by_exec["bot"]["resumable"] is True
    assert ok_by_exec["bot"]["release_allowed"] is True
    assert ok_by_exec["bot"]["decision_version"] == 2
    assert set(ok_by_exec["bot"]["released_cells"]) == {"d"}
    assert set(ok_by_exec["bot"]["still_paused_cells"]) == {"a", "c"}
    assert ok_by_exec["manuscript"]["release_allowed"] is True
    assert set(ok_by_exec["manuscript"]["released_cells"]) == {"e"}
    assert set(ok_by_exec["manuscript"]["still_paused_cells"]) == {"b"}

    # Replaying an older release decision after a newer pause (v3) is denied
    stale_rows = c5_pause.permit_release(
        decision,
        (bot_ack, man_ack),
        latest_decision_version=3,
        release_decision_version=2,
    )
    assert not _payload_has_private_tokens(stale_rows, plan)
    stale = _as_ns(stale_rows[0])
    assert "superseded_by_newer_pause" in stale.blocking_reasons
    assert all(not r["release_allowed"] and not r["resumable"]
               for r in stale_rows)

    # Exact Plan Task 19 required assertions
    assert paused == {"a", "b", "c"} and not payload_has_pair_names
    assert not missing_ack.resumable and not stale.release_allowed


def test_transitive_chain_closure_and_order_invariance() -> None:
    """Transitive multi-hop comparison closure a--b--c & deterministic hash."""
    base = c5_plan.thaw_row(_make_plan())
    base.pop("plan_digest", None)
    # Chain: cmp-1 pairs (a, b); cmp-2 pairs (b, c) by swapping arm_a/arm_b
    base["comparisons"] = [
        {
            "comparison_id": "cmp-hop-1",
            "arm_a_id": "arm-alpha",
            "arm_b_id": "arm-gamma",
            "comparison_unit": "single_turn",
            "target_factor": "nl2sql_service",
            "allowed_changed_fields": ["nl2sql_service_version"],
            "expected_direction": "two_sided",
            "applicable_stages": ["data_nl2sql"],
            "non_target_constraints": ["evidence_mode_equal"],
            "planned_cell_pairs": [
                {"left_cell_id": "a", "right_cell_id": "b"},
            ],
        },
        {
            "comparison_id": "cmp-hop-2",
            "arm_a_id": "arm-gamma",
            "arm_b_id": "arm-beta",
            "comparison_unit": "single_turn",
            "target_factor": "nl2sql_service",
            "allowed_changed_fields": ["nl2sql_service_version"],
            "expected_direction": "two_sided",
            "applicable_stages": ["data_nl2sql"],
            "non_target_constraints": ["evidence_mode_equal"],
            "planned_cell_pairs": [
                {"left_cell_id": "b", "right_cell_id": "c"},
            ],
        },
        {
            "comparison_id": "cmp-isolated",
            "arm_a_id": "arm-alpha",
            "arm_b_id": "arm-gamma",
            "comparison_unit": "single_turn",
            "target_factor": "nl2sql_service",
            "allowed_changed_fields": ["nl2sql_service_version"],
            "expected_direction": "two_sided",
            "applicable_stages": ["data_nl2sql"],
            "non_target_constraints": ["evidence_mode_equal"],
            "planned_cell_pairs": [
                {"left_cell_id": "d", "right_cell_id": "e"},
            ],
        },
    ]
    plan = c5_plan.freeze_plan(base)

    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-chain-01",
        "decision_version": 2,
        "prior_decision_version": 1,
        "trigger_kind": "dependency_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
            {
                "cell_id": "a",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v2",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T10:30:00.000Z",
            },
        ],
    }

    dec1 = c5_pause.evaluate_pause_decision(plan, alert)
    assert set(dec1["paused_cells"]) == {"a", "b", "c"}
    assert set(dec1["unrelated_cells"]) == {"d", "e"}
    cmp_map = {c["comparison_id"]: c for c in dec1["comparison_records"]}
    assert cmp_map["cmp-hop-1"]["affected"] is True
    assert cmp_map["cmp-hop-2"]["affected"] is True
    assert cmp_map["cmp-isolated"]["affected"] is False

    # Shuffled observation ordering yields identical digests
    shuffled_alert = copy.deepcopy(alert)
    shuffled_alert["cell_observations"] = list(
        reversed(alert["cell_observations"])
    )
    dec2 = c5_pause.evaluate_pause_decision(plan, shuffled_alert)
    assert dec1["scope_digest"] == dec2["scope_digest"]
    assert dec1["decision_digest"] == dec2["decision_digest"]
    assert [d["directive_digest"] for d in dec1["directives"]] == [
        d["directive_digest"] for d in dec2["directives"]
    ]


def test_unclear_boundary_expansion_and_full_experiment_halt() -> None:
    """Unclear boundary pauses shared-dep batches; unknown halts all cells."""
    plan = _make_plan()

    # 1) Unclear boundary (last_trusted_point=None) on dep-model-a:
    #    dep-model-a is used by 'a' and 'd' (both in batch-1).
    #    Expanding to batch-1 + comparison closure pauses a, b, c, d, e?
    #    Wait: 'd' in batch-1 pairs with 'e' in batch-3! Let's add batch-4
    #    with an independent cell 'f' so we verify unrelated batch survives!
    raw = c5_plan.thaw_row(plan)
    raw.pop("plan_digest", None)
    raw["batches"].append("batch-4")
    raw["scenarios"].append(
        {
            "scenario_id": "sc-3",
            "question_id": "q-3",
            "input_source_stratum": "independent",
            "initial_goal_id": "g-3",
            "initial_goal_digest": "3" * 64,
            "material_refs": ["mat-3"],
            "script_digest": None,
            "script_rules": None,
            "budget_policy": {
                "turn_tool_cap": 2,
                "scenario_tool_cap": 3,
                "max_turns": 2,
                "unit": "actual_outbound_attempt",
            },
            "gold": {"answer_key": "SECRET-GOLD-Q3"},
            "reviewers": ["SECRET-REV-03"],
        }
    )
    raw["cells"].append(
        {
            "cell_id": "f",
            "scenario_id": "sc-3",
            "replicate_id": "rep-1",
            "arm_id": "arm-beta",
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": 33,
            "batch_id": "batch-4",
            "executor_repo": "bot",
        }
    )
    plan4 = c5_plan.freeze_plan(raw)

    unclear_alert: dict[str, Any] = {
        "experiment_id": plan4["experiment_id"],
        "alert_id": "alert-unclear-01",
        "decision_version": 1,
        "trigger_kind": "dependency_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": None,
        "boundary_clear": False,
        "reported_cells": ["a"],
    }
    dec_unclear = c5_pause.evaluate_pause_decision(plan4, unclear_alert)
    assert dec_unclear["scope_mode"] == "shared_dependency_batches"
    assert dec_unclear["pause_all"] is False
    # batch-1 (a, d) expanded + comparison partners (b, c, e); batch-4 (f) safe
    assert set(dec_unclear["paused_cells"]) == {"a", "b", "c", "d", "e"}
    assert set(dec_unclear["unrelated_cells"]) == {"f"}

    # 2) Unclear boundary with unknown dependency_ref -> fail-closed halt all
    unbounded_alert: dict[str, Any] = {
        "experiment_id": plan4["experiment_id"],
        "alert_id": "alert-unbounded-01",
        "decision_version": 1,
        "trigger_kind": "unclear_boundary",
        "dependency_ref": "dep-unmapped-unknown",
        "boundary_clear": False,
    }
    dec_unbounded = c5_pause.evaluate_pause_decision(plan4, unbounded_alert)
    assert dec_unbounded["scope_mode"] == "full_experiment"
    assert dec_unbounded["pause_all"] is True
    assert set(dec_unbounded["paused_cells"]) == {
        "a", "b", "c", "d", "e", "f"
    }
    assert dec_unbounded["unrelated_cells"] == ()

    # 3) Explicit unknown_scope / global_integrity_failure -> full halt
    global_alert: dict[str, Any] = {
        "experiment_id": plan4["experiment_id"],
        "alert_id": "alert-global-01",
        "decision_version": 1,
        "trigger_kind": "global_integrity_failure",
        "scope_determinable": False,
    }
    dec_global = c5_pause.evaluate_pause_decision(plan4, global_alert)
    assert dec_global["scope_mode"] == "full_experiment"
    assert dec_global["pause_all"] is True
    assert set(dec_global["paused_cells"]) == {"a", "b", "c", "d", "e", "f"}
    assert all(d["pause_all"] is True for d in dec_global["directives"])
    # Full halt never releases any cell even after all executors ack
    acks_global = (
        _make_ack(dec_global, "bot"),
        _make_ack(dec_global, "manuscript"),
    )
    rel_global = c5_pause.permit_release(dec_global, acks_global)
    assert all(
        not r["release_allowed"]
        and not r["resumable"]
        and r["released_cells"] == ()
        and "full_experiment_halted" in r["blocking_reasons"]
        for r in rel_global
    )

    # 4) Early run WITHOUT synchronous proof cannot be retained as trusted
    no_sync_alert: dict[str, Any] = {
        "experiment_id": plan4["experiment_id"],
        "alert_id": "alert-nosync-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": False,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    dec_nosync = c5_pause.evaluate_pause_decision(plan4, no_sync_alert)
    assert "d" in dec_nosync["paused_cells"]
    assert "e" in dec_nosync["paused_cells"]
    assert "d" not in dec_nosync["trusted_retained_cells"]
    assert set(dec_nosync["unrelated_cells"]) == {"f"}


def test_pre_notice_executed_partners_pending_audit_and_not_voided() -> None:
    """Already-executed partners before pause notice keep records intact."""
    plan = _make_plan()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-prenotice-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "a",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v2",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T10:20:00.000Z",
                "run_id": "run-a-pre",
            },
            {
                "cell_id": "b",
                "dependency_refs": ["dep-nl2sql-c"],
                "observed_version": "nl2sql-v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:45:00.000Z",
                "run_id": "run-b-pre",
            },
            {
                "cell_id": "c",
                "dependency_refs": ["dep-model-b"],
                "executed": False,
            },
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
                "run_id": "run-d-early",
            },
        ],
    }
    decision = c5_pause.evaluate_pause_decision(plan, alert)
    pending_by_cell = {
        row["cell_id"]: row for row in decision["pending_audit_cells"]
    }
    assert set(pending_by_cell) == {"a", "b"}
    assert pending_by_cell["b"]["disposition"] == "pending_audit"
    assert pending_by_cell["b"]["execution_record_preserved"] is True
    assert pending_by_cell["b"]["voided"] is False
    assert pending_by_cell["b"]["run_id"] == "run-b-pre"
    assert pending_by_cell["b"]["version_status"] == "early_trusted"
    # Unexecuted partner 'c' is paused, not pending_audit
    assert "c" in decision["paused_cells"]
    assert "c" not in pending_by_cell
    # Early trusted unrelated cell 'd' is retained, not paused
    assert "d" in decision["trusted_retained_cells"]
    assert "d" not in pending_by_cell


def test_permit_release_refusal_gates_and_partition_selectivity() -> None:
    """Reject unreachable, un-reconciled, mismatched, or conflicting acks."""
    plan = _make_plan()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-gates-01",
        "decision_version": 2,
        "prior_decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    decision = c5_pause.evaluate_pause_decision(plan, alert)
    good_bot = _make_ack(decision, "bot")
    good_man = _make_ack(decision, "manuscript")

    # 1) Unreachable holder -> refused
    lost_man = _make_ack(decision, "manuscript", holder_reachable=False)
    r_lost = c5_pause.permit_release(decision, (good_bot, lost_man))
    assert all(
        not r["resumable"]
        and not r["release_allowed"]
        and "holder_unreachable" in r["blocking_reasons"]
        for r in r_lost
    )

    # 2) Missing stop watermark -> refused
    no_wm_man = _make_ack(decision, "manuscript", omit_watermark=True)
    r_nowm = c5_pause.permit_release(decision, (good_bot, no_wm_man))
    assert all(
        not r["release_allowed"]
        and "missing_permit_watermark" in r["blocking_reasons"]
        for r in r_nowm
    )

    # 3) In-flight permits not reconciled -> refused
    inflight_bot = _make_ack(
        decision,
        "bot",
        in_flight_reconciled=False,
        unresolved_in_flight_count=2,
    )
    r_inf = c5_pause.permit_release(decision, (inflight_bot, good_man))
    assert all(
        not r["release_allowed"]
        and "in_flight_unreconciled" in r["blocking_reasons"]
        for r in r_inf
    )

    # 4) Stale ack decision_version -> refused
    stale_ack_man = _make_ack(decision, "manuscript", decision_version=1)
    r_stale = c5_pause.permit_release(decision, (good_bot, stale_ack_man))
    assert all(
        not r["release_allowed"]
        and "stale_ack_decision_version" in r["blocking_reasons"]
        for r in r_stale
    )

    # 5) Executor reports newer active pause version -> superseded
    newer_bot = _make_ack(decision, "bot", current_decision_version=5)
    r_sup = c5_pause.permit_release(decision, (newer_bot, good_man))
    assert all(
        not r["release_allowed"]
        and "superseded_by_newer_pause" in r["blocking_reasons"]
        for r in r_sup
    )

    # 6) Conflicting duplicate acks (split-brain) -> refused
    conflict_man = _make_ack(
        decision, "manuscript", holder_ref="holder-man-rogue"
    )
    r_conf = c5_pause.permit_release(
        decision, (good_bot, good_man, conflict_man)
    )
    assert all(
        not r["release_allowed"]
        and "conflicting_executor_ack" in r["blocking_reasons"]
        for r in r_conf
    )

    # 7) Scope digest mismatch & incomplete paused cells -> refused
    bad_scope = _make_ack(decision, "manuscript", scope_digest="f" * 64)
    r_scope = c5_pause.permit_release(decision, (good_bot, bad_scope))
    assert all(
        not r["release_allowed"]
        and "scope_digest_mismatch" in r["blocking_reasons"]
        for r in r_scope
    )

    partial_bot = _make_ack(decision, "bot", paused_cells=("a",))
    r_part = c5_pause.permit_release(decision, (partial_bot, good_man))
    assert all(
        not r["release_allowed"]
        and "pause_scope_incomplete" in r["blocking_reasons"]
        for r in r_part
    )

    # 8) Non-monotonic explicit release_decision_version -> refused
    r_nonmono = c5_pause.permit_release(
        decision, (good_bot, good_man), release_decision_version=2
    )
    assert all(
        not r["release_allowed"]
        and "stale_release_decision" in r["blocking_reasons"]
        for r in r_nonmono
    )


def test_blind_leakage_and_closed_schema_hardening() -> None:
    """Zero blind leakage in alerts, acks, directives, and sanitized errors."""
    plan = _make_plan()

    # Forbidden blind keys in alert (including mixed-case variants)
    for bad_key in (
        "comparison_id",
        "partner_cell_id",
        "Partner_Cell_ID",
        "blind_key",
        "arm_label_private",
        "left_cell_id",
        "right_cell_id",
        "gold",
        "standard_answer",
    ):
        bad_alert: dict[str, Any] = {
            "experiment_id": plan["experiment_id"],
            "alert_id": "alert-bad-1",
            "decision_version": 1,
            "trigger_kind": "deployment_drift",
            "dependency_ref": "dep-model-a",
            "last_trusted_point": "2026-12-20T10:00:00.000Z",
            bad_key: "SENSITIVE-LEAK-TOKEN",
        }
        with pytest.raises(c5_pause.PauseContractError) as exc_info:
            c5_pause.pause_scope(plan, bad_alert)
        assert exc_info.value.code == "forbidden_blind_field"
        err_text = str(exc_info.value)
        assert "SENSITIVE-LEAK-TOKEN" not in err_text
        assert bad_key.lower() not in err_text.lower()

    # Forbidden blind key nested inside ack
    good_alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-ok-1",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
    }
    decision = c5_pause.evaluate_pause_decision(plan, good_alert)
    raw_ack = c5_plan.thaw_row(_make_ack(decision, "bot"))
    raw_ack["partner_cell_id"] = "b"
    with pytest.raises(c5_pause.PauseContractError) as ack_err:
        c5_pause.permit_release(decision, (raw_ack,))
    assert ack_err.value.code == "forbidden_blind_field"
    assert "partner_cell_id" not in str(ack_err.value).lower()

    # bool-as-int rejection
    bool_alert = copy.deepcopy(good_alert)
    bool_alert["decision_version"] = True
    with pytest.raises(c5_pause.PauseContractError) as bool_err:
        c5_pause.pause_scope(plan, bool_alert)
    assert bool_err.value.code == "invalid_type"

    # Extra unknown key rejected by closed schema
    extra_alert = copy.deepcopy(good_alert)
    extra_alert["extra_unapproved"] = "nope"
    with pytest.raises(c5_pause.PauseContractError) as extra_err:
        c5_pause.pause_scope(plan, extra_alert)
    assert extra_err.value.code == "unexpected_field"
    assert "extra_unapproved" not in str(extra_err.value)
    assert "nope" not in str(extra_err.value)

    # Non-monotonic decision_version <= prior_decision_version rejected
    nonmono_alert = copy.deepcopy(good_alert)
    nonmono_alert["prior_decision_version"] = 3
    nonmono_alert["decision_version"] = 3
    with pytest.raises(c5_pause.PauseContractError) as nm_err:
        c5_pause.pause_scope(plan, nonmono_alert)
    assert nm_err.value.code == "non_monotonic_decision_version"

    # ControlAuthorityRegistry also rejects forbidden blind keys in directives
    reg = c5_control.ControlAuthorityRegistry()
    bad_dir = c5_plan.thaw_row(decision["directives"][1])
    bad_dir["comparison_id"] = "cmp-alpha-vs-gamma"
    with pytest.raises(c5_control.ControlError) as ctrl_err:
        reg.apply_pause_directive(bad_dir)
    assert ctrl_err.value.code == "forbidden_blind_field"
    assert "cmp-alpha-vs-gamma" not in str(ctrl_err.value)
    assert "comparison_id" not in str(ctrl_err.value)


def test_control_workspace_pause_ack_release_and_replay_loop(
    tmp_path: Path,
) -> None:
    """Closed-loop integration: c5_pause <-> c5_control authority/workspace."""
    plan = _make_plan()
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id=plan["experiment_id"],
        holder_ref="holder-man-01",
        process_identity="proc-man-01",
        generation=1,
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "man_pause_ws.sqlite",
        experiment_id=plan["experiment_id"],
        batch_id="batch-2",
        observation_id="obs-pause-01",
        plan_digest=plan["plan_digest"],
        authority_registry=reg,
        grant=grant,
    )
    try:
        for cid, sc_id, q_id in (
            ("b", "sc-1", "q-1"),
            ("e", "sc-2", "q-2"),
        ):
            ws.register_cell(
                {
                    "experiment_id": plan["experiment_id"],
                    "cell_id": cid,
                    "scenario_id": sc_id,
                    "question_id": q_id,
                    "replicate_id": "rep-1",
                    "arm_id": "arm-gamma",
                    "input_variant": "original",
                    "budget_policy": {
                        "turn_tool_cap": 2,
                        "scenario_tool_cap": 3,
                        "max_turns": 2,
                        "unit": "actual_outbound_attempt",
                    },
                }
            )

        # Cell 'b' executes & settles BEFORE drift alert, plus leaves a
        # second permit in-flight so we verify reconciliation gating!
        p_b1 = ws.reserve(
            {
                "cell_id": "b",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "run-b-1",
                "call_id": "c1",
                "attempt_no": 1,
                "dispatch_id": "m-dp-b1",
                "created_ts": "2026-12-20T09:30:00.000Z",
            }
        )
        ws.consume(p_b1, now_ts="2026-12-20T09:30:01.000Z")
        ws.settle(
            {
                "dispatch_id": "m-dp-b1",
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "settled_ts": "2026-12-20T09:30:02.000Z",
            }
        )
        ws.commit_checkpoint(
            {
                "checkpoint_id": "cp-b-1",
                "cell_id": "b",
                "run_id": "run-b-1",
                "output_version": "out-v1",
                "material_digest": "a" * 64,
                "created_ts": "2026-12-20T09:30:03.000Z",
            }
        )
        # An in-flight permit on 'e' before pause hits
        p_e1 = ws.reserve(
            {
                "cell_id": "e",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "run-e-1",
                "call_id": "c1",
                "attempt_no": 1,
                "dispatch_id": "m-dp-e1",
                "created_ts": "2026-12-20T10:59:00.000Z",
            }
        )
        ws.consume(p_e1, now_ts="2026-12-20T10:59:01.000Z")

        # 1) Precautionary partition pause (v1) halts all local dispatches
        reg.apply_pause_directive(
            experiment_id=plan["experiment_id"],
            decision_version=1,
            pause_all=True,
        )

        # 2) M computes blind pause scope v2 and sends blind directive to M
        alert: dict[str, Any] = {
            "experiment_id": plan["experiment_id"],
            "plan_digest": plan["plan_digest"],
            "alert_id": "alert-loop-01",
            "decision_version": 2,
            "prior_decision_version": 1,
            "trigger_kind": "deployment_drift",
            "dependency_ref": "dep-model-a",
            "expected_version": "v1",
            "observed_version": "v2",
            "last_trusted_point": "2026-12-20T10:00:00.000Z",
            "reported_cells": ["a"],
            "cell_observations": [
                {
                    "cell_id": "b",
                    "dependency_refs": ["dep-nl2sql-c"],
                    "observed_version": "nl2sql-v1",
                    "verified_synchronous": True,
                    "executed": True,
                    "executed_ts": "2026-12-20T09:30:02.000Z",
                    "run_id": "run-b-1",
                },
                {
                    "cell_id": "d",
                    "dependency_refs": ["dep-model-a"],
                    "observed_version": "v1",
                    "verified_synchronous": True,
                    "executed": True,
                    "executed_ts": "2026-12-20T09:00:00.000Z",
                    "run_id": "run-d-1",
                },
            ],
        }
        decision_v2 = c5_pause.evaluate_pause_decision(plan, alert)
        man_dir_v2 = next(
            d for d in decision_v2["directives"]
            if d["executor_repo"] == "manuscript"
        )
        reg.apply_pause_directive(man_dir_v2)

        # Pre-notice execution records for 'b' are NEVER erased/voided
        assert len(ws.cell_attempts("b")) == 1
        assert ws.cell_budget_summary("b")["tool_attempts_charged"] == 1

        # Both 'b' and 'e' remain paused until release clears pause_all
        for blocked_cid in ("b", "e"):
            with pytest.raises(c5_control.ControlError) as p_err:
                ws.reserve(
                    {
                        "cell_id": blocked_cid,
                        "turn_id": "t2",
                        "turn_seq": 2,
                        "run_id": f"run-{blocked_cid}-2",
                        "call_id": "c-blocked",
                        "attempt_no": 1,
                        "dispatch_id": f"m-dp-{blocked_cid}-blocked",
                        "created_ts": "2026-12-20T11:05:00.000Z",
                    }
                )
            assert p_err.value.code == "dispatch_paused"

        # 3) Ack while 'e' still has an in-flight permit -> release REFUSED
        bot_ack_v2 = _make_ack(decision_v2, "bot")
        man_ack_pending = ws.build_pause_ack(
            recorded_ts="2026-12-20T11:06:00.000Z"
        )
        assert not _payload_has_private_tokens(man_ack_pending, plan)
        assert man_ack_pending["in_flight_reconciled"] is False
        assert man_ack_pending["unresolved_in_flight_count"] == 1
        denied_inf = c5_pause.permit_release(
            decision_v2, (bot_ack_v2, man_ack_pending)
        )
        assert all(not r["release_allowed"] for r in denied_inf)

        # 4) Reconcile 'm-dp-e1' -> rebuild ack -> release granted (v3)
        ws.reconcile_pending(
            "m-dp-e1",
            dispatch_confirmation="confirmed_sent",
            outcome="succeeded",
            settled_ts="2026-12-20T11:07:00.000Z",
        )
        man_ack_clean = c5_control.build_pause_ack(
            ws, recorded_ts="2026-12-20T11:08:00.000Z"
        )
        assert not _payload_has_private_tokens(man_ack_clean, plan)
        assert man_ack_clean["in_flight_reconciled"] is True
        assert man_ack_clean["unresolved_in_flight_count"] == 0
        wm = man_ack_clean["last_permit_watermark"]
        assert wm["last_dispatch_id"] == "m-dp-e1"
        assert wm["issued_permit_count"] == 2
        assert wm["unresolved_permit_count"] == 0

        rel_rows_v3 = c5_pause.permit_release(
            decision_v2, (bot_ack_v2, man_ack_clean)
        )
        man_rel_v3 = next(
            r for r in rel_rows_v3 if r["executor_repo"] == "manuscript"
        )
        assert man_rel_v3["release_allowed"] is True
        assert man_rel_v3["decision_version"] == 3
        assert man_rel_v3["released_cells"] == ("e",)
        assert man_rel_v3["still_paused_cells"] == ("b",)

        # 5) Apply release v3: 'e' resumes while 'b' stays paused!
        reg.apply_release_directive(man_rel_v3)
        p_e2 = ws.reserve(
            {
                "cell_id": "e",
                "turn_id": "t2",
                "turn_seq": 2,
                "run_id": "run-e-2",
                "call_id": "c2",
                "attempt_no": 1,
                "dispatch_id": "m-dp-e2",
                "created_ts": "2026-12-20T11:10:00.000Z",
            }
        )
        ws.consume(p_e2, now_ts="2026-12-20T11:10:01.000Z")
        with pytest.raises(c5_control.ControlError) as still_b:
            ws.reserve(
                {
                    "cell_id": "b",
                    "turn_id": "t2",
                    "turn_seq": 2,
                    "run_id": "run-b-2",
                    "call_id": "c2",
                    "attempt_no": 1,
                    "dispatch_id": "m-dp-b2",
                    "created_ts": "2026-12-20T11:10:02.000Z",
                }
            )
        assert still_b.value.code == "dispatch_paused"

        # 6) Newer pause v4 arrives; replaying old release v3 MUST fail!
        reg.apply_pause_directive(
            experiment_id=plan["experiment_id"],
            decision_version=4,
            cell_ids=["e"],
            scope_digest=audit_common.canonical_json_digest({"v": 4}),
        )
        with pytest.raises(c5_control.ControlError) as replay_err:
            reg.apply_release_directive(man_rel_v3)
        assert replay_err.value.code == "stale_pause_decision"
        assert reg.is_paused(plan["experiment_id"], "e") is True
        assert reg.is_paused(plan["experiment_id"], "b") is True

        # 7) Lost/unreachable authority blocks both reserve & release ack
        reg.set_reachable(False)
        with pytest.raises(c5_control.ControlError) as unreach_err:
            ws.reserve(
                {
                    "cell_id": "e",
                    "turn_id": "t2",
                    "turn_seq": 2,
                    "run_id": "run-e-3",
                    "call_id": "c3",
                    "attempt_no": 1,
                    "dispatch_id": "m-dp-e3",
                    "created_ts": "2026-12-20T11:12:00.000Z",
                }
            )
        assert unreach_err.value.code == "authority_unreachable"
        lost_ack = ws.build_pause_ack(
            recorded_ts="2026-12-20T11:12:01.000Z",
            decision_version=decision_v2["decision_version"],
            scope_digest=decision_v2["scope_digest"],
        )
        assert lost_ack["holder_reachable"] is False
        assert lost_ack["last_permit_watermark"] is None
        lost_rel = c5_pause.permit_release(decision_v2, (bot_ack_v2, lost_ack))
        assert all(
            not r["release_allowed"]
            and "holder_unreachable" in r["blocking_reasons"]
            for r in lost_rel
        )
    finally:
        ws.close()


def test_blind_value_smuggling_and_zero_unrelated_partition() -> None:
    """Block private tokens in dependency_ref & hold partitions with 0 safe."""
    plan = _make_plan()

    # 1) Trying to smuggle comparison_id via dependency_ref is blocked
    smuggle_alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-smuggle-01",
        "decision_version": 1,
        "trigger_kind": "dependency_drift",
        "dependency_ref": "cmp-alpha-vs-gamma",
        "expected_version": "v1",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
    }
    with pytest.raises(c5_pause.PauseContractError) as smuggle_err:
        c5_pause.pause_scope(plan, smuggle_alert)
    assert smuggle_err.value.code == "forbidden_blind_value"
    assert "cmp-alpha-vs-gamma" not in str(smuggle_err.value)

    # 2) Partition with zero unrelated cells stays on 'hold' while peer frees
    raw = c5_plan.thaw_row(plan)
    raw.pop("plan_digest", None)
    # Remove unrelated manuscript cell 'e' & cmp-early-trusted-pair so
    # manuscript ONLY owns paused cell 'b', while bot owns unrelated 'd'.
    raw["cells"] = [c for c in raw["cells"] if c["cell_id"] != "e"]
    raw["comparisons"] = [
        c for c in raw["comparisons"]
        if c["comparison_id"] != "cmp-early-trusted-pair"
    ]
    plan_no_e = c5_plan.freeze_plan(raw)
    alert_no_e: dict[str, Any] = {
        "experiment_id": plan_no_e["experiment_id"],
        "alert_id": "alert-no-e-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    dec = c5_pause.evaluate_pause_decision(plan_no_e, alert_no_e)
    bot_ack = _make_ack(dec, "bot")
    man_ack = _make_ack(dec, "manuscript")
    rows = c5_pause.permit_release(dec, (bot_ack, man_ack))
    by_exec = {r["executor_repo"]: r for r in rows}
    assert by_exec["bot"]["directive_kind"] == "release"
    assert by_exec["bot"]["release_allowed"] is True
    assert by_exec["bot"]["released_cells"] == ("d",)
    assert by_exec["manuscript"]["directive_kind"] == "hold"
    assert by_exec["manuscript"]["resumable"] is False
    assert by_exec["manuscript"]["release_allowed"] is False
    assert by_exec["manuscript"]["released_cells"] == ()
    assert by_exec["manuscript"]["still_paused_cells"] == ("b",)
    assert (
        "no_unrelated_cells_in_partition"
        in by_exec["manuscript"]["blocking_reasons"]
    )

    # 3) Extra ack from non-required executor reporting newer pause blocks
    bot_only_raw = c5_plan.thaw_row(plan_no_e)
    bot_only_raw.pop("plan_digest", None)
    bot_only_raw["comparisons"] = [
        c for c in bot_only_raw["comparisons"]
        if c["comparison_id"] == "cmp-alpha-vs-beta"
    ]
    bot_only_plan = c5_plan.freeze_plan(bot_only_raw)
    dec_bot_only = c5_pause.evaluate_pause_decision(bot_only_plan, alert_no_e)
    assert dec_bot_only["required_executors"] == ("bot",)
    ack_b = _make_ack(dec_bot_only, "bot")
    extra_man_ack = c5_pause.build_pause_ack(
        experiment_id=dec_bot_only["experiment_id"],
        plan_digest=dec_bot_only["plan_digest"],
        executor_repo="manuscript",
        holder_ref="holder-man-extra",
        authority_generation=1,
        decision_version=1,
        current_decision_version=9,
        scope_digest=dec_bot_only["scope_digest"],
        paused_confirmed=True,
        pause_all_applied=False,
        paused_cells=(),
        holder_reachable=True,
        last_permit_watermark={
            "authority_generation": 1,
            "issued_permit_count": 0,
            "last_dispatch_id": None,
            "unresolved_permit_count": 0,
            "recorded_ts": "2026-12-20T12:00:00.000Z",
        },
        in_flight_reconciled=True,
        unresolved_in_flight_count=0,
    )
    sup_rows = c5_pause.permit_release(dec_bot_only, (ack_b, extra_man_ack))
    assert all(
        not r["release_allowed"]
        and "superseded_by_newer_pause" in r["blocking_reasons"]
        for r in sup_rows
    )


def test_zero_permit_ack_and_tampered_release_rejections(
    tmp_path: Path,
) -> None:
    """Zero-permit workspace ack succeeds; tampered/hold releases fail."""
    plan = _make_plan()
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id=plan["experiment_id"],
        holder_ref="holder-man-zero",
        process_identity="proc-man-zero",
        generation=1,
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "zero_ws.sqlite",
        experiment_id=plan["experiment_id"],
        batch_id="batch-2",
        observation_id="obs-zero-01",
        plan_digest=plan["plan_digest"],
        authority_registry=reg,
        grant=grant,
    )
    try:
        alert: dict[str, Any] = {
            "experiment_id": plan["experiment_id"],
            "alert_id": "alert-zero-01",
            "decision_version": 1,
            "trigger_kind": "deployment_drift",
            "dependency_ref": "dep-model-a",
            "expected_version": "v1",
            "observed_version": "v2",
            "last_trusted_point": "2026-12-20T10:00:00.000Z",
            "reported_cells": ["a"],
            "cell_observations": [
                {
                    "cell_id": "d",
                    "dependency_refs": ["dep-model-a"],
                    "observed_version": "v1",
                    "verified_synchronous": True,
                    "executed": True,
                    "executed_ts": "2026-12-20T09:00:00.000Z",
                },
            ],
        }
        dec = c5_pause.evaluate_pause_decision(plan, alert)
        by_dir = {d["executor_repo"]: d for d in dec["directives"]}

        # Bot directive delivered to Manuscript registry -> rejected
        with pytest.raises(c5_control.ControlError) as wrong_exec:
            reg.apply_pause_directive(by_dir["bot"])
        assert wrong_exec.value.code == "invalid_executor"

        # Apply valid Manuscript directive and build zero-permit ack
        reg.apply_pause_directive(by_dir["manuscript"])
        zero_ack = ws.build_pause_ack(recorded_ts="2026-12-20T12:00:00.000Z")
        assert zero_ack["in_flight_reconciled"] is True
        assert zero_ack["last_permit_watermark"]["issued_permit_count"] == 0
        assert zero_ack["last_permit_watermark"]["last_dispatch_id"] is None

        # Applying a 'hold' directive as release -> rejected
        bot_ack = _make_ack(dec, "bot")
        hold_rows = c5_pause.permit_release(dec, (bot_ack,))
        man_hold = next(
            r for r in hold_rows if r["executor_repo"] == "manuscript"
        )
        with pytest.raises(c5_control.ControlError) as hold_err:
            reg.apply_release_directive(man_hold)
        assert hold_err.value.code == "invalid_directive_kind"

        # Tampered directive_digest -> rejected
        rel_rows = c5_pause.permit_release(dec, (bot_ack, zero_ack))
        man_rel = next(
            r for r in rel_rows if r["executor_repo"] == "manuscript"
        )
        tampered = c5_plan.thaw_row(man_rel)
        tampered["released_cells"] = ["b", "e"]
        with pytest.raises(c5_control.ControlError) as dig_err:
            reg.apply_release_directive(tampered)
        assert dig_err.value.code == "directive_digest_mismatch"

        # Mismatched scope_digest (even with recomputed digest) -> rejected
        bad_scope = c5_plan.thaw_row(man_rel)
        bad_scope.pop("directive_digest")
        bad_scope["scope_digest"] = "0" * 64
        bad_scope["directive_digest"] = audit_common.canonical_json_digest(
            bad_scope
        )
        with pytest.raises(c5_control.ControlError) as scope_err:
            reg.apply_release_directive(bad_scope)
        assert scope_err.value.code == "scope_digest_mismatch"
    finally:
        ws.close()


def test_blocker1_unmapped_dependency_and_empty_seed_fail_closed() -> None:
    """Unmapped dependency_ref or empty unproved seed halts full experiment."""
    plan = _make_plan()
    all_ids = {"a", "b", "c", "d", "e"}

    # 1) Unmapped dependency_ref with empty reported_cells -> full halt
    unmapped_empty: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-unmapped-1",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-not-in-plan-metadata",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "boundary_clear": True,
        "reported_cells": [],
    }
    dec1 = c5_pause.evaluate_pause_decision(plan, unmapped_empty)
    assert dec1["scope_mode"] == "full_experiment"
    assert dec1["pause_all"] is True
    assert set(dec1["paused_cells"]) == all_ids
    assert dec1["unrelated_cells"] == ()

    # 2) Unmapped dependency_ref even WITH reported_cells -> still full halt
    unmapped_reported = copy.deepcopy(unmapped_empty)
    unmapped_reported["alert_id"] = "alert-unmapped-2"
    unmapped_reported["reported_cells"] = ["a"]
    dec2 = c5_pause.evaluate_pause_decision(plan, unmapped_reported)
    assert dec2["scope_mode"] == "full_experiment"
    assert dec2["pause_all"] is True
    assert set(dec2["paused_cells"]) == all_ids

    # 3) All dependent cells proved early_trusted -> legitimately 0 paused
    all_trusted_alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-all-trusted-1",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "boundary_clear": True,
        "reported_cells": [],
        "cell_observations": [
            {
                "cell_id": "a",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:15:00.000Z",
            },
        ],
    }
    dec_ok = c5_pause.evaluate_pause_decision(plan, all_trusted_alert)
    assert dec_ok["scope_mode"] == "comparison_closure"
    assert dec_ok["pause_all"] is False
    assert dec_ok["paused_cells"] == ()
    assert set(dec_ok["trusted_retained_cells"]) == {"a", "d"}


def _sign_directive(raw: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in raw.items() if k != "directive_digest"}
    body["directive_digest"] = audit_common.canonical_json_digest(body)
    return body


def test_blocker2_control_release_bypass_and_sticky_full_halt(
    tmp_path: Path,
) -> None:
    """Block release state-machine bypasses, sticky full halt, & forged ack."""
    plan = _make_plan()
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id=plan["experiment_id"],
        holder_ref="holder-man-b2",
        process_identity="proc-man-b2",
        generation=1,
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "b2_ws.sqlite",
        experiment_id=plan["experiment_id"],
        batch_id="batch-2",
        observation_id="obs-b2-01",
        plan_digest=plan["plan_digest"],
        authority_registry=reg,
        grant=grant,
    )
    try:
        # 1) Local pause with scope_digest=None MUST NOT forge paused_confirmed
        reg.apply_pause_directive(
            experiment_id=plan["experiment_id"],
            decision_version=1,
            pause_all=True,
        )
        local_ack = ws.build_pause_ack(
            recorded_ts="2026-12-20T12:00:00.000Z",
            decision_version=1,
            scope_digest="a" * 64,
        )
        assert local_ack["paused_confirmed"] is False

        # Release against scope_digest=None state MUST fail
        forged_rel_v2 = _sign_directive(
            {
                "schema_version": 1,
                "pause_protocol_version": "c5-pause-v1",
                "directive_kind": "release",
                "experiment_id": plan["experiment_id"],
                "plan_digest": plan["plan_digest"],
                "executor_repo": "manuscript",
                "pause_decision_version": 1,
                "decision_version": 2,
                "resumable": True,
                "release_allowed": True,
                "pause_all": False,
                "released_cells": ["e"],
                "still_paused_cells": [],
                "blocking_reasons": [],
                "missing_executors": [],
                "scope_digest": "a" * 64,
            }
        )
        with pytest.raises(c5_control.ControlError) as noscope_err:
            reg.apply_release_directive(forged_rel_v2)
        assert noscope_err.value.code == "scope_digest_mismatch"

        # 2) Apply M scoped pause v2 pausing 'b'
        alert_v2: dict[str, Any] = {
            "experiment_id": plan["experiment_id"],
            "alert_id": "alert-b2-v2",
            "decision_version": 2,
            "prior_decision_version": 1,
            "trigger_kind": "deployment_drift",
            "dependency_ref": "dep-model-a",
            "expected_version": "v1",
            "observed_version": "v2",
            "last_trusted_point": "2026-12-20T10:00:00.000Z",
            "reported_cells": ["a"],
            "cell_observations": [
                {
                    "cell_id": "d",
                    "dependency_refs": ["dep-model-a"],
                    "observed_version": "v1",
                    "verified_synchronous": True,
                    "executed": True,
                    "executed_ts": "2026-12-20T09:00:00.000Z",
                },
            ],
        }
        dec_v2 = c5_pause.evaluate_pause_decision(plan, alert_v2)
        man_dir_v2 = next(
            d for d in dec_v2["directives"]
            if d["executor_repo"] == "manuscript"
        )
        reg.apply_pause_directive(man_dir_v2)

        base_rel: dict[str, Any] = {
            "schema_version": 1,
            "pause_protocol_version": "c5-pause-v1",
            "directive_kind": "release",
            "experiment_id": plan["experiment_id"],
            "plan_digest": plan["plan_digest"],
            "executor_repo": "manuscript",
            "pause_decision_version": 2,
            "decision_version": 3,
            "resumable": True,
            "release_allowed": True,
            "pause_all": False,
            "released_cells": ["e"],
            "still_paused_cells": ["b"],
            "blocking_reasons": [],
            "missing_executors": [],
            "scope_digest": dec_v2["scope_digest"],
        }

        # Reject non-empty blocking_reasons, missing_executors, pause_all=True,
        # empty released_cells, mismatched plan_digest, and releasing 'b'
        for bad_mut, expected_code in (
            ({"blocking_reasons": ["in_flight_unreconciled"]},
             "release_not_allowed"),
            ({"missing_executors": ["bot"]}, "release_not_allowed"),
            ({"pause_all": True}, "release_not_allowed"),
            ({"released_cells": []}, "empty_release_scope"),
            ({"plan_digest": "f" * 64}, "plan_digest_mismatch"),
            ({"released_cells": ["b"], "still_paused_cells": []},
             "release_paused_cell_forbidden"),
        ):
            cand = copy.deepcopy(base_rel)
            cand.update(bad_mut)
            with pytest.raises(c5_control.ControlError) as rel_err:
                reg.apply_release_directive(_sign_directive(cand))
            assert rel_err.value.code == expected_code

        # 3) M full_experiment halt v3 is STICKY & blocks any later release
        alert_full: dict[str, Any] = {
            "experiment_id": plan["experiment_id"],
            "alert_id": "alert-b2-full",
            "decision_version": 3,
            "prior_decision_version": 2,
            "trigger_kind": "global_integrity_failure",
            "scope_determinable": False,
        }
        dec_full = c5_pause.evaluate_pause_decision(plan, alert_full)
        man_dir_full = next(
            d for d in dec_full["directives"]
            if d["executor_repo"] == "manuscript"
        )
        reg.apply_pause_directive(man_dir_full)
        rel_after_full = copy.deepcopy(base_rel)
        rel_after_full["pause_decision_version"] = 3
        rel_after_full["decision_version"] = 4
        rel_after_full["scope_digest"] = dec_full["scope_digest"]
        rel_after_full["released_cells"] = ["z"]
        rel_after_full["still_paused_cells"] = ["b", "e"]
        with pytest.raises(c5_control.ControlError) as full_err:
            reg.apply_release_directive(_sign_directive(rel_after_full))
        assert full_err.value.code == "full_experiment_halted"
    finally:
        ws.close()


def test_blocker3_permit_release_validates_decision_integrity() -> None:
    """_validate_decision recomputes scope/decision digest & exec coverage."""
    plan = _make_plan()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-b3-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    dec = c5_pause.evaluate_pause_decision(plan, alert)
    acks = (_make_ack(dec, "bot"), _make_ack(dec, "manuscript"))

    # 1) Tampered scope_digest (even without decision_digest) -> rejected
    bad_sd = c5_plan.thaw_row(dec)
    bad_sd.pop("decision_digest")
    bad_sd["scope_digest"] = "1" * 64
    with pytest.raises(c5_pause.PauseContractError) as sd_err:
        c5_pause.permit_release(bad_sd, acks)
    assert sd_err.value.code == "scope_digest_mismatch"

    # 2) Tampered decision_digest -> rejected
    bad_dd = c5_plan.thaw_row(dec)
    bad_dd["unrelated_cells"] = ["d"]
    with pytest.raises(c5_pause.PauseContractError) as dd_err:
        c5_pause.permit_release(bad_dd, acks)
    assert dd_err.value.code == "decision_digest_mismatch"

    # 3) Missing paused cell executor from required_executors -> rejected
    bad_exec = c5_plan.thaw_row(dec)
    bad_exec.pop("decision_digest")
    bad_exec["required_executors"] = ["bot"]
    with pytest.raises(c5_pause.PauseContractError) as ex_err:
        c5_pause.permit_release(bad_exec, acks)
    assert ex_err.value.code == "missing_required_executor"

    # 4) scope_mode="full_experiment" with pause_all=False -> rejected
    bad_mode = c5_plan.thaw_row(dec)
    bad_mode.pop("decision_digest")
    bad_mode["scope_mode"] = "full_experiment"
    bad_mode["pause_all"] = False
    with pytest.raises(c5_pause.PauseContractError) as mode_err:
        c5_pause.permit_release(bad_mode, acks)
    assert mode_err.value.code == "invalid_pause_scope_state"

    # 5) Invalid optional key type in decision -> rejected
    bad_opt = c5_plan.thaw_row(dec)
    bad_opt.pop("decision_digest")
    bad_opt["trusted_retained_cells"] = "not-a-list"
    with pytest.raises(c5_pause.PauseContractError) as opt_err:
        c5_pause.permit_release(bad_opt, acks)
    assert opt_err.value.code == "invalid_type"


def test_major1_short_cmp_id_no_false_positive_and_deep_token_scan() -> None:
    """Short cmp_id='c5'/'c1' must not crash; nested gold/rev leaks fail."""
    raw = c5_plan.thaw_row(_make_plan())
    raw.pop("plan_digest", None)
    raw["comparisons"][0]["comparison_id"] = "c5"
    raw["comparisons"][1]["comparison_id"] = "c1"
    raw["scenarios"][0]["gold"] = {
        "layer1": [{"deep_answer": "DEEP-GOLD-SECRET-99"}]
    }
    raw["scenarios"][0]["reviewers"] = [
        {"reviewer_meta": {"alias": "DEEP-REVIEWER-88"}}
    ]
    plan = c5_plan.freeze_plan(raw)

    # 1) Legitimate alert & release with comparison_id='c5'/'c1' MUST succeed
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-clean-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    dec = c5_pause.evaluate_pause_decision(plan, alert)
    assert set(dec["paused_cells"]) == {"a", "b", "c"}
    bot_ack = _make_ack(dec, "bot")
    man_ack = _make_ack(dec, "manuscript")
    rel = c5_pause.permit_release(dec, (bot_ack, man_ack))
    assert all(r["release_allowed"] is True for r in rel)

    # 2) Nested gold/reviewer smuggled in alert free fields MUST be blocked
    for bad_field, bad_val in (
        ("alert_id", "alert-DEEP-GOLD-SECRET-99"),
        ("observed_version", "v2-DEEP-REVIEWER-88"),
    ):
        leak_alert = copy.deepcopy(alert)
        leak_alert[bad_field] = bad_val
        with pytest.raises(c5_pause.PauseContractError) as leak_err:
            c5_pause.pause_scope(plan, leak_alert)
        assert leak_err.value.code == "forbidden_blind_value"
        assert "DEEP-GOLD" not in str(leak_err.value)
        assert "DEEP-REVIEWER" not in str(leak_err.value)

    leak_obs_alert = copy.deepcopy(alert)
    leak_obs_alert["cell_observations"][0]["run_id"] = (
        "run-DEEP-GOLD-SECRET-99"
    )
    with pytest.raises(c5_pause.PauseContractError) as obs_err:
        c5_pause.pause_scope(plan, leak_obs_alert)
    assert obs_err.value.code == "forbidden_blind_value"

    # 3) Private tokens smuggled into ack holder_ref / last_dispatch_id blocked
    bad_holder_ack = _make_ack(
        dec, "bot", holder_ref="holder-DEEP-REVIEWER-88"
    )
    with pytest.raises(c5_pause.PauseContractError) as ack_h_err:
        c5_pause.permit_release(dec, (bad_holder_ack, man_ack))
    assert ack_h_err.value.code == "forbidden_blind_value"

    bad_wm_ack = _make_ack(
        dec,
        "bot",
        last_permit_watermark={
            "authority_generation": 1,
            "issued_permit_count": 1,
            "last_dispatch_id": "dp-SecretModelAlphaArm",
            "unresolved_permit_count": 0,
            "recorded_ts": "2026-12-20T12:05:00.000Z",
        },
    )
    with pytest.raises(c5_pause.PauseContractError) as ack_wm_err:
        c5_pause.permit_release(dec, (bad_wm_ack, man_ack))
    assert ack_wm_err.value.code == "forbidden_blind_value"


def test_major2_control_surrogates_and_closed_scope_summary() -> None:
    """Unpaired surrogates raise ControlError; scope_summary is closed."""
    # 1) Unpaired surrogate in freeze_value / thaw_value -> ControlError
    with pytest.raises(c5_control.ControlError) as frz_err:
        c5_control.freeze_value({"bad\ud800key": "ok"})
    assert frz_err.value.code == "invalid_string"
    with pytest.raises(c5_control.ControlError) as thw_err:
        c5_control.thaw_value({"k": "bad\ud800val"})
    assert thw_err.value.code == "invalid_string"

    plan = _make_plan()
    reg = c5_control.ControlAuthorityRegistry()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-m2-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
    }
    dec = c5_pause.evaluate_pause_decision(plan, alert)
    man_dir = c5_plan.thaw_row(
        next(
            d for d in dec["directives"]
            if d["executor_repo"] == "manuscript"
        )
    )

    # 2) Surrogate inside directive -> ControlError (never UnicodeEncodeError)
    surr_dir = copy.deepcopy(man_dir)
    surr_dir["scope_summary"]["reason_code"] = "bad\ud800reason"
    with pytest.raises(c5_control.ControlError) as surr_err:
        reg.apply_pause_directive(surr_dir)
    assert surr_err.value.code == "invalid_string"

    # 3) Closed scope_summary: extra key, bool-as-int, count mismatch
    for bad_sum, code in (
        ({**man_dir["scope_summary"], "extra": 1}, "unexpected_field"),
        ({**man_dir["scope_summary"], "paused_cell_count": True},
         "invalid_type"),
        ({**man_dir["scope_summary"], "paused_cell_count": 99},
         "invalid_value"),
        ({**man_dir["scope_summary"], "scope_mode": "full_experiment"},
         "invalid_value"),
    ):
        cand = copy.deepcopy(man_dir)
        cand["scope_summary"] = bad_sum
        with pytest.raises(c5_control.ControlError) as sum_err:
            reg.apply_pause_directive(_sign_directive(cand))
        assert sum_err.value.code == code


def test_major3_ack_current_version_watermark_and_optional_digest() -> None:
    """Check stale current_decision_version, watermark invariants, & digest."""
    plan = _make_plan()
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-m3-01",
        "decision_version": 2,
        "prior_decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
        ],
    }
    dec = c5_pause.evaluate_pause_decision(plan, alert)
    good_bot = _make_ack(dec, "bot")
    good_man = _make_ack(dec, "manuscript")

    # 1) current_decision_version < decision_version -> refused as stale
    stale_cur = _make_ack(
        dec, "manuscript", decision_version=2, current_decision_version=1
    )
    r_sc = c5_pause.permit_release(dec, (good_bot, stale_cur))
    assert all(
        not r["release_allowed"]
        and "stale_ack_decision_version" in r["blocking_reasons"]
        for r in r_sc
    )

    # 2) Watermark self-consistency violations -> PauseContractError
    for bad_wm, unres in (
        (
            {
                "authority_generation": 1,
                "issued_permit_count": 1,
                "last_dispatch_id": None,
                "unresolved_permit_count": 0,
                "recorded_ts": "2026-12-20T12:05:00.000Z",
            },
            0,
        ),
        (
            {
                "authority_generation": 1,
                "issued_permit_count": 0,
                "last_dispatch_id": "dp-stray",
                "unresolved_permit_count": 0,
                "recorded_ts": "2026-12-20T12:05:00.000Z",
            },
            0,
        ),
        (
            {
                "authority_generation": 1,
                "issued_permit_count": 1,
                "last_dispatch_id": "dp-1",
                "unresolved_permit_count": 2,
                "recorded_ts": "2026-12-20T12:05:00.000Z",
            },
            2,
        ),
        (
            {
                "authority_generation": 1,
                "issued_permit_count": 2,
                "last_dispatch_id": "dp-2",
                "unresolved_permit_count": 0,
                "recorded_ts": "2026-12-20T12:05:00.000Z",
            },
            1,
        ),
    ):
        with pytest.raises(c5_pause.PauseContractError) as wm_err:
            _make_ack(
                dec,
                "manuscript",
                last_permit_watermark=bad_wm,
                unresolved_in_flight_count=unres,
            )
        assert wm_err.value.code == "inconsistent_watermark"

    # 3) MINOR-2: external ack omitting optional current_decision_version with
    #    valid ack_digest over actual keys MUST succeed
    ext_man = c5_plan.thaw_row(good_man)
    ext_man.pop("ack_digest")
    ext_man.pop("current_decision_version")
    ext_man["ack_digest"] = audit_common.canonical_json_digest(ext_man)
    ok_rows = c5_pause.permit_release(dec, (good_bot, ext_man))
    assert all(r["release_allowed"] is True for r in ok_rows)

    # 4) Extra non-required executor ack with generation mismatch -> refused
    raw_bot_only = c5_plan.thaw_row(plan)
    raw_bot_only.pop("plan_digest", None)
    raw_bot_only["comparisons"] = [
        c for c in raw_bot_only["comparisons"]
        if c["comparison_id"] == "cmp-alpha-vs-beta"
    ]
    plan_bo = c5_plan.freeze_plan(raw_bot_only)
    dec_bo = c5_pause.evaluate_pause_decision(plan_bo, alert)
    ack_bo = _make_ack(dec_bo, "bot")
    extra_bad_gen = c5_pause.build_pause_ack(
        experiment_id=dec_bo["experiment_id"],
        plan_digest=dec_bo["plan_digest"],
        executor_repo="manuscript",
        holder_ref="holder-man-extra",
        authority_generation=2,
        decision_version=2,
        scope_digest=dec_bo["scope_digest"],
        paused_confirmed=True,
        pause_all_applied=False,
        paused_cells=(),
        holder_reachable=True,
        last_permit_watermark={
            "authority_generation": 1,
            "issued_permit_count": 0,
            "last_dispatch_id": None,
            "unresolved_permit_count": 0,
            "recorded_ts": "2026-12-20T12:05:00.000Z",
        },
        in_flight_reconciled=True,
        unresolved_in_flight_count=0,
    )
    gen_rows = c5_pause.permit_release(dec_bo, (ack_bo, extra_bad_gen))
    assert all(
        not r["release_allowed"]
        and "watermark_generation_mismatch" in r["blocking_reasons"]
        for r in gen_rows
    )


def test_major4_and_minor1_non_dep_indist_inflight_and_boundary_conflict(
) -> None:
    """Non-dep version_indistinguishable pauses closure; in_flight audited."""
    plan = _make_plan()

    # 1) Cell 'e' (not using dep-model-a) has version_indistinguishable=True ->
    #    MUST pause 'e' and pull partner 'd' via cmp-early-trusted-pair!
    #    Cell 'c' has executed=False, in_flight=True -> MUST appear in
    #    pending_audit_cells without voiding!
    alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-m4-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "reported_cells": ["a"],
        "cell_observations": [
            {
                "cell_id": "c",
                "dependency_refs": ["dep-model-b"],
                "executed": False,
                "in_flight": True,
                "run_id": "run-c-inflight",
            },
            {
                "cell_id": "d",
                "dependency_refs": ["dep-model-a"],
                "observed_version": "v1",
                "verified_synchronous": True,
                "executed": True,
                "executed_ts": "2026-12-20T09:00:00.000Z",
            },
            {
                "cell_id": "e",
                "dependency_refs": ["dep-nl2sql-c"],
                "version_indistinguishable": True,
                "executed": True,
                "executed_ts": "2026-12-20T10:30:00.000Z",
                "run_id": "run-e-indist",
            },
        ],
    }
    dec = c5_pause.evaluate_pause_decision(plan, alert)
    assert set(dec["paused_cells"]) == {"a", "b", "c", "d", "e"}
    pending_by_cell = {r["cell_id"]: r for r in dec["pending_audit_cells"]}
    assert "c" in pending_by_cell
    assert pending_by_cell["c"]["in_flight"] is True
    assert pending_by_cell["c"]["executed"] is False
    assert pending_by_cell["c"]["disposition"] == "pending_audit"
    assert pending_by_cell["c"]["execution_record_preserved"] is True
    assert pending_by_cell["c"]["voided"] is False
    cmp_map = {r["comparison_id"]: r for r in dec["comparison_records"]}
    assert "c" in cmp_map["cmp-alpha-vs-beta"]["pending_audit_cells"]
    assert cmp_map["cmp-early-trusted-pair"]["affected"] is True
    assert "e" in cmp_map["cmp-early-trusted-pair"]["indistinguishable_cells"]

    # 2) MINOR-1: boundary_clear=True + non-empty shared_dependency_batches
    #    MUST NOT be silently ignored (raises conflicting_boundary_scope)
    conflict_alert: dict[str, Any] = {
        "experiment_id": plan["experiment_id"],
        "alert_id": "alert-minor1-01",
        "decision_version": 1,
        "trigger_kind": "deployment_drift",
        "dependency_ref": "dep-model-a",
        "expected_version": "v1",
        "observed_version": "v2",
        "last_trusted_point": "2026-12-20T10:00:00.000Z",
        "boundary_clear": True,
        "reported_cells": ["a"],
        "shared_dependency_batches": ["batch-2"],
    }
    with pytest.raises(c5_pause.PauseContractError) as conf_err:
        c5_pause.pause_scope(plan, conflict_alert)
    assert conf_err.value.code == "conflicting_boundary_scope"
