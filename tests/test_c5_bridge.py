"""Tests for the Manuscript side of C5 Task 07 offline cross-repo bridge."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_digests
from scripts import c5_plan
from scripts import c5_reader
from tests import c5_bridge

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDORED_PACK_DIR = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
)
SYNTH_PLAN_SHA = "b" * 40
SYNTH_PRODUCER_SHA = "c" * 40
FIXED_NOW_TS = "2026-12-19T01:00:00.000Z"


def _dynamic_trust_window() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end = (now + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return start, end


def _stdlib_canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _stdlib_digest(payload: Any) -> str:
    return hashlib.sha256(_stdlib_canonical_bytes(payload)).hexdigest()


def _independently_reviewed_expected_projection() -> tuple[
    dict[str, Any], str, str, str
]:
    """Hand-checked independent pilot plan/projection vector and digests."""
    plan_body: dict[str, Any] = {
        "schema_version": 1,
        "plan_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-pilot-01",
        "plan_version": "plan-pilot-v1",
        "batches": ["batch-pilot-1"],
        "arms": [
            {
                "arm_id": "arm-pilot-a",
                "requested_config": "cfg-pilot-chat-a-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-a",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
                "arm_label_private": "private-baseline-arm",
            },
            {
                "arm_id": "arm-pilot-b",
                "requested_config": "cfg-pilot-chat-b-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-b",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
                "arm_label_private": "private-candidate-arm",
            },
        ],
        "scenarios": [
            {
                "scenario_id": "sc-pilot-chat-001",
                "question_id": "q-pilot-chat-001",
                "input_source_stratum": "none",
                "initial_goal_id": "goal-pilot-001",
                "initial_goal_digest": "a" * 64,
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": {
                    "turn_tool_cap": 2,
                    "scenario_tool_cap": 4,
                    "max_turns": 1,
                    "unit": "actual_outbound_attempt",
                },
                "gold": {"answer_key": "SYNTHETIC_GOLD_PRIVATE_991"},
                "reviewers": ["REV-PRIVATE-01"],
            }
        ],
        "cells": [
            {
                "cell_id": "cell-pilot-a-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-a",
                "batch_id": "batch-pilot-1",
                "executor_repo": "bot",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
            {
                "cell_id": "cell-pilot-b-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-b",
                "batch_id": "batch-pilot-1",
                "executor_repo": "bot",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
        ],
        "comparisons": [
            {
                "comparison_id": "cmp-pilot-model",
                "arm_a_id": "arm-pilot-a",
                "arm_b_id": "arm-pilot-b",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": [
                    "bound_model",
                    "deployment_verified_version",
                ],
                "expected_direction": "b_gt_a",
                "applicable_stages": ["chat_generate"],
                "non_target_constraints": [
                    "evidence_mode",
                    "workflow_profile",
                ],
                "planned_cell_pairs": [
                    {
                        "left_cell_id": "cell-pilot-a-r1",
                        "right_cell_id": "cell-pilot-b-r1",
                    }
                ],
            }
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-pilot-v1",
            "evaluation_form": "single_answer",
            "scorer_version": "scorer-pilot-v1",
            "blinding_version": "blind-pilot-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }
    plan_digest = _stdlib_digest(plan_body)
    assigned_digest = _stdlib_digest(["cell-pilot-a-r1", "cell-pilot-b-r1"])
    proj_body: dict[str, Any] = {
        "schema_version": 1,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-pilot-01",
        "plan_digest": plan_digest,
        "executor_repo": "bot",
        "batch_id": "batch-pilot-1",
        "assigned_cell_set_digest": assigned_digest,
        "assigned_cells": [
            {
                "cell_id": "cell-pilot-a-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-a",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
            {
                "cell_id": "cell-pilot-b-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-b",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
        ],
        "arms": [
            {
                "arm_id": "arm-pilot-a",
                "requested_config": "cfg-pilot-chat-a-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-a",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
            },
            {
                "arm_id": "arm-pilot-b",
                "requested_config": "cfg-pilot-chat-b-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-b",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
            },
        ],
        "scenarios": [
            {
                "scenario_id": "sc-pilot-chat-001",
                "question_id": "q-pilot-chat-001",
                "input_source_stratum": "none",
                "initial_goal_id": "goal-pilot-001",
                "initial_goal_digest": "a" * 64,
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": {
                    "turn_tool_cap": 2,
                    "scenario_tool_cap": 4,
                    "max_turns": 1,
                    "unit": "actual_outbound_attempt",
                },
            }
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }
    proj_digest = _stdlib_digest(proj_body)
    expected_projection = {**proj_body, "projection_digest": proj_digest}
    return expected_projection, plan_digest, proj_digest, assigned_digest


def _collect_all_keys(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict) or hasattr(node, "items"):
        for key, value in node.items():
            keys.add(str(key))
            keys.update(_collect_all_keys(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            keys.update(_collect_all_keys(item))
    return keys


def _git_head() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _source_meta() -> dict[str, Any]:
    raw = (VENDORED_PACK_DIR / "SOURCE.json").read_bytes()
    doc = audit_common.load_strict_json_bytes(raw)
    assert isinstance(doc, dict)
    return doc


def _write_trust_lock(
    path: Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _, plan_digest, proj_digest, _ = (
        _independently_reviewed_expected_projection()
    )
    src = _source_meta()
    valid_from_ts, valid_until_ts = _dynamic_trust_window()
    lock: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "exp-c5-pilot-01",
        "executor_repo": "bot",
        "batch_id": "batch-pilot-1",
        "observation_id": "obs-pilot-1",
        "authority_generation": 1,
        "holder_ref": "holder-pilot-01",
        "def_sha": src["commit"],
        "plan_sha": SYNTH_PLAN_SHA,
        "producer_sha": SYNTH_PRODUCER_SHA,
        "reader_sha": _git_head(),
        "contract_version": 1,
        "projection_protocol_version": "c5-plan-v1",
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "allowed_scope": "offline_synthetic",
        "valid_from_ts": valid_from_ts,
        "valid_until_ts": valid_until_ts,
        "revoked": False,
    }
    if overrides:
        lock.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audit_common.canonical_json_bytes(lock) + b"\n")
    return lock


def _make_cell_records(
    projection: dict[str, Any],
    cell: dict[str, Any],
    *,
    failed: bool,
    bound_model: str,
    dep_version: str,
    started_ts: str,
    finished_ts: str,
    observation_mode: str = "synthetic",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    arm = next(
        a for a in projection["arms"] if a["arm_id"] == cell["arm_id"]
    )
    sc = next(
        s
        for s in projection["scenarios"]
        if s["scenario_id"] == cell["scenario_id"]
    )
    cid = cell["cell_id"]
    exp_id = projection["experiment_id"]
    turn_id = f"turn-{cid}-1"
    run_id = f"run-{cid}-1"
    stage_id = f"stage-{cid}-1"
    unit_id = f"unit-{cid}-1"
    call_id = f"call-{cid}-1"
    disp_id = f"disp-{cid}-1"
    stream_id = f"stream-{cid}"
    producer_id = "bot-pilot-stub"

    history_dig = c5_digests.context_digest([])
    in_dig = c5_digests.input_digest(
        {
            "context_digest": history_dig,
            "evidence_snapshot": None,
            "materials": [],
            "question": f"Synthetic query {sc['question_id']}",
        }
    )
    out_dig = (
        None
        if failed
        else audit_common.canonical_json_digest(
            {"cell_id": cid, "bound_model": bound_model}
        )
    )
    tpl_sha = audit_common.canonical_json_digest(
        {"template": "chat-direct-v1-prompt"}
    )
    prompt_tpls = [{"template_id": "tpl-chat-v1", "sha256": tpl_sha}]
    usage = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 96,
        "completion_tokens": 0 if failed else 32,
        "cost_usd": 0.5,
        "duration_ms": 120,
        "has_unknown_usage": False,
    }
    err_code = "synth_backend_503" if failed else None
    status = "failed" if failed else "succeeded"
    rerank_off = {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
    }
    gen_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "frequency_penalty": None,
        "presence_penalty": None,
        "n": 1,
        "max_tokens": 256,
        "reasoning_effort": None,
        "response_format_type": "text",
        "missing_evidence_reasons": [],
    }

    stage_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "turn_id": turn_id,
        "turn_seq": 1,
        "run_id": run_id,
        "business_attempt_no": 1,
        "stage_id": stage_id,
        "stage_order": 0,
        "stage_entry_seq": 1,
        "stage_key": "chat_generate",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": c5_digests.stage_section_digest(
            "initial_turn", [in_dig]
        ),
        "stage_input_digest": in_dig,
        "stage_output_digest": out_dig,
        "evidence_digest": None,
        "evidence_access_digest": None,
        "prompt_templates": prompt_tpls,
        "prompt_digest": c5_digests.prompt_templates_digest(prompt_tpls),
        "tool_permissions": ["chat_generate"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": f"cache-{cid}",
        "dedup_identity": f"dedup-{cid}",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "expected_unit_ids": [unit_id],
        "expected_units_ref": None,
        "stage_status": status,
        "aggregation_status": "failed" if failed else "complete",
        "missing_evidence_reasons": [],
    }
    unit_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "turn_id": turn_id,
        "turn_seq": 1,
        "run_id": run_id,
        "business_attempt_no": 1,
        "stage_id": stage_id,
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": unit_id,
        "unit_index": 0,
        "unit_status": status,
        "selected_output_status": "none" if failed else "unit_output",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": out_dig,
        "material_ref": None if failed else f"mat-{unit_id}",
        "checkpoint_ref": None if failed else f"ckpt-{unit_id}",
        "missing_evidence_reasons": [],
    }
    attempt_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "turn_id": turn_id,
        "turn_seq": 1,
        "run_id": run_id,
        "business_attempt_no": 1,
        "stage_id": stage_id,
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": unit_id,
        "unit_index": 0,
        "role_key": "generator",
        "call_id": call_id,
        "attempt_no": 1,
        "dispatch_id": disp_id,
        "parent_call_id": None,
        "call_category": "model",
        "counts_against_tool_budget": False,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": audit_common.canonical_json_digest(
            {
                "input_digest": in_dig,
                "bound_model": bound_model,
                "seed_sent": cell["seed_requested"],
            }
        ),
        "response_digest": out_dig,
        "requested_model": arm["model_profile"],
        "bound_model": bound_model,
        "reported_model": f"{bound_model}-2026",
        "deployment_verified_version": dep_version,
        "deployment_evidence_digest": audit_common.canonical_json_digest(
            {"dep": dep_version}
        ),
        "model_fallback_reason": None,
        "seed_sent": cell["seed_requested"],
        "seed_verification": "verified",
        "retrieval_mode": "none",
        "retrieval_scope_digest": None,
        "internal_rerank": dict(rerank_off),
        "external_rerank": dict(rerank_off),
        "service_version": None,
        "data_snapshot_version": None,
        "generation_params": dict(gen_params),
        "policy_deviation_codes": [],
        "usage": dict(usage),
        "started_ts": started_ts,
        "finished_ts": finished_ts,
        "outcome": status,
        "error_code": err_code,
        "missing_evidence_reasons": [],
    }
    event_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "subject_kind": "attempt",
        "subject_id": disp_id,
        "run_id": run_id,
        "role_key": "generator",
        "producer_id": producer_id,
        "stream_id": stream_id,
        "seq": 1,
        "event_id": f"evt-{cid}-1",
        "event_ts": started_ts,
        "recorded_ts": finished_ts,
        "causal_refs": [],
        "event_type": "dispatch_confirmed",
        "reason_code": err_code,
        "dispatch_id": disp_id,
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": None,
        "evidence_ref": None,
    }
    run_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "turn_id": turn_id,
        "turn_seq": 1,
        "run_id": run_id,
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": f"bot-{run_id}",
        "origin": "standalone",
        "submission_id": None,
        "requested_config": arm["requested_config"],
        "workflow_profile": arm["workflow_profile"],
        "workflow_version": "wf-1.0",
        "evidence_mode": arm["evidence_mode"],
        "budget_policy": dict(sc["budget_policy"]),
        "randomness_protocol": arm["randomness_protocol"],
        "seed_requested": cell["seed_requested"],
        "observation_mode": observation_mode,
        "progress_state": "terminal",
        "run_status": status,
        "output_ref": None if failed else f"out-{run_id}",
        "output_revision": None if failed else 1,
        "output_digest": out_dig,
        "usage": dict(usage),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": in_dig,
    }
    children = (stage_rec, unit_rec, attempt_rec, event_rec)
    run_rec["effective_config_digest"] = c5_digests.effective_config_digest(
        run_rec, children
    )
    run_rec["run_receipt_digest"] = c5_digests.run_receipt_digest(
        run_rec, children
    )
    turn_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "turn_id": turn_id,
        "turn_seq": 1,
        "prior_turn_id": None,
        "goal_id": sc["initial_goal_id"],
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": history_dig,
        "input_digest": in_dig,
        "supplement_count": 0,
        "latest_input_digest": in_dig,
        "entry_mode": arm["entry_mode"],
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": sc["budget_policy"]["turn_tool_cap"],
        "turn_usage": dict(usage),
        "delivered_run_id": None if failed else run_id,
        "delivered_output_revision": None if failed else 1,
        "delivered_output_digest": out_dig,
    }
    scenario_rec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cid,
        "scenario_id": sc["scenario_id"],
        "question_id": sc["question_id"],
        "replicate_id": cell["replicate_id"],
        "arm_id": arm["arm_id"],
        "input_source_stratum": sc["input_source_stratum"],
        "execution_mode": arm["execution_mode"],
        "entry_mode": arm["entry_mode"],
        "initial_goal_id": sc["initial_goal_id"],
        "initial_goal_digest": sc["initial_goal_digest"],
        "script_digest": sc["script_digest"],
        "budget_policy": dict(sc["budget_policy"]),
        "progress_state": "terminal",
        "terminal_status": status,
        "stop_or_unrun_reason": err_code,
        "usage": dict(usage),
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    watermark = {
        "cell_id": cid,
        "producer_id": producer_id,
        "stream_id": stream_id,
        "last_seq": 1,
    }
    send_row = {
        "experiment_id": exp_id,
        "cell_id": cid,
        "attempt_no": 1,
        "ts": started_ts,
        "producer_id": producer_id,
        "stream_id": stream_id,
        "run_id": run_id,
        "dispatch_id": disp_id,
        "call_id": call_id,
        "call_category": "model",
        "dispatch_confirmation": "confirmed_sent",
        "outcome": status,
    }
    records = {
        "scenarios": scenario_rec,
        "turns": turn_rec,
        "runs": run_rec,
        "stages": stage_rec,
        "work_units": unit_rec,
        "attempts": attempt_rec,
        "events": event_rec,
    }
    return records, watermark, send_row


def _seal_synthetic_pilot_delivery(
    run_dir: Path,
    witness_dir: Path,
    *,
    producer_commit: str = SYNTH_PRODUCER_SHA,
    arm_a_obs_mode: str = "synthetic",
    arm_b_obs_mode: str = "synthetic",
    arm_a_failed: bool = False,
    arm_b_failed: bool = True,
) -> dict[str, str]:
    """Simulate Bot producing batch/, registration.json, and witness files."""
    projection = audit_common.load_strict_json_bytes(
        (run_dir / "projection.json").read_bytes()
    )
    binding = audit_common.load_strict_json_bytes(
        (run_dir / "binding.json").read_bytes()
    )
    assert isinstance(projection, dict) and isinstance(binding, dict)
    src = _source_meta()

    tables: dict[str, list[dict[str, Any]]] = {
        "scenarios": [],
        "turns": [],
        "runs": [],
        "stages": [],
        "work_units": [],
        "attempts": [],
        "events": [],
    }
    watermarks: list[dict[str, Any]] = []
    send_rows: list[dict[str, Any]] = []

    cell_specs = [
        (
            projection["assigned_cells"][0],
            arm_a_failed,
            "model-alpha",
            "dep-alpha-v1",
            "2026-12-19T10:00:00.000Z",
            "2026-12-19T10:00:01.000Z",
            arm_a_obs_mode,
        ),
        (
            projection["assigned_cells"][1],
            arm_b_failed,
            "model-beta",
            "dep-beta-v1",
            "2026-12-19T10:00:02.000Z",
            "2026-12-19T10:00:03.000Z",
            arm_b_obs_mode,
        ),
    ]
    for cell, failed, bmod, dver, ts0, ts1, obs_mode in cell_specs:
        recs, wm, srow = _make_cell_records(
            projection,
            cell,
            failed=failed,
            bound_model=bmod,
            dep_version=dver,
            started_ts=ts0,
            finished_ts=ts1,
            observation_mode=obs_mode,
        )
        for tname, row in recs.items():
            tables[tname].append(row)
        watermarks.append(wm)
        send_rows.append(srow)

    sort_fns = {
        "scenarios": c5_digests.scenario_sort_key,
        "turns": c5_digests.turn_sort_key,
        "runs": c5_digests.run_sort_key,
        "stages": c5_digests.stage_sort_key,
        "work_units": c5_digests.work_unit_sort_key,
        "attempts": c5_digests.attempt_sort_key,
        "events": c5_digests.event_sort_key,
    }
    for tname, key_fn in sort_fns.items():
        tables[tname].sort(key=key_fn)
    watermarks.sort(
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"])
    )

    witness_dir.mkdir(parents=True, exist_ok=True)
    witness_ref = "wit-pilot-batch-1"
    (witness_dir / "streams.json").write_bytes(
        audit_common.canonical_json_bytes(watermarks) + b"\n"
    )
    (witness_dir / "sends.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(send_rows)
    )
    witness_doc = {
        "schema_version": 1,
        "experiment_id": projection["experiment_id"],
        "batch_id": projection["batch_id"],
        "witness_ref": witness_ref,
        "observed_dispatches": sorted(
            str(row["dispatch_id"]) for row in send_rows
        ),
        "stream_directory": watermarks,
    }
    witness_bytes = audit_common.canonical_json_bytes(witness_doc) + b"\n"
    (witness_dir / "witness.json").write_bytes(witness_bytes)
    witness_sha = audit_common.sha256_bytes(witness_bytes)

    batch_dir = run_dir / "batch"
    batch_dir.mkdir(parents=True, exist_ok=False)
    sent_digests: dict[str, str] = {}
    file_entries: list[dict[str, Any]] = []
    file_table_pairs = [
        ("scenarios.jsonl", "scenarios"),
        ("turns.jsonl", "turns"),
        ("runs.jsonl", "runs"),
        ("stages.jsonl", "stages"),
        ("work_units.jsonl", "work_units"),
        ("attempts.jsonl", "attempts"),
        ("events.jsonl", "events"),
    ]
    for fname, tname in file_table_pairs:
        raw = c5_digests.canonical_jsonl_bytes(tables[tname])
        (batch_dir / fname).write_bytes(raw)
        sha = audit_common.sha256_bytes(raw)
        sent_digests[fname] = sha
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[tname]),
                "byte_length": len(raw),
                "sha256": sha,
            }
        )

    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": src["manifest_sha256"],
        "producer_commit": producer_commit,
        "experiment_id": projection["experiment_id"],
        "executor_repo": "bot",
        "plan_digest": projection["plan_digest"],
        "projection_digest": projection["projection_digest"],
        "observation_id": binding["observation_id"],
        "batch_id": projection["batch_id"],
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": "2026-12-19T10:00:05.000Z",
        "exported_ts": "2026-12-19T10:00:06.000Z",
        "witness_ref": witness_ref,
        "witness_manifest_sha256": witness_sha,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": projection["assigned_cell_set_digest"],
        "assigned_cell_count": len(projection["assigned_cells"]),
        "files": file_entries,
    }
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (batch_dir / "manifest.json").write_bytes(manifest_bytes)
    manifest_sha = audit_common.sha256_bytes(manifest_bytes)
    sent_digests["manifest.json"] = manifest_sha

    registration = {
        "schema_version": 1,
        "experiment_id": projection["experiment_id"],
        "batch_id": projection["batch_id"],
        "observation_id": binding["observation_id"],
        "batch_revision": 1,
        "manifest_sha256": manifest_sha,
    }
    (run_dir / "registration.json").write_bytes(
        audit_common.canonical_json_bytes(registration) + b"\n"
    )
    return sent_digests


def _reseal_outer_manifest_and_registration(run_dir: Path) -> None:
    """Recompute outer manifest.json file hashes and registration.json."""
    batch_dir = run_dir / "batch"
    manifest = audit_common.load_strict_json_bytes(
        (batch_dir / "manifest.json").read_bytes()
    )
    assert isinstance(manifest, dict)
    new_files: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw = (batch_dir / fname).read_bytes()
        rows = [ln for ln in raw.splitlines() if ln]
        new_files.append(
            {
                "path": fname,
                "row_count": len(rows),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    manifest["files"] = new_files
    manifest["assigned_cell_count"] = new_files[0]["row_count"]
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (batch_dir / "manifest.json").write_bytes(manifest_bytes)

    reg = audit_common.load_strict_json_bytes(
        (run_dir / "registration.json").read_bytes()
    )
    assert isinstance(reg, dict)
    reg["manifest_sha256"] = audit_common.sha256_bytes(manifest_bytes)
    (run_dir / "registration.json").write_bytes(
        audit_common.canonical_json_bytes(reg) + b"\n"
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if not raw:
        return []
    return [
        audit_common.load_strict_json_bytes(line)
        for line in raw.splitlines()
    ]


def _setup_prepared_and_delivered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    trust_overrides: dict[str, Any] | None = None,
    producer_commit: str = SYNTH_PRODUCER_SHA,
    arm_a_obs_mode: str = "synthetic",
    arm_b_obs_mode: str = "synthetic",
    arm_a_failed: bool = False,
    arm_b_failed: bool = True,
) -> tuple[Path, Path, Path, dict[str, str]]:
    run_dir = tmp_path / "run_exchange"
    trust_path = tmp_path / "external_trust" / "trust.json"
    witness_dir = tmp_path / "external_witness"
    _write_trust_lock(trust_path, overrides=trust_overrides)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(witness_dir))
    monkeypatch.delenv("C5_MAN_PRIVATE_DIR", raising=False)

    assert c5_bridge.main(["prepare", str(run_dir)]) == 0
    sent_digests = _seal_synthetic_pilot_delivery(
        run_dir,
        witness_dir,
        producer_commit=producer_commit,
        arm_a_obs_mode=arm_a_obs_mode,
        arm_b_obs_mode=arm_b_obs_mode,
        arm_a_failed=arm_a_failed,
        arm_b_failed=arm_b_failed,
    )
    return run_dir, trust_path, witness_dir, sent_digests


# ---------------------------------------------------------------------------
# 1. Task 07 Projection Round-Trip & Blinding Isolation
# ---------------------------------------------------------------------------


def test_projection_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Assert exact independent projection match and blind prepare output."""
    (
        expected_projection,
        expected_plan_digest,
        expected_proj_digest,
        expected_cell_set_digest,
    ) = _independently_reviewed_expected_projection()

    plan = c5_bridge.build_pilot_plan()
    projection = c5_plan.project(plan, "bot", "batch-pilot-1")

    assert c5_plan.thaw_row(projection) == expected_projection
    assert plan["plan_digest"] == expected_plan_digest
    assert projection["projection_digest"] == expected_proj_digest
    assert projection["assigned_cell_set_digest"] == expected_cell_set_digest
    assert c5_bridge.pilot_projection_digests() == {
        "plan_digest": expected_plan_digest,
        "projection_digest": expected_proj_digest,
        "assigned_cell_set_digest": expected_cell_set_digest,
    }

    run_dir = tmp_path / "run_dir"
    trust_path = tmp_path / "trust" / "trust.json"
    private_dir = tmp_path / "man_private"
    _write_trust_lock(trust_path)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_MAN_PRIVATE_DIR", str(private_dir))

    rc = c5_bridge.main(["prepare", str(run_dir)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""

    assert sorted(p.name for p in run_dir.iterdir()) == [
        "binding.json",
        "projection.json",
    ]
    assert not (run_dir / "plan.json").exists()

    proj_bytes = (run_dir / "projection.json").read_bytes()
    bind_bytes = (run_dir / "binding.json").read_bytes()
    proj_doc = audit_common.load_strict_json_bytes(proj_bytes)
    bind_doc = audit_common.load_strict_json_bytes(bind_bytes)
    assert proj_doc == expected_projection
    assert bind_doc == {
        "schema_version": 1,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-pilot-01",
        "executor_repo": "bot",
        "batch_id": "batch-pilot-1",
        "observation_id": "obs-pilot-1",
        "plan_digest": expected_plan_digest,
        "projection_digest": expected_proj_digest,
    }

    all_keys_lower = {k.lower() for k in _collect_all_keys(proj_doc)} | {
        k.lower() for k in _collect_all_keys(bind_doc)
    }
    assert not (c5_plan.FORBIDDEN_PROJECTION_KEYS & all_keys_lower)

    combined_exchange = proj_bytes + bind_bytes
    for secret_token in (
        b"SYNTHETIC_GOLD_PRIVATE_991",
        b"REV-PRIVATE-01",
        b"private-baseline-arm",
        b"private-candidate-arm",
        b"cmp-pilot-model",
        b"eval-pilot-v1",
        b"scorer-pilot-v1",
        b"blind-pilot-v1",
    ):
        assert secret_token not in combined_exchange

    # Private plan saved strictly outside run_dir when requested
    assert (private_dir / "plan.json").is_file()
    saved_plan = audit_common.load_strict_json_bytes(
        (private_dir / "plan.json").read_bytes()
    )
    assert saved_plan["plan_digest"] == expected_plan_digest

    # Refuses non-empty run_dir on repeated prepare
    rc_nonempty = c5_bridge.main(["prepare", str(run_dir)])
    err_nonempty = capsys.readouterr().err
    assert rc_nonempty != 0
    assert "non_empty_run_dir" in err_nonempty


# ---------------------------------------------------------------------------
# 2. Full Offline Prepare -> Synthetic 8-File Batch + Witness -> Verify
# ---------------------------------------------------------------------------


def test_full_offline_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full prepare -> synthetic 8-file delivery + witness -> verify passes."""
    run_dir, _, _, sent_digests = _setup_prepared_and_delivered(
        tmp_path, monkeypatch
    )
    capsys.readouterr()

    rc = c5_bridge.main(["verify", str(run_dir)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""

    report = json.loads(captured.out)
    assert report["scenario_count"] == 2
    assert report["succeeded_count"] == 1
    assert report["failed_count"] == 1
    assert report["real_eligible"] == 0
    assert report["receipts_verified"] is True
    assert report["witness_verified"] is True
    assert report["received_digests"] == sent_digests
    assert report["transmitted_digests"] == sent_digests
    assert report["producer_commit"] == SYNTH_PRODUCER_SHA
    assert report["def_sha"] == _source_meta()["commit"]
    assert report["reader_sha"] == _git_head()
    assert report["observation_modes"] == ["synthetic"]


def test_cli_subprocess_round_trip_isolated_env(tmp_path: Path) -> None:
    """Run tests/c5_bridge.py prepare & verify as real env -i subprocesses."""
    run_dir = tmp_path / "cli_run"
    trust_path = tmp_path / "cli_trust" / "trust.json"
    witness_dir = tmp_path / "cli_witness"
    _write_trust_lock(trust_path)

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "TMPDIR": str(tmp_path / "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ".",
        "C5_TEST_TRUST": str(trust_path),
        "C5_TEST_WITNESS_DIR": str(witness_dir),
    }
    (tmp_path / "home").mkdir()
    (tmp_path / "tmp").mkdir()

    prep = subprocess.run(
        [sys.executable, "tests/c5_bridge.py", "prepare", str(run_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prep.returncode == 0, prep.stderr
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "binding.json",
        "projection.json",
    ]

    sent_digests = _seal_synthetic_pilot_delivery(run_dir, witness_dir)

    ver = subprocess.run(
        [sys.executable, "tests/c5_bridge.py", "verify", str(run_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0, ver.stderr
    report = json.loads(ver.stdout)
    assert report["scenario_count"] == 2
    assert report["failed_count"] == 1
    assert report["real_eligible"] == 0
    assert report["witness_verified"] is True
    assert report["received_digests"] == sent_digests


# ---------------------------------------------------------------------------
# 3. Adversarial Negative Bridge Tests
# ---------------------------------------------------------------------------


def test_swap_arm_parent_keys_rejected_even_after_outer_reseal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Swapping cell_id/turn_id between arm-a and arm-b fails even resealed."""
    # Subcase 1: Swap turn_id between arm-a and arm-b in runs.jsonl + reseal
    run_dir, _, _, _ = _setup_prepared_and_delivered(tmp_path, monkeypatch)
    batch_dir = run_dir / "batch"
    runs = _read_jsonl(batch_dir / "runs.jsonl")
    runs[0]["turn_id"], runs[1]["turn_id"] = (
        runs[1]["turn_id"],
        runs[0]["turn_id"],
    )
    runs.sort(key=c5_digests.run_sort_key)
    (batch_dir / "runs.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(runs)
    )
    _reseal_outer_manifest_and_registration(run_dir)

    capsys.readouterr()
    rc = c5_bridge.main(["verify", str(run_dir)])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.strip() == "orphan_record at runs[0].turn_id"

    # Subcase 2: Swap cell_id on runs + descendants, old watermarks, reseal
    run_dir2, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "case2", monkeypatch
    )
    batch2 = run_dir2 / "batch"
    swap = {
        "cell-pilot-a-r1": "cell-pilot-b-r1",
        "cell-pilot-b-r1": "cell-pilot-a-r1",
    }
    sort_map = {
        "turns.jsonl": c5_digests.turn_sort_key,
        "runs.jsonl": c5_digests.run_sort_key,
        "stages.jsonl": c5_digests.stage_sort_key,
        "work_units.jsonl": c5_digests.work_unit_sort_key,
        "attempts.jsonl": c5_digests.attempt_sort_key,
        "events.jsonl": c5_digests.event_sort_key,
    }
    for fname, sort_fn in sort_map.items():
        rows = _read_jsonl(batch2 / fname)
        for row in rows:
            row["cell_id"] = swap[row["cell_id"]]
        rows.sort(key=sort_fn)
        (batch2 / fname).write_bytes(c5_digests.canonical_jsonl_bytes(rows))
    _reseal_outer_manifest_and_registration(run_dir2)

    capsys.readouterr()
    rc2 = c5_bridge.main(["verify", str(run_dir2)])
    err2 = capsys.readouterr().err
    assert rc2 == 2
    assert err2.strip() == "cross_cell_stream at events[0].stream_id"

    # Subcase 2b: Swap cell_id AND update stream_watermarks, stale receipt
    man2 = audit_common.load_strict_json_bytes(
        (batch2 / "manifest.json").read_bytes()
    )
    assert isinstance(man2, dict)
    for wm in man2["stream_watermarks"]:
        wm["cell_id"] = swap[wm["cell_id"]]
    man2["stream_watermarks"].sort(
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"])
    )
    (batch2 / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(man2) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_dir2)

    capsys.readouterr()
    rc2b = c5_bridge.main(["verify", str(run_dir2)])
    err2b = capsys.readouterr().err
    assert rc2b == 2
    assert err2b.strip() == "digest_mismatch at runs[0].run_receipt_digest"

    # Subcase 3: Even swapping arm_id on scenarios + resealing fails
    run_dir3, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "case3", monkeypatch
    )
    batch3 = run_dir3 / "batch"
    scenarios = _read_jsonl(batch3 / "scenarios.jsonl")
    scenarios[0]["arm_id"], scenarios[1]["arm_id"] = (
        scenarios[1]["arm_id"],
        scenarios[0]["arm_id"],
    )
    (batch3 / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(scenarios)
    )
    _reseal_outer_manifest_and_registration(run_dir3)

    capsys.readouterr()
    rc3 = c5_bridge.main(["verify", str(run_dir3)])
    err3 = capsys.readouterr().err
    assert rc3 == 2
    assert err3.strip() == "projection_batch_mismatch at scenarios[0].arm_id"


def test_delete_or_rename_batch_file_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Deleting or renaming any file in run_dir/batch fails verification."""
    # Delete a file
    run_del, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "del_case", monkeypatch
    )
    (run_del / "batch" / "events.jsonl").unlink()
    capsys.readouterr()
    rc_del = c5_bridge.main(["verify", str(run_del)])
    err_del = capsys.readouterr().err
    assert rc_del != 0
    assert "file_integrity_mismatch" in err_del

    # Rename a file
    run_ren, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "ren_case", monkeypatch
    )
    (run_ren / "batch" / "events.jsonl").rename(
        run_ren / "batch" / "events_renamed.jsonl"
    )
    capsys.readouterr()
    rc_ren = c5_bridge.main(["verify", str(run_ren)])
    err_ren = capsys.readouterr().err
    assert rc_ren != 0
    assert "unexpected_file" in err_ren


def test_observed_run_rejected_and_never_admitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Forcing observation_mode='observed' is cleanly rejected."""
    run_dir, _, _, _ = _setup_prepared_and_delivered(
        tmp_path, monkeypatch, arm_a_obs_mode="observed"
    )
    capsys.readouterr()
    rc = c5_bridge.main(["verify", str(run_dir)])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.out == ""
    assert "observed_run_forbidden" in captured.err


def test_tampered_producer_commit_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mismatching manifest.producer_commit vs trust.producer_sha fails."""
    run_dir, _, _, _ = _setup_prepared_and_delivered(
        tmp_path, monkeypatch, producer_commit="f" * 40
    )
    capsys.readouterr()
    rc = c5_bridge.main(["verify", str(run_dir)])
    err = capsys.readouterr().err
    assert rc != 0
    assert "producer_commit_mismatch" in err


def test_witness_omissions_and_tampering_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Omitting a dispatch or stream from external witness fails verify."""
    # Subcase 1: Omit a dispatch from witness.json & sends.jsonl + reseal
    run_d, _, wit_d, _ = _setup_prepared_and_delivered(
        tmp_path / "omit_disp", monkeypatch
    )
    wdoc = audit_common.load_strict_json_bytes(
        (wit_d / "witness.json").read_bytes()
    )
    assert isinstance(wdoc, dict)
    wdoc["observed_dispatches"] = wdoc["observed_dispatches"][:1]
    wbytes = audit_common.canonical_json_bytes(wdoc) + b"\n"
    (wit_d / "witness.json").write_bytes(wbytes)
    sends = _read_jsonl(wit_d / "sends.jsonl")[:1]
    (wit_d / "sends.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(sends)
    )
    manifest = audit_common.load_strict_json_bytes(
        (run_d / "batch" / "manifest.json").read_bytes()
    )
    assert isinstance(manifest, dict)
    manifest["witness_manifest_sha256"] = audit_common.sha256_bytes(wbytes)
    (run_d / "batch" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_d)

    capsys.readouterr()
    rc_d = c5_bridge.main(["verify", str(run_d)])
    err_d = capsys.readouterr().err
    assert rc_d != 0
    assert "witness_dispatch_mismatch" in err_d

    # Subcase 2: Omit a stream from witness.json & streams.json + reseal
    run_s, _, wit_s, _ = _setup_prepared_and_delivered(
        tmp_path / "omit_stream", monkeypatch
    )
    wdoc_s = audit_common.load_strict_json_bytes(
        (wit_s / "witness.json").read_bytes()
    )
    assert isinstance(wdoc_s, dict)
    wdoc_s["stream_directory"] = wdoc_s["stream_directory"][:1]
    wbytes_s = audit_common.canonical_json_bytes(wdoc_s) + b"\n"
    (wit_s / "witness.json").write_bytes(wbytes_s)
    (wit_s / "streams.json").write_bytes(
        audit_common.canonical_json_bytes(wdoc_s["stream_directory"]) + b"\n"
    )
    manifest_s = audit_common.load_strict_json_bytes(
        (run_s / "batch" / "manifest.json").read_bytes()
    )
    assert isinstance(manifest_s, dict)
    manifest_s["witness_manifest_sha256"] = audit_common.sha256_bytes(wbytes_s)
    (run_s / "batch" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(manifest_s) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_s)

    capsys.readouterr()
    rc_s = c5_bridge.main(["verify", str(run_s)])
    err_s = capsys.readouterr().err
    assert rc_s != 0
    assert "witness_stream_mismatch" in err_s

    # Subcase 3: Delete sends.jsonl in witness dir
    run_m, _, wit_m, _ = _setup_prepared_and_delivered(
        tmp_path / "missing_sends", monkeypatch
    )
    (wit_m / "sends.jsonl").unlink()
    capsys.readouterr()
    rc_m = c5_bridge.main(["verify", str(run_m)])
    err_m = capsys.readouterr().err
    assert rc_m == 2
    assert err_m.strip() == "missing_file at witness.sends.jsonl"

    # Subcase 4: Tamper witness.json without updating manifest sha256
    run_t, _, wit_t, _ = _setup_prepared_and_delivered(
        tmp_path / "tamper_wit", monkeypatch
    )
    wdoc_t = audit_common.load_strict_json_bytes(
        (wit_t / "witness.json").read_bytes()
    )
    assert isinstance(wdoc_t, dict)
    wdoc_t["witness_ref"] = "wit-tampered-999"
    (wit_t / "witness.json").write_bytes(
        audit_common.canonical_json_bytes(wdoc_t) + b"\n"
    )
    capsys.readouterr()
    rc_t = c5_bridge.main(["verify", str(run_t)])
    err_t = capsys.readouterr().err
    assert rc_t != 0
    assert "witness_digest_mismatch" in err_t

    # Subcase 5: streams.json disagrees with witness.json stream_directory
    run_sm, _, wit_sm, _ = _setup_prepared_and_delivered(
        tmp_path / "streams_mismatch", monkeypatch
    )
    (wit_sm / "streams.json").write_bytes(b"[]\n")
    capsys.readouterr()
    rc_sm = c5_bridge.main(["verify", str(run_sm)])
    err_sm = capsys.readouterr().err
    assert rc_sm != 0
    assert "witness_streams_file_mismatch" in err_sm

    # Subcase 6: last_seq mismatch between witness and manifest watermarks
    run_ls, _, wit_ls, _ = _setup_prepared_and_delivered(
        tmp_path / "last_seq_mismatch", monkeypatch
    )
    wdoc_ls = audit_common.load_strict_json_bytes(
        (wit_ls / "witness.json").read_bytes()
    )
    assert isinstance(wdoc_ls, dict)
    wdoc_ls["stream_directory"][0]["last_seq"] = 2
    wbytes_ls = audit_common.canonical_json_bytes(wdoc_ls) + b"\n"
    (wit_ls / "witness.json").write_bytes(wbytes_ls)
    (wit_ls / "streams.json").write_bytes(
        audit_common.canonical_json_bytes(wdoc_ls["stream_directory"]) + b"\n"
    )
    man_ls = audit_common.load_strict_json_bytes(
        (run_ls / "batch" / "manifest.json").read_bytes()
    )
    assert isinstance(man_ls, dict)
    man_ls["witness_manifest_sha256"] = audit_common.sha256_bytes(wbytes_ls)
    (run_ls / "batch" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(man_ls) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_ls)
    capsys.readouterr()
    rc_ls = c5_bridge.main(["verify", str(run_ls)])
    err_ls = capsys.readouterr().err
    assert rc_ls != 0
    assert "witness_stream_mismatch" in err_ls


def test_trust_or_witness_inside_run_dir_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trust lock or witness directory inside run_dir is always rejected."""
    # Trust inside run_dir on prepare
    run_p = tmp_path / "prep_inside"
    trust_inside = run_p / "trust.json"
    _write_trust_lock(trust_inside)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_inside))
    monkeypatch.delenv("C5_MAN_PRIVATE_DIR", raising=False)
    capsys.readouterr()
    rc_p = c5_bridge.main(["prepare", str(run_p)])
    err_p = capsys.readouterr().err
    assert rc_p != 0
    assert "path_overlap" in err_p

    # Trust inside run_dir on verify
    run_v, _, wit_v, _ = _setup_prepared_and_delivered(
        tmp_path / "ver_trust_inside", monkeypatch
    )
    trust_in_v = run_v / "trust.json"
    _write_trust_lock(trust_in_v)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_in_v))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_v))
    capsys.readouterr()
    rc_vt = c5_bridge.main(["verify", str(run_v)])
    err_vt = capsys.readouterr().err
    assert rc_vt != 0
    assert "path_overlap" in err_vt

    # Witness dir inside run_dir on verify
    run_w, trust_w, wit_w, _ = _setup_prepared_and_delivered(
        tmp_path / "ver_wit_inside", monkeypatch
    )
    wit_in_run = run_w / "witness_copy"
    wit_in_run.mkdir()
    for fname in ("witness.json", "streams.json", "sends.jsonl"):
        (wit_in_run / fname).write_bytes((wit_w / fname).read_bytes())
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_in_run))
    capsys.readouterr()
    rc_vw = c5_bridge.main(["verify", str(run_w)])
    err_vw = capsys.readouterr().err
    assert rc_vw != 0
    assert "path_overlap" in err_vw

    # C5_MAN_PRIVATE_DIR inside run_dir rejected on prepare
    run_pr = tmp_path / "priv_inside_run"
    trust_pr = tmp_path / "trust_pr.json"
    _write_trust_lock(trust_pr)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_pr))
    monkeypatch.setenv("C5_MAN_PRIVATE_DIR", str(run_pr / "private"))
    capsys.readouterr()
    rc_pr = c5_bridge.main(["prepare", str(run_pr)])
    err_pr = capsys.readouterr().err
    assert rc_pr != 0
    assert "path_overlap" in err_pr
    assert not run_pr.exists()

    # Missing required env vars cleanly rejected
    monkeypatch.delenv("C5_TEST_TRUST", raising=False)
    monkeypatch.delenv("C5_MAN_PRIVATE_DIR", raising=False)
    capsys.readouterr()
    rc_nt = c5_bridge.main(["prepare", str(tmp_path / "no_trust_run")])
    err_nt = capsys.readouterr().err
    assert rc_nt != 0
    assert "missing_env" in err_nt

    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w))
    monkeypatch.delenv("C5_TEST_WITNESS_DIR", raising=False)
    capsys.readouterr()
    rc_nw = c5_bridge.main(["verify", str(run_w)])
    err_nw = capsys.readouterr().err
    assert rc_nw != 0
    assert "missing_env" in err_nw


def test_symlinks_and_private_leaks_and_outcome_guards_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject symlinks, private/canary leaks, wrong outcomes, wrong scope."""
    # Symlinked trust file
    run_sl, trust_sl, wit_sl, _ = _setup_prepared_and_delivered(
        tmp_path / "sym_case", monkeypatch
    )
    trust_link = tmp_path / "trust_symlink.json"
    trust_link.symlink_to(trust_sl)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_link))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_sl))
    capsys.readouterr()
    rc_sl = c5_bridge.main(["verify", str(run_sl)])
    err_sl = capsys.readouterr().err
    assert rc_sl != 0
    assert "symlink_rejected" in err_sl

    # Private canary leaked in batch (reason_code), must not echo token
    run_lk, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "leak_case", monkeypatch
    )
    batch_lk = run_lk / "batch"
    scenarios_lk = _read_jsonl(batch_lk / "scenarios.jsonl")
    scenarios_lk[1]["stop_or_unrun_reason"] = "SYNTHETIC_GOLD_PRIVATE_991"
    (batch_lk / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(scenarios_lk)
    )
    _reseal_outer_manifest_and_registration(run_lk)
    capsys.readouterr()
    rc_lk = c5_bridge.main(["verify", str(run_lk)])
    err_lk = capsys.readouterr().err
    assert rc_lk != 0
    assert "private_leak_detected" in err_lk
    assert "SYNTHETIC_GOLD_PRIVATE_991" not in err_lk

    # Both arms succeeded -> violates pilot 1-failed acceptance invariant
    run_nf, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "no_fail_case", monkeypatch, arm_b_failed=False
    )
    capsys.readouterr()
    rc_nf = c5_bridge.main(["verify", str(run_nf)])
    err_nf = capsys.readouterr().err
    assert rc_nf != 0
    assert "pilot_outcome_mismatch" in err_nf

    # Trust lock with controlled_real scope rejected on prepare
    bad_run = tmp_path / "bad_scope_run"
    bad_trust = tmp_path / "bad_scope_trust.json"
    _write_trust_lock(
        bad_trust, overrides={"allowed_scope": "controlled_real"}
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(bad_trust))
    capsys.readouterr()
    rc_sc = c5_bridge.main(["prepare", str(bad_run)])
    err_sc = capsys.readouterr().err
    assert rc_sc != 0
    assert "invalid_allowed_scope" in err_sc
    assert not bad_run.exists()

    # Private plan.json placed inside run_dir rejected on verify
    run_pl, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "plan_in_run", monkeypatch
    )
    (run_pl / "plan.json").write_bytes(b"{}\n")
    capsys.readouterr()
    rc_pl = c5_bridge.main(["verify", str(run_pl)])
    err_pl = capsys.readouterr().err
    assert rc_pl != 0
    assert "private_plan_in_exchange" in err_pl

    # Wrong reader_sha in trust lock rejected on verify
    run_rs, trust_rs, wit_rs, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_reader_sha", monkeypatch
    )
    _write_trust_lock(trust_rs, overrides={"reader_sha": "9" * 40})
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_rs))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_rs))
    capsys.readouterr()
    rc_rs = c5_bridge.main(["verify", str(run_rs)])
    err_rs = capsys.readouterr().err
    assert rc_rs != 0
    assert "commit_sha_mismatch" in err_rs

    # Wrong def_sha in trust lock vs vendored SOURCE.json rejected on verify
    run_ds, trust_ds, wit_ds, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_def_sha", monkeypatch
    )
    _write_trust_lock(trust_ds, overrides={"def_sha": "7" * 40})
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_ds))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_ds))
    capsys.readouterr()
    rc_ds = c5_bridge.main(["verify", str(run_ds)])
    err_ds = capsys.readouterr().err
    assert rc_ds != 0
    assert "commit_sha_mismatch" in err_ds

    # Simultaneous (projection.json, binding.json) swap rejected by trust lock
    run_sw, trust_sw, wit_sw, _ = _setup_prepared_and_delivered(
        tmp_path / "swap_proj_bind", monkeypatch
    )
    alt_plan = c5_plan.thaw_row(c5_bridge.build_pilot_plan())
    alt_plan.pop("plan_digest", None)
    alt_plan["plan_version"] = "plan-pilot-v2"
    alt_frozen = c5_plan.freeze_plan(alt_plan)
    alt_proj = c5_plan.project(alt_frozen, "bot", "batch-pilot-1")
    alt_bind = c5_plan.build_binding(
        alt_frozen, alt_proj, observation_id="obs-pilot-1"
    )
    (run_sw / "projection.json").write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(alt_proj)) + b"\n"
    )
    (run_sw / "binding.json").write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(alt_bind)) + b"\n"
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_sw))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_sw))
    capsys.readouterr()
    rc_sw = c5_bridge.main(["verify", str(run_sw)])
    err_sw = capsys.readouterr().err
    assert rc_sw != 0
    assert "trust_binding_mismatch" in err_sw

    # Trust lock copy of contract_manifest_sha256 mismatch in manifest
    run_cm, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_contract_sha", monkeypatch
    )
    m_doc = audit_common.load_strict_json_bytes(
        (run_cm / "batch" / "manifest.json").read_bytes()
    )
    assert isinstance(m_doc, dict)
    m_doc["contract_manifest_sha256"] = "0" * 64
    (run_cm / "batch" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(m_doc) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_cm)
    capsys.readouterr()
    rc_cm = c5_bridge.main(["verify", str(run_cm)])
    err_cm = capsys.readouterr().err
    assert rc_cm != 0
    assert "contract_manifest_mismatch" in err_cm

    # Symlinked registration.json inside run_dir rejected
    run_reg_sl, trust_reg_sl, wit_reg_sl, _ = _setup_prepared_and_delivered(
        tmp_path / "sym_reg", monkeypatch
    )
    real_reg = tmp_path / "external_reg.json"
    real_reg.write_bytes((run_reg_sl / "registration.json").read_bytes())
    (run_reg_sl / "registration.json").unlink()
    (run_reg_sl / "registration.json").symlink_to(real_reg)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_reg_sl))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_reg_sl))
    capsys.readouterr()
    rc_rsl = c5_bridge.main(["verify", str(run_reg_sl)])
    err_rsl = capsys.readouterr().err
    assert rc_rsl != 0
    assert "symlink_rejected" in err_rsl

    # Expired trust lock rejected on prepare and verify
    exp_trust = tmp_path / "expired_trust.json"
    _write_trust_lock(
        exp_trust,
        overrides={
            "valid_from_ts": "2020-01-01T00:00:00.000Z",
            "valid_until_ts": "2020-01-02T00:00:00.000Z",
        },
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(exp_trust))
    capsys.readouterr()
    rc_exp = c5_bridge.main(["prepare", str(tmp_path / "exp_run")])
    err_exp = capsys.readouterr().err
    assert rc_exp != 0
    assert "trust_lock_expired" in err_exp

    # prepare_run supports explicit check_reader_sha=False for synthetic tests
    synth_trust = tmp_path / "synth_reader_trust.json"
    _write_trust_lock(synth_trust, overrides={"reader_sha": "8" * 40})
    synth_run = tmp_path / "synth_skip_reader"
    summary = c5_bridge.prepare_run(
        synth_run, trust_path=synth_trust, check_reader_sha=False
    )
    assert summary["action"] == "prepare"
    assert sorted(p.name for p in synth_run.iterdir()) == [
        "binding.json",
        "projection.json",
    ]


def test_closed_file_sets_in_run_and_witness_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject unexpected extra entries in run_dir and witness_dir."""
    run_ex, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "extra_in_run", monkeypatch
    )
    (run_ex / "stray.txt").write_bytes(b"extra\n")
    capsys.readouterr()
    rc_ex = c5_bridge.main(["verify", str(run_ex)])
    err_ex = capsys.readouterr().err
    assert rc_ex == 2
    assert err_ex.strip() == "unexpected_file at run_dir"

    run_wx, _, wit_wx, _ = _setup_prepared_and_delivered(
        tmp_path / "extra_in_wit", monkeypatch
    )
    (wit_wx / "stray_witness.json").write_bytes(b"{}\n")
    capsys.readouterr()
    rc_wx = c5_bridge.main(["verify", str(run_wx)])
    err_wx = capsys.readouterr().err
    assert rc_wx == 2
    assert err_wx.strip() == "unexpected_file at witness_dir"


def test_witness_sends_field_reconciliation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """sends.jsonl must match attempt fields and registered witness streams."""
    cases: list[tuple[str, dict[str, Any], str | None, str]] = [
        (
            "bad_outcome",
            {"outcome": "failed"},
            None,
            "witness_sends_file_mismatch at witness.sends[0].outcome",
        ),
        (
            "bad_category",
            {"call_category": "tool"},
            None,
            "witness_sends_file_mismatch at witness.sends[0].call_category",
        ),
        (
            "bool_attempt_no",
            {"attempt_no": True},
            None,
            "invalid_format at witness.sends[0].attempt_no",
        ),
        (
            "missing_cell_id",
            {},
            "cell_id",
            "invalid_format at witness.sends[0].cell_id",
        ),
        (
            "unknown_stream",
            {"stream_id": "stream-unregistered-999"},
            None,
            "witness_sends_file_mismatch at witness.sends[0].stream_id",
        ),
    ]
    for label, updates, drop_key, expected_err in cases:
        run_c, _, wit_c, _ = _setup_prepared_and_delivered(
            tmp_path / label, monkeypatch
        )
        sends = _read_jsonl(wit_c / "sends.jsonl")
        sends[0].update(updates)
        if drop_key is not None:
            sends[0].pop(drop_key, None)
        (wit_c / "sends.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(sends)
        )
        capsys.readouterr()
        rc = c5_bridge.main(["verify", str(run_c)])
        err = capsys.readouterr().err
        assert rc == 2
        assert err.strip() == expected_err


def test_canary_and_unicode_escape_leaks_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject PROMPT_CANARY variants and JSON \\uXXXX escaped private leaks."""
    # Bot-style SECRET_PILOT_PROMPT_CANARY_7731 caught via PROMPT_CANARY
    run_pc, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "pilot_canary", monkeypatch
    )
    batch_pc = run_pc / "batch"
    scs_pc = _read_jsonl(batch_pc / "scenarios.jsonl")
    scs_pc[1]["stop_or_unrun_reason"] = "SECRET_PILOT_PROMPT_CANARY_7731"
    (batch_pc / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(scs_pc)
    )
    _reseal_outer_manifest_and_registration(run_pc)
    capsys.readouterr()
    rc_pc = c5_bridge.main(["verify", str(run_pc)])
    err_pc = capsys.readouterr().err
    assert rc_pc == 2
    assert err_pc.strip() == "private_leak_detected at batch.scenarios.jsonl"
    assert "PROMPT_CANARY" not in err_pc

    # \u0053YNTHETIC_GOLD_PRIVATE_991 JSON escape in sends.jsonl
    run_es, _, wit_es, _ = _setup_prepared_and_delivered(
        tmp_path / "unicode_escape_sends", monkeypatch
    )
    raw_lines = (wit_es / "sends.jsonl").read_text("utf-8").splitlines()
    escaped_line = (
        raw_lines[0][:-1]
        + ',"note":"\\u0053YNTHETIC_GOLD_PRIVATE_991"}'
    )
    (wit_es / "sends.jsonl").write_text(
        escaped_line + "\n" + raw_lines[1] + "\n", encoding="utf-8"
    )
    capsys.readouterr()
    rc_es = c5_bridge.main(["verify", str(run_es)])
    err_es = capsys.readouterr().err
    assert rc_es == 2
    assert err_es.strip() == "private_leak_detected at witness.sends.jsonl"
    assert "SYNTHETIC_GOLD_PRIVATE_991" not in err_es

    # \u0053YNTHETIC_GOLD_PRIVATE_991 JSON escape in registration.json
    run_er, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "unicode_escape_reg", monkeypatch
    )
    raw_reg = (run_er / "registration.json").read_text("utf-8").strip()
    escaped_reg = (
        raw_reg[:-1] + ',"note":"\\u0053YNTHETIC_GOLD_PRIVATE_991"}\n'
    )
    (run_er / "registration.json").write_text(escaped_reg, encoding="utf-8")
    capsys.readouterr()
    rc_er = c5_bridge.main(["verify", str(run_er)])
    err_er = capsys.readouterr().err
    assert rc_er == 2
    assert err_er.strip() == "private_leak_detected at registration.json"
    assert "SYNTHETIC_GOLD_PRIVATE_991" not in err_er


def test_filesystem_errors_sanitized_no_path_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Raw OSError and RuntimeError never escape main() or echo host paths."""
    run_d, trust_d, wit_d, _ = _setup_prepared_and_delivered(
        tmp_path / "fs_err", monkeypatch
    )
    secret_path = "/secret/internal/host/path/xyz"

    def _boom_listdir(_fd: Any) -> list[str]:
        raise OSError(f"boom {secret_path}")

    # OSError inside c5_reader.verify_vendored_pack is sanitized
    monkeypatch.setattr(os, "listdir", _boom_listdir)
    capsys.readouterr()
    rc_os = c5_bridge.main(["verify", str(run_d)])
    err_os = capsys.readouterr().err
    assert rc_os == 2
    assert err_os.strip() == "io_error at vendored_pack"
    assert secret_path not in err_os

    # OSError inside c5_bridge._list_dir_fd on prepare is sanitized
    empty_dir = tmp_path / "empty_for_listdir"
    empty_dir.mkdir()
    capsys.readouterr()
    rc_prep_os = c5_bridge.main(["prepare", str(empty_dir)])
    err_prep_os = capsys.readouterr().err
    assert rc_prep_os == 2
    assert err_prep_os.strip() == "io_error at run_dir"
    assert secret_path not in err_prep_os

    monkeypatch.undo()
    run_r, trust_r, wit_r, _ = _setup_prepared_and_delivered(
        tmp_path / "resolve_loop", monkeypatch
    )

    def _boom_resolve(self: Path, strict: bool = False) -> Path:
        del self, strict
        raise RuntimeError(f"Symlink loop from {secret_path}")

    monkeypatch.setenv("C5_TEST_TRUST", str(trust_r))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_r))
    monkeypatch.setattr(Path, "resolve", _boom_resolve)
    capsys.readouterr()
    rc_rt = c5_bridge.main(["verify", str(run_r)])
    err_rt = capsys.readouterr().err
    assert rc_rt == 2
    assert err_rt.strip() == "invalid_path at run_dir"
    assert secret_path not in err_rt
    assert trust_d.exists() and wit_d.exists()


def test_pilot_projection_turn_and_revision_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce turn goal_id, batch_revision == 1, and SOURCE repo/path."""
    # Mismatched turn goal_id on turn_seq == 1
    run_g, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_goal", monkeypatch
    )
    batch_g = run_g / "batch"
    turns_g = _read_jsonl(batch_g / "turns.jsonl")
    turns_g[0]["goal_id"] = "goal-other-999"
    (batch_g / "turns.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(turns_g)
    )
    _reseal_outer_manifest_and_registration(run_g)
    capsys.readouterr()
    rc_g = c5_bridge.main(["verify", str(run_g)])
    err_g = capsys.readouterr().err
    assert rc_g == 2
    assert err_g.strip() == "projection_batch_mismatch at turns[0].goal_id"

    # Non-1 batch_revision rejected cleanly
    run_rv, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_rev", monkeypatch
    )
    batch_rv = run_rv / "batch"
    man_rv = audit_common.load_strict_json_bytes(
        (batch_rv / "manifest.json").read_bytes()
    )
    assert isinstance(man_rv, dict)
    man_rv["batch_revision"] = 2
    man_rv["prior_manifest_sha256"] = "1" * 64
    man_rv["revision_reason"] = "late_correction"
    man_rv["revision_evidence_refs"] = ["ev-1"]
    man_rv["changed_cell_ids"] = ["cell-pilot-a-r1"]
    mbytes_rv = audit_common.canonical_json_bytes(man_rv) + b"\n"
    (batch_rv / "manifest.json").write_bytes(mbytes_rv)
    reg_rv = audit_common.load_strict_json_bytes(
        (run_rv / "registration.json").read_bytes()
    )
    assert isinstance(reg_rv, dict)
    reg_rv["batch_revision"] = 2
    reg_rv["manifest_sha256"] = audit_common.sha256_bytes(mbytes_rv)
    (run_rv / "registration.json").write_bytes(
        audit_common.canonical_json_bytes(reg_rv) + b"\n"
    )
    capsys.readouterr()
    rc_rv = c5_bridge.main(["verify", str(run_rv)])
    err_rv = capsys.readouterr().err
    assert rc_rv == 2
    assert (
        err_rv.strip() == "pilot_revision_mismatch at manifest.batch_revision"
    )

    # Tampered SOURCE.json repo in vendored pack copy rejected
    run_sr, trust_sr, wit_sr, _ = _setup_prepared_and_delivered(
        tmp_path / "bad_source_repo", monkeypatch
    )
    fake_pack = tmp_path / "fake_vendored_pack"
    shutil.copytree(VENDORED_PACK_DIR, fake_pack)
    src_doc = _source_meta()
    src_doc["repo"] = "Other-Repo"
    (fake_pack / "SOURCE.json").write_bytes(
        audit_common.canonical_json_bytes(src_doc) + b"\n"
    )
    with pytest.raises(c5_bridge.BridgeError) as exc_info:
        c5_bridge.verify_run(
            run_sr,
            trust_path=trust_sr,
            witness_dir=wit_sr,
            vendored_pack_dir=fake_pack,
        )
    assert (exc_info.value.code, exc_info.value.path) == (
        "invalid_contract_source",
        "source.repo",
    )


def test_private_dir_prevalidation_and_nondir_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Pre-validate C5_MAN_PRIVATE_DIR, distinguish non-dir vs symlinks."""
    # Pre-existing private_dir/plan.json fails BEFORE creating run_dir
    run_clean = tmp_path / "must_stay_absent"
    trust_ok = tmp_path / "trust_ok.json"
    _write_trust_lock(trust_ok)
    priv_existing = tmp_path / "priv_existing"
    priv_existing.mkdir()
    (priv_existing / "plan.json").write_bytes(b"{}\n")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_ok))
    monkeypatch.setenv("C5_MAN_PRIVATE_DIR", str(priv_existing))
    capsys.readouterr()
    rc_pe = c5_bridge.main(["prepare", str(run_clean)])
    err_pe = capsys.readouterr().err
    assert rc_pe == 2
    assert err_pe.strip() == "file_exists at private.plan.json"
    assert not run_clean.exists()

    # Non-directory ancestor on run_dir -> invalid_path (not symlink_rejected)
    blocker = tmp_path / "not_a_dir"
    blocker.write_bytes(b"file\n")
    monkeypatch.delenv("C5_MAN_PRIVATE_DIR", raising=False)
    capsys.readouterr()
    rc_nd = c5_bridge.main(["prepare", str(blocker / "child_run")])
    err_nd = capsys.readouterr().err
    assert rc_nd == 2
    assert err_nd.strip() == "invalid_path at run_dir"

    # Symlinked run_dir rejected on prepare and verify
    real_empty = tmp_path / "real_empty"
    real_empty.mkdir()
    run_link = tmp_path / "run_link"
    run_link.symlink_to(real_empty)
    capsys.readouterr()
    rc_sp = c5_bridge.main(["prepare", str(run_link)])
    err_sp = capsys.readouterr().err
    assert rc_sp == 2
    assert err_sp.strip() == "symlink_rejected at run_dir"

    run_v, trust_v, wit_v, _ = _setup_prepared_and_delivered(
        tmp_path / "sym_dirs", monkeypatch
    )
    run_v_link = tmp_path / "run_v_link"
    run_v_link.symlink_to(run_v)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_v))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_v))
    capsys.readouterr()
    rc_sv = c5_bridge.main(["verify", str(run_v_link)])
    err_sv = capsys.readouterr().err
    assert rc_sv == 2
    assert err_sv.strip() == "symlink_rejected at run_dir"

    # Symlinked witness_dir rejected on verify
    wit_link = tmp_path / "wit_link"
    wit_link.symlink_to(wit_v)
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_link))
    capsys.readouterr()
    rc_sw = c5_bridge.main(["verify", str(run_v)])
    err_sw = capsys.readouterr().err
    assert rc_sw == 2
    assert err_sw.strip() == "symlink_rejected at C5_TEST_WITNESS_DIR"


def test_now_ts_internal_api_and_cli_clock_override_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects --now-ts forgery; internal helpers validate now_ts."""
    run_dir = tmp_path / "now_ts_run"
    trust_path = tmp_path / "now_ts_trust.json"
    wit_dir = tmp_path / "now_ts_wit"
    _write_trust_lock(
        trust_path,
        overrides={
            "valid_from_ts": "2026-12-19T00:00:00.000Z",
            "valid_until_ts": "2026-12-19T02:00:00.000Z",
        },
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_dir))
    monkeypatch.delenv("C5_MAN_PRIVATE_DIR", raising=False)

    # CLI must reject --now-ts flag so callers cannot forge validation clock
    capsys.readouterr()
    rc_cli_p = c5_bridge.main(
        ["prepare", str(run_dir), "--now-ts", FIXED_NOW_TS]
    )
    err_cli_p = capsys.readouterr().err
    assert rc_cli_p == 2
    assert err_cli_p.strip() == "invalid_arguments at argv"
    assert not run_dir.exists()

    rc_cli_v = c5_bridge.main(
        ["verify", str(run_dir), "--now-ts", FIXED_NOW_TS]
    )
    err_cli_v = capsys.readouterr().err
    assert rc_cli_v == 2
    assert err_cli_v.strip() == "invalid_arguments at argv"

    # Internal Python API: out-of-window (too early) fails prepare_run
    with pytest.raises(c5_plan.PlanContractError) as exc_early:
        c5_bridge.prepare_run(
            run_dir,
            trust_path=trust_path,
            now_ts="2026-12-18T23:59:59.000Z",
        )
    assert (exc_early.value.code, exc_early.value.path) == (
        "trust_lock_not_yet_valid",
        "valid_from_ts",
    )
    assert not run_dir.exists()

    # Internal Python API: in-window prepare_run + verify_run succeed
    prep_res = c5_bridge.prepare_run(
        run_dir, trust_path=trust_path, now_ts=FIXED_NOW_TS
    )
    assert prep_res["action"] == "prepare"
    _seal_synthetic_pilot_delivery(run_dir, wit_dir)

    ver_res = c5_bridge.verify_run(
        run_dir,
        trust_path=trust_path,
        witness_dir=wit_dir,
        now_ts=FIXED_NOW_TS,
    )
    assert ver_res["witness_verified"] is True

    # Internal Python API: out-of-window (expired) fails verify_run
    with pytest.raises(c5_plan.PlanContractError) as exc_late:
        c5_bridge.verify_run(
            run_dir,
            trust_path=trust_path,
            witness_dir=wit_dir,
            now_ts="2026-12-19T03:00:00.000Z",
        )
    assert (exc_late.value.code, exc_late.value.path) == (
        "trust_lock_expired",
        "valid_until_ts",
    )

    # Internal Python API: malformed now_ts fails cleanly
    with pytest.raises(c5_plan.PlanContractError) as exc_bad:
        c5_bridge.verify_run(
            run_dir,
            trust_path=trust_path,
            witness_dir=wit_dir,
            now_ts="not-a-timestamp",
        )
    assert (exc_bad.value.code, exc_bad.value.path) == (
        "invalid_timestamp",
        "now_ts",
    )


def test_f4_omitted_failed_stream_and_attempt_caught_by_witness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F4: Dropped failed stream+attempt & re-digested batch fails witness."""
    run_f4, _, _, _ = _setup_prepared_and_delivered(
        tmp_path / "f4_stream", monkeypatch
    )
    batch_dir = run_f4 / "batch"

    # Drop failed cell-pilot-b-r1 event, attempt, and watermark; recompute
    # run digests & outer manifest + registration so batch is self-consistent
    events = [
        r
        for r in _read_jsonl(batch_dir / "events.jsonl")
        if r["cell_id"] != "cell-pilot-b-r1"
    ]
    attempts = [
        r
        for r in _read_jsonl(batch_dir / "attempts.jsonl")
        if r["cell_id"] != "cell-pilot-b-r1"
    ]
    stages = _read_jsonl(batch_dir / "stages.jsonl")
    work_units = _read_jsonl(batch_dir / "work_units.jsonl")
    runs = _read_jsonl(batch_dir / "runs.jsonl")
    for run in runs:
        if run["cell_id"] == "cell-pilot-b-r1":
            owned = [
                r
                for r in (*stages, *work_units, *attempts, *events)
                if r["cell_id"] == run["cell_id"]
                and r["run_id"] == run["run_id"]
            ]
            run["effective_config_digest"] = (
                c5_digests.effective_config_digest(run, owned)
            )
            run["run_receipt_digest"] = c5_digests.run_receipt_digest(
                run, owned
            )

    (batch_dir / "events.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(events)
    )
    (batch_dir / "attempts.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(attempts)
    )
    (batch_dir / "runs.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(runs)
    )
    man = audit_common.load_strict_json_bytes(
        (batch_dir / "manifest.json").read_bytes()
    )
    assert isinstance(man, dict)
    man["stream_watermarks"] = [
        wm
        for wm in man["stream_watermarks"]
        if wm["cell_id"] != "cell-pilot-b-r1"
    ]
    (batch_dir / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(man) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_f4)

    # Confirm the forged batch itself passes read_batch + verify_receipts!
    reg = audit_common.load_strict_json_bytes(
        (run_f4 / "registration.json").read_bytes()
    )
    proj = audit_common.load_strict_json_bytes(
        (run_f4 / "projection.json").read_bytes()
    )
    assert isinstance(reg, dict) and isinstance(proj, dict)
    forged_pack = c5_reader.read_batch(
        batch_dir, reg, tuple(proj["assigned_cells"])
    )
    c5_reader.verify_receipts(forged_pack)

    # Yet bridge verify catches F4 via independent external witness!
    capsys.readouterr()
    rc_f4 = c5_bridge.main(["verify", str(run_f4)])
    err_f4 = capsys.readouterr().err
    assert rc_f4 == 2
    assert (
        err_f4.strip() == "witness_stream_mismatch at witness.stream_directory"
    )

    # Variant: keep stream_watermarks intact with last_seq=1? No, if event
    # stays then attempt is referenced; keep empty stream_watermark=0? No,
    # witness has last_seq=1. Also test keeping BOTH streams matching witness
    # while dropping a non-event-referenced dispatch? Wait: check pure
    # dispatch omission when witness has an extra observed dispatch not in
    # attempts (e.g. failed attempt never recorded in batch, only witness).
    run_f4b, _, wit_f4b, _ = _setup_prepared_and_delivered(
        tmp_path / "f4_extra_disp", monkeypatch
    )
    wdoc = audit_common.load_strict_json_bytes(
        (wit_f4b / "witness.json").read_bytes()
    )
    assert isinstance(wdoc, dict)
    wdoc["observed_dispatches"].append("disp-hidden-retry-99")
    wdoc["observed_dispatches"].sort()
    wbytes = audit_common.canonical_json_bytes(wdoc) + b"\n"
    (wit_f4b / "witness.json").write_bytes(wbytes)
    sends_b = _read_jsonl(wit_f4b / "sends.jsonl")
    extra_send = dict(sends_b[1])
    extra_send["dispatch_id"] = "disp-hidden-retry-99"
    sends_b.append(extra_send)
    (wit_f4b / "sends.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(sends_b)
    )
    man_b = audit_common.load_strict_json_bytes(
        (run_f4b / "batch" / "manifest.json").read_bytes()
    )
    assert isinstance(man_b, dict)
    man_b["witness_manifest_sha256"] = audit_common.sha256_bytes(wbytes)
    (run_f4b / "batch" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(man_b) + b"\n"
    )
    _reseal_outer_manifest_and_registration(run_f4b)

    capsys.readouterr()
    rc_f4b = c5_bridge.main(["verify", str(run_f4b)])
    err_f4b = capsys.readouterr().err
    assert rc_f4b == 2
    assert (
        err_f4b.strip()
        == "witness_dispatch_mismatch at witness.observed_dispatches"
    )


# ---------------------------------------------------------------------------
# 4. python -S Stdlib-Only Isolation & Zero Bot Imports
# ---------------------------------------------------------------------------


def test_python_s_import_and_zero_bot_imports() -> None:
    """tests/c5_bridge.py must pass python -S and import zero Bot packages."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ".",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import tests.c5_bridge as m; assert callable(m.main)",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    src_path = REPO_ROOT / "tests" / "c5_bridge.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {"mcp_server_phytomni", "mcp_client_phytomni", "pydantic"}
    assert not (imported & forbidden)
    allowed_non_stdlib = {"scripts"}
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    unexpected = imported - set(stdlib_names) - allowed_non_stdlib
    assert not unexpected


# ---------------------------------------------------------------------------
# 5. Task 28 Full Cross-Repo Bridge (prepare-full / register / check / mutate)
# ---------------------------------------------------------------------------


def _simulate_official_bot_delivery(
    job_dir: Path,
    witness_dir: Path,
    *,
    producer_commit: str,
    cutoff_ts: str = "2026-12-19T10:05:00.000Z",
    exported_ts: str = "2026-12-19T10:06:00.000Z",
) -> dict[str, bytes]:
    """Emit a Bot-schema 8-file delivery/ + registration.json + witness dir."""
    projection = audit_common.load_strict_json_bytes(
        (job_dir / "projection.json").read_bytes()
    )
    binding = audit_common.load_strict_json_bytes(
        (job_dir / "binding.json").read_bytes()
    )
    assert isinstance(projection, dict) and isinstance(binding, dict)
    src = _source_meta()

    arms_by_id = {str(a["arm_id"]): a for a in projection["arms"]}
    scs_by_id = {str(s["scenario_id"]): s for s in projection["scenarios"]}
    exp_id = str(projection["experiment_id"])
    batch_id = str(projection["batch_id"])
    obs_id = str(binding["observation_id"])
    producer_id = "bot-c5-matrix"

    tables: dict[str, list[dict[str, Any]]] = {
        "scenarios": [],
        "turns": [],
        "runs": [],
        "stages": [],
        "work_units": [],
        "attempts": [],
        "events": [],
    }
    watermarks: list[dict[str, Any]] = []
    send_rows: list[dict[str, Any]] = []
    cell_atts: list[dict[str, Any]] = []
    stream_details: list[dict[str, Any]] = []

    agent_by_wf = {
        "chat-direct-v1": ("ChatAgent", False, "off"),
        "knowledge-hybrid-v1": ("KnowledgeAgent", True, "on"),
        "knowledge-auto-v1": ("KnowledgeAgent", True, "auto"),
        "data-nl2sql-v1": ("DataAgent", False, "off"),
        "review-deep-v1": ("ReviewAgent", True, "auto"),
    }
    model_by_prof = {
        "model-profile-a": "phyto-model-a",
        "model-profile-b": "phyto-model-b",
    }

    for idx, cell in enumerate(projection["assigned_cells"]):
        cid = str(cell["cell_id"])
        arm = arms_by_id[str(cell["arm_id"])]
        sc = scs_by_id[str(cell["scenario_id"])]
        wf_name = str(arm["workflow_profile"])
        agent_name, use_ret, ext_pol = agent_by_wf[wf_name]
        bound_model = model_by_prof[str(arm["model_profile"])]
        t0 = f"2026-12-19T10:00:{idx * 2:02d}.000Z"
        t1 = f"2026-12-19T10:00:{idx * 2 + 1:02d}.000Z"

        turn_id = f"turn-{cid}-1"
        run_id = f"run-{cid}-1"
        stage_id = f"stage-{cid}-1"
        unit_id = f"unit-{cid}-1"
        call_id = f"call-{cid}-1"
        disp_id = f"disp-{cid}-1"
        stream_id = f"stream-{cid}"

        hist_dig = c5_digests.context_digest([])
        in_dig = c5_digests.input_digest(
            {
                "context_digest": hist_dig,
                "evidence_snapshot": None,
                "materials": list(sc["material_refs"]),
                "question": f"Synthetic query {sc['question_id']}",
            }
        )
        out_dig = audit_common.canonical_json_digest(
            {
                "cell_id": cid,
                "input_digest": in_dig,
                "bound_model": bound_model,
                "workflow_profile": wf_name,
            }
        )
        tpl_sha = audit_common.canonical_json_digest(
            {"workflow_profile": wf_name, "prompt_path": "system/ai4ps"}
        )
        prompt_tpls = [{"template_id": f"tpl-{wf_name}", "sha256": tpl_sha}]
        usage = {
            "tool_attempts_charged": 0,
            "tool_attempts_pending": 0,
            "model_calls": 1,
            "prompt_tokens": 24,
            "completion_tokens": 12,
            "cost_usd": 0.002,
            "duration_ms": 40,
            "has_unknown_usage": False,
        }
        int_rr = (
            {
                "applicable": True,
                "policy": "on",
                "raw_status": "applied",
                "effective": "enabled",
                "degraded_reason": None,
            }
            if use_ret
            else {
                "applicable": False,
                "policy": None,
                "raw_status": None,
                "effective": None,
                "degraded_reason": None,
            }
        )
        ext_rr = (
            {
                "applicable": True,
                "policy": ext_pol,
                "raw_status": "applied",
                "effective": "enabled",
                "degraded_reason": None,
            }
            if use_ret
            else {
                "applicable": False,
                "policy": None,
                "raw_status": None,
                "effective": None,
                "degraded_reason": None,
            }
        )
        gen_params = {
            "temperature": None,
            "top_p": None,
            "frequency_penalty": None,
            "presence_penalty": None,
            "n": 1,
            "max_tokens": 256,
            "reasoning_effort": None,
            "response_format_type": "text",
            "missing_evidence_reasons": [],
        }

        stage_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": turn_id,
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": stage_id,
            "stage_order": 0,
            "stage_entry_seq": 1,
            "stage_key": (
                "retrieve_and_generate" if use_ret else "chat_generate"
            ),
            "upstream_input_source": "initial_turn",
            "upstream_section_digest": c5_digests.stage_section_digest(
                "initial_turn", [in_dig]
            ),
            "stage_input_digest": in_dig,
            "stage_output_digest": out_dig,
            "evidence_digest": None,
            "evidence_access_digest": None,
            "prompt_templates": prompt_tpls,
            "prompt_digest": c5_digests.prompt_templates_digest(prompt_tpls),
            "tool_permissions": ["css_search"] if use_ret else [],
            "network_access": "none",
            "network_allowlist_digest": None,
            "retry_policy": {"max_attempts": 1, "backoff": "none"},
            "cache_policy": "isolated-v1",
            "dedup_policy": "isolated-v1",
            "cache_identity": f"cache-{cid}",
            "dedup_identity": f"dedup-{cid}",
            "retrieval_policy": "hybrid" if use_ret else None,
            "internal_rerank_policy": "on" if use_ret else None,
            "external_rerank_policy": ext_pol if use_ret else None,
            "non_target_service_config_digest": None,
            "expected_unit_ids": [unit_id],
            "expected_units_ref": None,
            "stage_status": "succeeded",
            "aggregation_status": "complete",
            "missing_evidence_reasons": [],
        }
        unit_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": turn_id,
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": stage_id,
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": unit_id,
            "unit_index": 0,
            "unit_status": "succeeded",
            "selected_output_status": "unit_output",
            "substitution_source_unit_id": None,
            "substitution_reason": None,
            "material_digest": out_dig,
            "material_ref": f"mat-{unit_id}",
            "checkpoint_ref": f"ckpt-{unit_id}",
            "missing_evidence_reasons": [],
        }
        req_dig = audit_common.canonical_json_digest(
            {
                "input_digest": in_dig,
                "bound_model": bound_model,
                "seed_sent": cell["seed_requested"],
            }
        )
        attempt_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": turn_id,
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": stage_id,
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": unit_id,
            "unit_index": 0,
            "role_key": "generator",
            "call_id": call_id,
            "attempt_no": 1,
            "dispatch_id": disp_id,
            "parent_call_id": None,
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "request_digest": req_dig,
            "response_digest": out_dig,
            "requested_model": bound_model,
            "bound_model": bound_model,
            "reported_model": bound_model,
            "deployment_verified_version": None,
            "deployment_evidence_digest": None,
            "model_fallback_reason": None,
            "seed_sent": cell["seed_requested"],
            "seed_verification": "unverified",
            "retrieval_mode": "hybrid" if use_ret else "none",
            "retrieval_scope_digest": None,
            "internal_rerank": int_rr,
            "external_rerank": ext_rr,
            "service_version": None,
            "data_snapshot_version": None,
            "generation_params": gen_params,
            "policy_deviation_codes": [],
            "usage": dict(usage),
            "started_ts": t0,
            "finished_ts": t1,
            "outcome": "succeeded",
            "error_code": None,
            "missing_evidence_reasons": ["deployment_manifest_unavailable"],
        }
        event_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "subject_kind": "attempt",
            "subject_id": disp_id,
            "run_id": run_id,
            "role_key": "generator",
            "producer_id": producer_id,
            "stream_id": stream_id,
            "seq": 1,
            "event_id": f"evt-{cid}-1",
            "event_ts": t0,
            "recorded_ts": t1,
            "causal_refs": [],
            "event_type": "dispatch_confirmed",
            "reason_code": None,
            "dispatch_id": disp_id,
            "supplement_seq": None,
            "updated_input_digest": None,
            "cache_source_scope": None,
            "count_delta": None,
            "evidence_ref": None,
        }
        run_rec: dict[str, Any] = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": turn_id,
            "turn_seq": 1,
            "run_id": run_id,
            "run_role": "primary",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "bot_run_id": f"bot-{run_id}",
            "origin": "standalone",
            "submission_id": None,
            "requested_config": arm["requested_config"],
            "workflow_profile": wf_name,
            "workflow_version": f"wf-{wf_name}",
            "evidence_mode": arm["evidence_mode"],
            "budget_policy": dict(sc["budget_policy"]),
            "randomness_protocol": arm["randomness_protocol"],
            "seed_requested": cell["seed_requested"],
            "observation_mode": "synthetic",
            "progress_state": "terminal",
            "run_status": "succeeded",
            "output_ref": f"out-{run_id}",
            "output_revision": 1,
            "output_digest": out_dig,
            "usage": dict(usage),
            "missing_evidence_reasons": ["deployment_manifest_unavailable"],
            "non_attributable_reasons": ["deployment_manifest_unavailable"],
            "input_digest": in_dig,
        }
        children = (stage_rec, unit_rec, attempt_rec, event_rec)
        run_rec["effective_config_digest"] = (
            c5_digests.effective_config_digest(run_rec, children)
        )
        run_rec["run_receipt_digest"] = c5_digests.run_receipt_digest(
            run_rec, children
        )
        turn_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": turn_id,
            "turn_seq": 1,
            "prior_turn_id": None,
            "goal_id": sc["initial_goal_id"],
            "prior_goal_id": None,
            "script_node_id": None,
            "history_digest": hist_dig,
            "input_digest": in_dig,
            "supplement_count": 0,
            "latest_input_digest": in_dig,
            "entry_mode": arm["entry_mode"],
            "candidate_set_digest": None,
            "candidate_count": None,
            "c8_intent_ref": None,
            "selected_agent": agent_name,
            "params_valid": True,
            "dispatched": True,
            "no_run_reason": None,
            "turn_budget_cap": sc["budget_policy"]["turn_tool_cap"],
            "turn_usage": dict(usage),
            "delivered_run_id": run_id,
            "delivered_output_revision": 1,
            "delivered_output_digest": out_dig,
        }
        scenario_rec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "scenario_id": sc["scenario_id"],
            "question_id": sc["question_id"],
            "replicate_id": cell["replicate_id"],
            "arm_id": arm["arm_id"],
            "input_source_stratum": sc["input_source_stratum"],
            "execution_mode": arm["execution_mode"],
            "entry_mode": arm["entry_mode"],
            "initial_goal_id": sc["initial_goal_id"],
            "initial_goal_digest": sc["initial_goal_digest"],
            "script_digest": sc["script_digest"],
            "budget_policy": dict(sc["budget_policy"]),
            "progress_state": "terminal",
            "terminal_status": "succeeded",
            "stop_or_unrun_reason": None,
            "usage": dict(usage),
            "budget_violation": False,
            "shared_evidence_refs": [],
        }
        tables["scenarios"].append(scenario_rec)
        tables["turns"].append(turn_rec)
        tables["runs"].append(run_rec)
        tables["stages"].append(stage_rec)
        tables["work_units"].append(unit_rec)
        tables["attempts"].append(attempt_rec)
        tables["events"].append(event_rec)
        watermarks.append(
            {
                "cell_id": cid,
                "producer_id": producer_id,
                "stream_id": stream_id,
                "last_seq": 1,
            }
        )
        stream_details.append(
            {
                "experiment_id": exp_id,
                "batch_id": batch_id,
                "cell_id": cid,
                "producer_id": producer_id,
                "stream_id": stream_id,
                "metering_boundary": "synthetic_transport",
                "last_seq": 1,
                "initial": False,
            }
        )
        send_rows.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "batch_id": batch_id,
                "executor_repo": "bot",
                "cell_id": cid,
                "turn_id": turn_id,
                "turn_seq": 1,
                "run_id": run_id,
                "producer_id": producer_id,
                "stream_id": stream_id,
                "seq": 1,
                "call_id": call_id,
                "attempt_no": 1,
                "dispatch_id": disp_id,
                "parent_call_id": None,
                "permit_id": f"perm-{disp_id}",
                "generation": 1,
                "halt_version": 0,
                "holder_ref": "holder-full-01",
                "process_identity": "proc-full-01",
                "metering_boundary": "synthetic_transport",
                "call_category": "model",
                "counts_against_tool_budget": False,
                "request_digest": req_dig,
                "recorded_ts": t0,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "settlement_state": "settled_consumed",
                "error_code": None,
                "response_digest": None,
                "usage": None,
                "call_ledger_ref": None,
                "settled_ts": t0,
            }
        )
        cell_atts.append(
            {
                "cell_id": cid,
                "stream_ids": [stream_id],
                "dispatch_count": 1,
                "tool_dispatch_count": 0,
                "confirmed_sent_count": 1,
                "failed_count": 0,
                "proved_unsent_count": 0,
                "unknown_count": 0,
                "zero_call": False,
                "zero_tool_call": True,
                "verified": True,
                "reasons": [],
            }
        )

    sort_fns = {
        "scenarios": c5_digests.scenario_sort_key,
        "turns": c5_digests.turn_sort_key,
        "runs": c5_digests.run_sort_key,
        "stages": c5_digests.stage_sort_key,
        "work_units": c5_digests.work_unit_sort_key,
        "attempts": c5_digests.attempt_sort_key,
        "events": c5_digests.event_sort_key,
    }
    for tname, key_fn in sort_fns.items():
        tables[tname].sort(key=key_fn)
    watermarks.sort(
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"])
    )
    send_rows.sort(
        key=lambda s: (
            s["cell_id"],
            s["call_id"],
            s["attempt_no"],
            s["dispatch_id"],
        )
    )

    witness_dir.mkdir(parents=True, exist_ok=True)
    witness_ref = f"wit-{batch_id}"
    streams_bytes = audit_common.canonical_json_bytes(watermarks) + b"\n"
    sends_bytes = c5_digests.canonical_jsonl_bytes(send_rows)
    witness_doc = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "witness_ref": witness_ref,
        "observed_dispatches": sorted(
            str(r["dispatch_id"]) for r in send_rows
        ),
        "stream_directory": watermarks,
    }
    witness_bytes = audit_common.canonical_json_bytes(witness_doc) + b"\n"
    witness_sha = audit_common.sha256_bytes(witness_bytes)
    att_doc = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "observation_id": obs_id,
        "executor_repo": "bot",
        "custodian_id": "witness-custodian-1",
        "custodian_kind": "independent_witness_custodian",
        "witness_ref": witness_ref,
        "cutoff_ts": cutoff_ts,
        "witness_manifest_sha256": witness_sha,
        "streams_sha256": audit_common.sha256_bytes(streams_bytes),
        "sends_sha256": audit_common.sha256_bytes(sends_bytes),
        "metering_boundaries": ["synthetic_transport"],
        "tool_categories": ["retrieval", "tool"],
        "zero_call_close_conditions": ["all_streams_registered"],
        "initial_streams": [],
        "stream_details": stream_details,
        "zero_call_cells": sorted(
            a["cell_id"]
            for a in cell_atts
            if a["zero_call"] and a["verified"]
        ),
        "cell_attestations": cell_atts,
    }
    (witness_dir / "streams.json").write_bytes(streams_bytes)
    (witness_dir / "sends.jsonl").write_bytes(sends_bytes)
    (witness_dir / "witness.json").write_bytes(witness_bytes)
    (witness_dir / "attestations.json").write_bytes(
        audit_common.canonical_json_bytes(att_doc) + b"\n"
    )

    delivery_dir = job_dir / "delivery"
    delivery_dir.mkdir(parents=True, exist_ok=False)
    sent_bytes: dict[str, bytes] = {}
    file_entries: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        tname = fname[: -len(".jsonl")]
        raw = c5_digests.canonical_jsonl_bytes(tables[tname])
        (delivery_dir / fname).write_bytes(raw)
        sent_bytes[fname] = raw
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[tname]),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    cell_ids = sorted(str(c["cell_id"]) for c in projection["assigned_cells"])
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": src["manifest_sha256"],
        "producer_commit": producer_commit,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": projection["plan_digest"],
        "projection_digest": projection["projection_digest"],
        "observation_id": obs_id,
        "batch_id": batch_id,
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
        "witness_ref": witness_ref,
        "witness_manifest_sha256": witness_sha,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            cell_ids
        ),
        "assigned_cell_count": len(cell_ids),
        "files": file_entries,
    }
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (delivery_dir / "manifest.json").write_bytes(manifest_bytes)
    sent_bytes["manifest.json"] = manifest_bytes

    registration = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "observation_id": obs_id,
        "batch_revision": 1,
        "manifest_sha256": audit_common.sha256_bytes(manifest_bytes),
    }
    (job_dir / "registration.json").write_bytes(
        audit_common.canonical_json_bytes(registration) + b"\n"
    )
    return sent_bytes


def test_full_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Task 28 prepare-full -> register -> paired_ablation -> check-full."""
    from scripts import paired_ablation

    run_dir = tmp_path / "run_dir"
    man_case = tmp_path / "man_case"
    b_witness = tmp_path / "b_witness"
    trust_w1 = tmp_path / "trust_w1" / "trust.json"
    run_dir.mkdir()
    man_case.mkdir()
    b_witness.mkdir()

    monkeypatch.setenv("B_WITNESS", str(b_witness))
    monkeypatch.setenv("C5_TEST_PRODUCER_SHA", SYNTH_PRODUCER_SHA)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w1))
    monkeypatch.delenv("C5_OBSERVATION_ID", raising=False)

    rc_prep = c5_bridge.main(["prepare-full", str(run_dir), str(man_case)])
    prep_out = capsys.readouterr()
    assert rc_prep == 0, prep_out.err
    prep_doc = json.loads(prep_out.out)
    assert prep_doc["action"] == "prepare-full"
    assert prep_doc["trust_file"] == "external:C5_TEST_TRUST"
    assert prep_doc["coverage_gaps"]
    assert prep_doc["pending_live_verification"]

    # Strict exchange isolation: RUN_DIR contains ONLY jobs/<opaque_id>/
    assert sorted(p.name for p in run_dir.iterdir()) == ["jobs"]
    job_dirs = sorted(p for p in (run_dir / "jobs").iterdir() if p.is_dir())
    assert len(job_dirs) >= 2
    for jdir in job_dirs:
        assert sorted(p.name for p in jdir.iterdir()) == [
            "binding.json",
            "projection.json",
        ]

    # Private artifacts live strictly inside MAN_CASE; trust lives externally
    assert (man_case / "plan.json").is_file()
    assert (man_case / "m_control_trust.json").is_file()
    assert not (man_case / "trust.json").exists()
    assert trust_w1.is_file()
    assert (man_case / "scores.json").is_file()
    assert (man_case / "m_control" / "control-manifest.json").is_file()
    assert (man_case / "m_control" / "controls.jsonl").is_file()
    assert (man_case / "m_witness" / "witness.json").is_file()

    sent_by_job: dict[str, dict[str, bytes]] = {}
    for jdir in job_dirs:
        sent_by_job[jdir.name] = _simulate_official_bot_delivery(
            jdir,
            b_witness / jdir.name,
            producer_commit=SYNTH_PRODUCER_SHA,
        )

    rc_reg = c5_bridge.main(["register", str(run_dir), str(man_case)])
    reg_out = capsys.readouterr()
    assert rc_reg == 0, reg_out.err
    reg_doc = json.loads(reg_out.out)
    assert reg_doc["action"] == "register"
    assert reg_doc["dual_audit_verified"] is True

    rc_pa = paired_ablation.main(
        [
            "--manifest",
            str(man_case / "plan.json"),
            "--deliveries",
            str(man_case / "register.json"),
            "--evidence",
            str(man_case / "proof.json"),
            "--judgments",
            str(man_case / "scores.json"),
            "--output-dir",
            str(man_case / "out"),
        ]
    )
    pa_out = capsys.readouterr()
    assert rc_pa == 0, pa_out.err

    rc_chk = c5_bridge.main(["check-full", str(run_dir), str(man_case)])
    chk_out = capsys.readouterr()
    assert rc_chk == 0, chk_out.err
    chk_doc = json.loads(chk_out.out)
    assert chk_doc["action"] == "check-full"
    assert chk_doc["received_bytes_eq_sent_bytes"] is True
    assert chk_doc["coverage_keys"] == chk_doc["expected_cells"]
    assert chk_doc["real_eligible"] == 0
    assert chk_doc["analysis_lock_verified"] is True
    for jname, sent_map in sent_by_job.items():
        for fname, raw in sent_map.items():
            rec_path = man_case / "intake" / jname / "delivery" / fname
            assert rec_path.read_bytes() == raw

    for mod_name, rel_name in (
        ("tests.c5_bridge_full", "c5_bridge_full.py"),
        ("tests.c5_bridge_mutants", "c5_bridge_mutants.py"),
    ):
        proc_s = subprocess.run(
            [sys.executable, "-S", "-c", f"import {mod_name}"],
            cwd=REPO_ROOT,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": ".",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_s.returncode == 0, proc_s.stderr
        tree_s = ast.parse((REPO_ROOT / "tests" / rel_name).read_text("utf-8"))
        imp_s: set[str] = set()
        for node in ast.walk(tree_s):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imp_s.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imp_s.add(node.module.split(".")[0])
        assert not (imp_s & {"mcp_server_phytomni", "mcp_client_phytomni"})
        stdlib_s = getattr(sys, "stdlib_module_names", frozenset())
        assert not (imp_s - set(stdlib_s) - {"scripts"})

    # Separate observation window + whole-batch rev2 remain independent
    run_w2 = tmp_path / "run_w2"
    man_w2 = tmp_path / "man_w2"
    wit_w2 = tmp_path / "wit_w2"
    trust_w2 = tmp_path / "trust_w2" / "trust.json"
    run_w2.mkdir()
    man_w2.mkdir()
    wit_w2.mkdir()
    monkeypatch.setenv("B_WITNESS", str(wit_w2))
    monkeypatch.setenv("C5_OBSERVATION_ID", "obs-full-w2")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w2))
    assert c5_bridge.main(["prepare-full", str(run_w2), str(man_w2)]) == 0
    capsys.readouterr()
    for jdir in sorted((run_w2 / "jobs").iterdir()):
        _simulate_official_bot_delivery(
            jdir,
            wit_w2 / jdir.name,
            producer_commit=SYNTH_PRODUCER_SHA,
            cutoff_ts="2026-12-19T11:05:00.000Z",
            exported_ts="2026-12-19T11:06:00.000Z",
        )
    # Emit whole-batch revision (batch_revision=2) with correction_note
    from tests import c5_bridge_mutants

    j_rev = run_w2 / "jobs" / "job-b01"
    shutil.copytree(j_rev / "delivery", j_rev / "delivery_rev2")
    shutil.copy2(j_rev / "registration.json", j_rev / "registration_rev2.json")
    v1_raw_sha = audit_common.sha256_file(j_rev / "delivery" / "manifest.json")
    evs_w2 = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j_rev / "delivery_rev2" / "events.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    c0_w2 = [e for e in evs_w2 if e["cell_id"] == "cell-m0-w0-r1"]
    note_w2 = {
        **c0_w2[-1],
        "seq": int(c0_w2[-1]["seq"]) + 1,
        "event_id": "ev-corr-note-w2",
        "event_type": "correction_note",
        "event_ts": "2026-12-19T11:04:00.000Z",
        "recorded_ts": "2026-12-19T11:06:30.000Z",
        "subject_kind": "run",
        "subject_id": c0_w2[-1]["run_id"],
        "dispatch_id": None,
        "reason_code": "pre_cutoff_export_omission",
        "evidence_ref": "ev-rev2-w2-01",
        "causal_refs": [c0_w2[-1]["event_id"]],
    }
    all_evs_w2 = sorted(
        [*evs_w2, note_w2],
        key=lambda r: (
            r["cell_id"],
            r["producer_id"],
            r["stream_id"],
            r["seq"],
        ),
    )
    (j_rev / "delivery_rev2" / "events.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(all_evs_w2)
    )
    sc_rows = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j_rev / "delivery_rev2" / "scenarios.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    for row in sc_rows:
        if row["cell_id"] == "cell-m0-w0-r1":
            row["shared_evidence_refs"] = ["ev-rev2-w2-01"]
    (j_rev / "delivery_rev2" / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(sc_rows)
    )
    m2 = audit_common.load_strict_json_bytes(
        (j_rev / "delivery_rev2" / "manifest.json").read_bytes()
    )
    assert isinstance(m2, dict)
    m2["batch_revision"] = 2
    m2["prior_manifest_sha256"] = v1_raw_sha
    m2["revision_reason"] = "pre_cutoff_export_omission"
    m2["revision_evidence_refs"] = ["ev-rev2-w2-01"]
    m2["changed_cell_ids"] = ["cell-m0-w0-r1"]
    m2["exported_ts"] = "2026-12-19T11:07:00.000Z"
    for wm in m2["stream_watermarks"]:
        if wm["cell_id"] == "cell-m0-w0-r1":
            wm["last_seq"] = int(wm["last_seq"]) + 1
    (j_rev / "delivery_rev2" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(m2) + b"\n"
    )
    c5_bridge_mutants._resign_outer_delivery(
        j_rev,
        delivery_name="delivery_rev2",
        reg_name="registration_rev2.json",
        recompute_run_digests=True,
    )
    (man_w2 / "revision_evidence").mkdir()
    (man_w2 / "revision_evidence" / "job-b01.json").write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "kind": "pre_cutoff_omission",
                "common_cause_checked": True,
                "common_cause_resolved": True,
                "fact_time": "2026-12-19T11:04:00.000Z",
                "discovery_time": "2026-12-19T11:06:30.000Z",
                "exported_ts": "2026-12-19T11:07:00.000Z",
                "revision_reason": "pre_cutoff_export_omission",
                "revision_evidence_refs": ["ev-rev2-w2-01"],
                "changed_cell_ids": ["cell-m0-w0-r1"],
                "root_cause_scope": "batch_local",
            }
        )
        + b"\n"
    )

    assert c5_bridge.main(["register", str(run_w2), str(man_w2)]) == 0
    capsys.readouterr()
    assert (
        paired_ablation.main(
            [
                "--manifest",
                str(man_w2 / "plan.json"),
                "--deliveries",
                str(man_w2 / "register.json"),
                "--evidence",
                str(man_w2 / "proof.json"),
                "--judgments",
                str(man_w2 / "scores.json"),
                "--output-dir",
                str(man_w2 / "out"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert c5_bridge.main(["check-full", str(run_w2), str(man_w2)]) == 0
    w2_doc = json.loads(capsys.readouterr().out)
    assert w2_doc["observation_id"] == "obs-full-w2"
    assert w2_doc["observation_id"] != chk_doc["observation_id"]
    assert w2_doc["coverage_keys"] == chk_doc["coverage_keys"]
    assert w2_doc["real_eligible"] == 0
    w2_lock = json.loads((man_w2 / "out" / "analysis-lock.json").read_text())
    b1_lock = next(
        r
        for r in w2_lock["selected_revisions"]
        if r["batch_id"] == "batch-full-b1"
    )
    assert b1_lock["batch_revision"] == 2


def test_semantic_mutants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Task 28 mutate exercises all 10 semantic categories on fresh copies."""
    from scripts import paired_ablation

    run_dir = tmp_path / "run_dir"
    man_case = tmp_path / "man_case"
    b_witness = tmp_path / "b_witness"
    trust_ext = tmp_path / "trust_ext" / "trust.json"
    run_dir.mkdir()
    man_case.mkdir()
    b_witness.mkdir()

    monkeypatch.setenv("B_WITNESS", str(b_witness))
    monkeypatch.setenv("C5_TEST_PRODUCER_SHA", SYNTH_PRODUCER_SHA)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_ext))
    monkeypatch.delenv("C5_OBSERVATION_ID", raising=False)

    assert c5_bridge.main(["prepare-full", str(run_dir), str(man_case)]) == 0
    capsys.readouterr()
    for jdir in sorted((run_dir / "jobs").iterdir()):
        _simulate_official_bot_delivery(
            jdir,
            b_witness / jdir.name,
            producer_commit=SYNTH_PRODUCER_SHA,
        )
    # Include an already-approved rev2 with correction_note in positive RUN_DIR
    from tests import c5_bridge_mutants

    j1 = run_dir / "jobs" / "job-b01"
    shutil.copytree(j1 / "delivery", j1 / "delivery_rev2")
    shutil.copy2(j1 / "registration.json", j1 / "registration_rev2.json")
    v1_sha = audit_common.sha256_file(j1 / "delivery" / "manifest.json")
    evs_m = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j1 / "delivery_rev2" / "events.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    c0_m = [e for e in evs_m if e["cell_id"] == "cell-m0-w0-r1"]
    note_m = {
        **c0_m[-1],
        "seq": int(c0_m[-1]["seq"]) + 1,
        "event_id": "ev-corr-note-mut",
        "event_type": "correction_note",
        "event_ts": "2026-12-19T10:04:00.000Z",
        "recorded_ts": "2026-12-19T10:06:30.000Z",
        "subject_kind": "run",
        "subject_id": c0_m[-1]["run_id"],
        "dispatch_id": None,
        "reason_code": "pre_cutoff_export_omission",
        "evidence_ref": "ev-rev2-mut-01",
        "causal_refs": [c0_m[-1]["event_id"]],
    }
    all_evs_m = sorted(
        [*evs_m, note_m],
        key=lambda r: (
            r["cell_id"],
            r["producer_id"],
            r["stream_id"],
            r["seq"],
        ),
    )
    (j1 / "delivery_rev2" / "events.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(all_evs_m)
    )
    sc_m = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j1 / "delivery_rev2" / "scenarios.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    for row in sc_m:
        if row["cell_id"] == "cell-m0-w0-r1":
            row["shared_evidence_refs"] = ["ev-rev2-mut-01"]
    (j1 / "delivery_rev2" / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(sc_m)
    )
    m2_m = audit_common.load_strict_json_bytes(
        (j1 / "delivery_rev2" / "manifest.json").read_bytes()
    )
    assert isinstance(m2_m, dict)
    m2_m["batch_revision"] = 2
    m2_m["prior_manifest_sha256"] = v1_sha
    m2_m["revision_reason"] = "pre_cutoff_export_omission"
    m2_m["revision_evidence_refs"] = ["ev-rev2-mut-01"]
    m2_m["changed_cell_ids"] = ["cell-m0-w0-r1"]
    m2_m["exported_ts"] = "2026-12-19T10:07:00.000Z"
    for wm in m2_m["stream_watermarks"]:
        if wm["cell_id"] == "cell-m0-w0-r1":
            wm["last_seq"] = int(wm["last_seq"]) + 1
    (j1 / "delivery_rev2" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(m2_m) + b"\n"
    )
    c5_bridge_mutants._resign_outer_delivery(
        j1,
        delivery_name="delivery_rev2",
        reg_name="registration_rev2.json",
        recompute_run_digests=True,
    )
    (man_case / "revision_evidence").mkdir()
    (man_case / "revision_evidence" / "job-b01.json").write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "kind": "pre_cutoff_omission",
                "common_cause_checked": True,
                "common_cause_resolved": True,
                "fact_time": "2026-12-19T10:04:00.000Z",
                "discovery_time": "2026-12-19T10:06:30.000Z",
                "exported_ts": "2026-12-19T10:07:00.000Z",
                "revision_reason": "pre_cutoff_export_omission",
                "revision_evidence_refs": ["ev-rev2-mut-01"],
                "changed_cell_ids": ["cell-m0-w0-r1"],
                "root_cause_scope": "batch_local",
            }
        )
        + b"\n"
    )
    assert c5_bridge.main(["register", str(run_dir), str(man_case)]) == 0
    capsys.readouterr()
    assert (
        paired_ablation.main(
            [
                "--manifest",
                str(man_case / "plan.json"),
                "--deliveries",
                str(man_case / "register.json"),
                "--evidence",
                str(man_case / "proof.json"),
                "--judgments",
                str(man_case / "scores.json"),
                "--output-dir",
                str(man_case / "out"),
            ]
        )
        == 0
    )
    capsys.readouterr()

    def _tree_digests(root: Path) -> dict[str, str]:
        return {
            str(p.relative_to(root)): audit_common.sha256_file(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_run = _tree_digests(run_dir)
    before_man = _tree_digests(man_case)
    before_wit = _tree_digests(b_witness)

    rc_mut = c5_bridge.main(["mutate", str(run_dir), str(man_case)])
    mut_out = capsys.readouterr()
    assert rc_mut == 0, mut_out.err
    mut_doc = json.loads(mut_out.out)
    assert mut_doc["action"] == "mutate"
    expected_categories = {
        "structure",
        "identity",
        "ownership",
        "timing",
        "input_order",
        "evidence_conditions",
        "roles",
        "budgets",
        "revisions",
        "scoring",
    }
    assert set(mut_doc["categories_verified"]) == expected_categories
    assert mut_doc["mutants_passed"] == len(mut_doc["results"])
    assert mut_doc["mutants_passed"] >= 10
    for item in mut_doc["results"]:
        assert item["matched"] is True
        assert item["actual_code"] == item["expected_code"]
        assert item["actual_path"] == item["expected_path"]

    # Positive artifacts MUST remain completely untouched after mutate
    assert _tree_digests(run_dir) == before_run
    assert _tree_digests(man_case) == before_man
    assert _tree_digests(b_witness) == before_wit


def test_adversarial_review_fixes_manuscript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RED->GREEN regressions for BLOCKER-1/3, MAJOR-1..5, MINOR-1/4."""
    from scripts import paired_ablation

    # MAJOR-1: unset C5_TEST_TRUST or C5_TEST_TRUST inside MAN_CASE rejected
    r0, m0, w0 = tmp_path / "r0", tmp_path / "m0", tmp_path / "w0"
    r0.mkdir()
    m0.mkdir()
    w0.mkdir()
    monkeypatch.setenv("B_WITNESS", str(w0))
    monkeypatch.setenv("C5_TEST_PRODUCER_SHA", SYNTH_PRODUCER_SHA)
    monkeypatch.delenv("C5_TEST_TRUST", raising=False)
    assert c5_bridge.main(["prepare-full", str(r0), str(m0)]) == 2
    assert capsys.readouterr().err.strip() == "missing_env at C5_TEST_TRUST"

    monkeypatch.setenv("C5_TEST_TRUST", str(m0 / "trust.json"))
    assert c5_bridge.main(["prepare-full", str(r0), str(m0)]) == 2
    assert capsys.readouterr().err.strip() == "path_overlap at C5_TEST_TRUST"

    # External out-of-band trust directory outside BOTH RUN_DIR & MAN_CASE
    tdir = tmp_path / "trust_ext"
    tdir.mkdir()
    tfile = tdir / "trust.json"
    monkeypatch.setenv("C5_TEST_TRUST", str(tfile))
    rc_p = c5_bridge.main(["prepare-full", str(r0), str(m0)])
    out_p = capsys.readouterr()
    assert rc_p == 0, out_p.err
    prep_doc = json.loads(out_p.out)

    # MAJOR-1: C5_TEST_TRUST has ONLY bot locks; M control lock stays in MAN
    t_bundle = json.loads(tfile.read_text("utf-8"))
    assert {lk["executor_repo"] for lk in t_bundle["locks"]} == {"bot"}
    assert (m0 / "m_control_trust.json").is_file()
    assert not (m0 / "trust.json").exists()

    # MINOR-1: no host absolute paths in prepare-full stdout
    assert not str(prep_doc["trust_file"]).startswith("/")
    assert str(tmp_path) not in out_p.out

    # MAJOR-2: explicit offline CLI seams in COVERAGE_GAPS
    gaps = set(prep_doc["coverage_gaps"])
    for seam in (
        "real_agent_graph_dispatch_offline_double",
        "relay_gateway_controlled_double_cli_wiring",
        "multi_turn_dialogue_script_playback_cli_wiring",
        "pause_handover_resume_recovery_cli_wiring",
    ):
        assert seam in gaps

    # Emit Bot deliveries + approved rev2 with real correction_note
    from tests import c5_bridge_mutants

    for jdir in sorted((r0 / "jobs").iterdir()):
        _simulate_official_bot_delivery(
            jdir, w0 / jdir.name, producer_commit=SYNTH_PRODUCER_SHA
        )
    j1 = r0 / "jobs" / "job-b01"
    shutil.copytree(j1 / "delivery", j1 / "delivery_rev2")
    shutil.copy2(j1 / "registration.json", j1 / "registration_rev2.json")
    v1_raw_sha = audit_common.sha256_file(j1 / "delivery" / "manifest.json")
    evs_v1 = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j1 / "delivery_rev2" / "events.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    c0_evs = [e for e in evs_v1 if e["cell_id"] == "cell-m0-w0-r1"]
    note_ev = {
        **c0_evs[-1],
        "seq": int(c0_evs[-1]["seq"]) + 1,
        "event_id": "ev-corr-note-b3",
        "event_type": "correction_note",
        "event_ts": "2026-12-19T10:04:00.000Z",
        "recorded_ts": "2026-12-19T10:06:30.000Z",
        "subject_kind": "run",
        "subject_id": c0_evs[-1]["run_id"],
        "dispatch_id": None,
        "reason_code": "pre_cutoff_export_omission",
        "evidence_ref": "ev-rev2-b3-01",
        "causal_refs": [c0_evs[-1]["event_id"]],
    }
    all_evs = sorted(
        [*evs_v1, note_ev],
        key=lambda r: (
            r["cell_id"],
            r["producer_id"],
            r["stream_id"],
            r["seq"],
        ),
    )
    (j1 / "delivery_rev2" / "events.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(all_evs)
    )
    sc_rows = [
        audit_common.load_strict_json_bytes(ln)
        for ln in (j1 / "delivery_rev2" / "scenarios.jsonl")
        .read_bytes()[:-1]
        .split(b"\n")
    ]
    for row in sc_rows:
        if row["cell_id"] == "cell-m0-w0-r1":
            row["shared_evidence_refs"] = ["ev-rev2-b3-01"]
    (j1 / "delivery_rev2" / "scenarios.jsonl").write_bytes(
        c5_digests.canonical_jsonl_bytes(sc_rows)
    )
    m2 = audit_common.load_strict_json_bytes(
        (j1 / "delivery_rev2" / "manifest.json").read_bytes()
    )
    assert isinstance(m2, dict)
    m2["batch_revision"] = 2
    m2["prior_manifest_sha256"] = v1_raw_sha
    m2["revision_reason"] = "pre_cutoff_export_omission"
    m2["revision_evidence_refs"] = ["ev-rev2-b3-01"]
    m2["changed_cell_ids"] = ["cell-m0-w0-r1"]
    m2["exported_ts"] = "2026-12-19T10:07:00.000Z"
    for wm in m2["stream_watermarks"]:
        if wm["cell_id"] == "cell-m0-w0-r1":
            wm["last_seq"] = int(wm["last_seq"]) + 1
    (j1 / "delivery_rev2" / "manifest.json").write_bytes(
        audit_common.canonical_json_bytes(m2) + b"\n"
    )
    c5_bridge_mutants._resign_outer_delivery(
        j1,
        delivery_name="delivery_rev2",
        reg_name="registration_rev2.json",
        recompute_run_digests=True,
    )

    # MAJOR-3: missing external revision evidence MUST fail closed
    rc_no_ev = c5_bridge.main(["register", str(r0), str(m0)])
    err_no_ev = capsys.readouterr().err
    assert rc_no_ev == 2
    assert "missing_revision_evidence" in err_no_ev

    # Supply valid external revision evidence in MAN_CASE/revision_evidence/
    rev_ev_dir = m0 / "revision_evidence"
    rev_ev_dir.mkdir()
    (rev_ev_dir / "job-b01.json").write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "kind": "pre_cutoff_omission",
                "common_cause_checked": True,
                "common_cause_resolved": True,
                "fact_time": "2026-12-19T10:04:00.000Z",
                "discovery_time": "2026-12-19T10:06:30.000Z",
                "exported_ts": "2026-12-19T10:07:00.000Z",
                "revision_reason": "pre_cutoff_export_omission",
                "revision_evidence_refs": ["ev-rev2-b3-01"],
                "changed_cell_ids": ["cell-m0-w0-r1"],
                "root_cause_scope": "batch_local",
            }
        )
        + b"\n"
    )

    rc_reg = c5_bridge.main(["register", str(r0), str(m0)])
    out_reg = capsys.readouterr()
    assert rc_reg == 0, out_reg.err
    # MINOR-1: intake_receipts.json contains zero host absolute paths
    receipts_txt = (m0 / "intake_receipts.json").read_text("utf-8")
    assert str(tmp_path) not in receipts_txt
    assert '"source_dir": "/' not in receipts_txt

    assert (
        paired_ablation.main(
            [
                "--manifest",
                str(m0 / "plan.json"),
                "--deliveries",
                str(m0 / "register.json"),
                "--evidence",
                str(m0 / "proof.json"),
                "--judgments",
                str(m0 / "scores.json"),
                "--output-dir",
                str(m0 / "out"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    rc_chk = c5_bridge.main(["check-full", str(r0), str(m0)])
    out_chk = capsys.readouterr()
    assert rc_chk == 0, out_chk.err

    # BLOCKER-3: mutate MUST succeed when RUN_DIR ALREADY has delivery_rev2
    rc_mut = c5_bridge.main(["mutate", str(r0), str(m0)])
    out_mut = capsys.readouterr()
    assert rc_mut == 0, out_mut.err
    mut_doc = json.loads(out_mut.out)
    assert mut_doc["mutants_passed"] == 10
    by_cat = {r["category"]: r for r in mut_doc["results"]}
    # MAJOR-5: m06 and m07 hit real semantic checks, not crude file deletion
    assert by_cat["evidence_conditions"]["expected_code"] != "missing_evidence"
    assert (
        by_cat["roles"]["expected_path"] != "runs[0].requested_config"
    )

    # MAJOR-4: tampered m_witness/streams.json rejected by register
    m_tamper_w = tmp_path / "m_tamper_w"
    shutil.copytree(m0, m_tamper_w)
    (m_tamper_w / "m_witness" / "streams.json").write_bytes(b"[]\n")
    rc_mw = c5_bridge.main(["register", str(r0), str(m_tamper_w)])
    assert rc_mw == 2
    assert "witness_digest_mismatch" in capsys.readouterr().err

    # MAJOR-4: canary leaked in out/coverage.json rejected by check-full
    m_tamper_c = tmp_path / "m_tamper_c"
    shutil.copytree(m0, m_tamper_c)
    cov_p = m_tamper_c / "out" / "coverage.json"
    cov_p.write_bytes(cov_p.read_bytes() + b"\n/* PROMPT_CANARY */\n")
    rc_cc = c5_bridge.main(["check-full", str(r0), str(m_tamper_c)])
    assert rc_cc == 2
    assert "private_leak_detected" in capsys.readouterr().err

    # BLOCKER-1: unverified cell_attestation in B_WITNESS fails closed
    w_unver = tmp_path / "w_unver"
    m_unver = tmp_path / "m_unver"
    shutil.copytree(w0, w_unver)
    shutil.copytree(m0, m_unver)
    att_p = w_unver / "job-b01" / "attestations.json"
    att_o = json.loads(att_p.read_text("utf-8"))
    att_o["cell_attestations"][0]["verified"] = False
    att_o["cell_attestations"][0]["reasons"] = ["observer_fault"]
    att_p.write_bytes(audit_common.canonical_json_bytes(att_o) + b"\n")
    monkeypatch.setenv("B_WITNESS", str(w_unver))
    rc_uv = c5_bridge.main(["register", str(r0), str(m_unver)])
    assert rc_uv == 2
    assert "witness_audit_failed" in capsys.readouterr().err

    # BLOCKER-1: malformed JSON in B_WITNESS/streams.json wraps cleanly
    w_badj = tmp_path / "w_badj"
    m_badj = tmp_path / "m_badj"
    shutil.copytree(w0, w_badj)
    shutil.copytree(m0, m_badj)
    (w_badj / "job-b01" / "streams.json").write_bytes(b"{not-json")
    monkeypatch.setenv("B_WITNESS", str(w_badj))
    rc_bj = c5_bridge.main(["register", str(r0), str(m_badj)])
    assert rc_bj == 2
    assert "invalid_json at witness.streams.json" in capsys.readouterr().err

    # MAJOR-4: m_control_trust mismatch rejected by register
    m_badt = tmp_path / "m_badt"
    shutil.copytree(m0, m_badt)
    mt_p = m_badt / "m_control_trust.json"
    mt_o = json.loads(mt_p.read_text("utf-8"))
    mt_o["locks"][0]["producer_sha"] = "f" * 40
    mt_p.write_bytes(audit_common.canonical_json_bytes(mt_o) + b"\n")
    monkeypatch.setenv("B_WITNESS", str(w0))
    rc_mt = c5_bridge.main(["register", str(r0), str(m_badt)])
    assert rc_mt == 2
    assert "producer_commit_mismatch" in capsys.readouterr().err
