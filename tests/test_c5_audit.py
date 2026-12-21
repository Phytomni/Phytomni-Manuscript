"""Independent tests for C5 Task 22: per-stream audit & admission gating."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
import shutil
import socket
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_control
from scripts import c5_data
from scripts import c5_digests
from scripts import c5_reader


PACK_DIR = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64
SHA_1 = "1" * 64
SHA_2 = "2" * 64
SHA_3 = "3" * 64
SHA_4 = "4" * 64
SHA_5 = "5" * 64
SHA_6 = "6" * 64
COMMIT_1 = "1" * 40


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("Unexpected real network socket access"),
    )


# ---------------------------------------------------------------------------
# Deterministic synthetic Bot Pack & Witness builders
# ---------------------------------------------------------------------------


def _rerank_na() -> dict[str, Any]:
    return {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
    }


def _gen_params(
    *, missing_reasons: list[str] | None = None
) -> dict[str, Any]:
    return {
        "temperature": 0.0,
        "top_p": 1.0,
        "frequency_penalty": None,
        "presence_penalty": None,
        "n": 1,
        "max_tokens": 256,
        "reasoning_effort": None,
        "response_format_type": "text",
        "missing_evidence_reasons": list(missing_reasons or []),
    }


def _usage(
    *,
    charged: int = 0,
    pending: int = 0,
    model_calls: int = 0,
    has_unknown: bool = False,
) -> dict[str, Any]:
    return {
        "tool_attempts_charged": charged,
        "tool_attempts_pending": pending,
        "model_calls": model_calls,
        "prompt_tokens": 100 if model_calls else None,
        "completion_tokens": 50 if model_calls else None,
        "cost_usd": 0.01 * model_calls if model_calls else 0.0,
        "duration_ms": 100,
        "has_unknown_usage": has_unknown,
    }


def _budget_policy(
    *, turn_cap: int = 2, scenario_cap: int = 3, max_turns: int = 2
) -> dict[str, Any]:
    return {
        "turn_tool_cap": turn_cap,
        "scenario_tool_cap": scenario_cap,
        "max_turns": max_turns,
        "unit": "actual_outbound_attempt",
    }


def _make_attempt(
    *,
    experiment_id: str = "exp-audit-01",
    cell_id: str = "cell-01",
    turn_id: str = "turn-01",
    turn_seq: int = 1,
    run_id: str = "run-01",
    business_attempt_no: int = 1,
    stage_id: str = "stage-01",
    stage_order: int = 0,
    stage_entry_seq: int = 1,
    work_unit_id: str = "unit-01",
    unit_index: int = 0,
    role_key: str = "tool_runner",
    call_id: str = "call-01",
    attempt_no: int = 1,
    dispatch_id: str = "disp-01",
    parent_call_id: str | None = None,
    call_category: str = "tool",
    counts_against_tool_budget: bool | None = None,
    dispatch_confirmation: str = "confirmed_sent",
    outcome: str = "succeeded",
    request_digest: str | None = SHA_1,
    response_digest: str | None = SHA_2,
    bound_model: str | None = None,
    requested_model: str | None = None,
    reported_model: str | None = None,
    deployment_verified_version: str | None = None,
    deployment_evidence_digest: str | None = None,
    model_fallback_reason: str | None = None,
    seed_sent: int | None = None,
    seed_verification: str = "not_applicable",
    retrieval_mode: str = "none",
    retrieval_scope_digest: str | None = None,
    internal_rerank: dict[str, Any] | None = None,
    external_rerank: dict[str, Any] | None = None,
    service_version: str | None = None,
    data_snapshot_version: str | None = None,
    generation_params: dict[str, Any] | None = None,
    started_ts: str = "2026-12-20T10:00:00.000Z",
    finished_ts: str | None = "2026-12-20T10:00:01.000Z",
    error_code: str | None = None,
    missing_evidence_reasons: list[str] | None = None,
    usage_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if counts_against_tool_budget is None:
        counts_against_tool_budget = call_category not in {
            "model",
            "relay_gateway",
        }
    if usage_override is None:
        is_model = call_category == "model"
        is_charged = (
            counts_against_tool_budget
            and dispatch_confirmation == "confirmed_sent"
        )
        is_pending = counts_against_tool_budget and dispatch_confirmation in {
            "reserved_unconfirmed",
            "send_unknown",
        }
        usage = _usage(
            charged=1 if is_charged else 0,
            pending=1 if is_pending else 0,
            model_calls=1 if is_model else 0,
        )
    else:
        usage = usage_override

    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "cell_id": cell_id,
        "turn_id": turn_id,
        "turn_seq": turn_seq,
        "run_id": run_id,
        "business_attempt_no": business_attempt_no,
        "stage_id": stage_id,
        "stage_order": stage_order,
        "stage_entry_seq": stage_entry_seq,
        "work_unit_id": work_unit_id,
        "unit_index": unit_index,
        "role_key": role_key,
        "call_id": call_id,
        "attempt_no": attempt_no,
        "dispatch_id": dispatch_id,
        "parent_call_id": parent_call_id,
        "call_category": call_category,
        "counts_against_tool_budget": counts_against_tool_budget,
        "dispatch_confirmation": dispatch_confirmation,
        "request_digest": request_digest,
        "response_digest": response_digest,
        "requested_model": requested_model,
        "bound_model": bound_model,
        "reported_model": reported_model,
        "deployment_verified_version": deployment_verified_version,
        "deployment_evidence_digest": deployment_evidence_digest,
        "model_fallback_reason": model_fallback_reason,
        "seed_sent": seed_sent,
        "seed_verification": seed_verification,
        "retrieval_mode": retrieval_mode,
        "retrieval_scope_digest": retrieval_scope_digest,
        "internal_rerank": internal_rerank or _rerank_na(),
        "external_rerank": external_rerank or _rerank_na(),
        "service_version": service_version,
        "data_snapshot_version": data_snapshot_version,
        "generation_params": generation_params,
        "policy_deviation_codes": [],
        "usage": usage,
        "started_ts": started_ts,
        "finished_ts": finished_ts,
        "outcome": outcome,
        "error_code": error_code,
        "missing_evidence_reasons": list(missing_evidence_reasons or []),
    }


def _make_event(
    *,
    experiment_id: str = "exp-audit-01",
    cell_id: str = "cell-01",
    subject_kind: str = "attempt",
    subject_id: str = "disp-01",
    run_id: str | None = "run-01",
    role_key: str | None = "tool_runner",
    producer_id: str = "bot-worker-1",
    stream_id: str = "stream-01",
    seq: int = 1,
    event_id: str = "evt-01",
    event_ts: str = "2026-12-20T10:00:00.500Z",
    recorded_ts: str | None = "2026-12-20T10:00:00.600Z",
    causal_refs: list[str] | None = None,
    event_type: str = "dispatch_confirmed",
    reason_code: str | None = None,
    dispatch_id: str | None = "disp-01",
    supplement_seq: int | None = None,
    updated_input_digest: str | None = None,
    cache_source_scope: str | None = None,
    count_delta: int | None = None,
    evidence_ref: str | None = "wit-audit-01",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "cell_id": cell_id,
        "subject_kind": subject_kind,
        "subject_id": subject_id,
        "run_id": run_id,
        "role_key": role_key,
        "producer_id": producer_id,
        "stream_id": stream_id,
        "seq": seq,
        "event_id": event_id,
        "event_ts": event_ts,
        "recorded_ts": recorded_ts,
        "causal_refs": list(causal_refs or []),
        "event_type": event_type,
        "reason_code": reason_code,
        "dispatch_id": dispatch_id,
        "supplement_seq": supplement_seq,
        "updated_input_digest": updated_input_digest,
        "cache_source_scope": cache_source_scope,
        "count_delta": count_delta,
        "evidence_ref": evidence_ref,
    }


def _seal_bot_pack(
    *,
    scenarios: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    stages: list[dict[str, Any]],
    work_units: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
    events: list[dict[str, Any]],
    stream_watermarks: list[dict[str, Any]],
    witness_ref: str = "wit-audit-01",
    witness_manifest_sha256: str = SHA_E,
    experiment_id: str = "exp-audit-01",
    batch_id: str = "batch-01",
    observation_id: str = "obs-01",
    cutoff_ts: str = "2026-12-20T10:05:00.000Z",
    exported_ts: str = "2026-12-20T10:06:00.000Z",
    manifest_overrides: dict[str, Any] | None = None,
) -> c5_reader.Pack:
    """Sort tables, compute run digests & file hashes, return valid Pack."""
    scenarios = sorted(scenarios, key=c5_digests.scenario_sort_key)
    turns = sorted(turns, key=c5_digests.turn_sort_key)
    runs = sorted(runs, key=c5_digests.run_sort_key)
    stages = sorted(stages, key=c5_digests.stage_sort_key)
    work_units = sorted(work_units, key=c5_digests.work_unit_sort_key)
    attempts = sorted(attempts, key=c5_digests.attempt_sort_key)
    events = sorted(events, key=c5_digests.event_sort_key)

    children_by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for coll in (stages, work_units, attempts):
        for row in coll:
            children_by_run.setdefault(
                (row["cell_id"], row["run_id"]), []
            ).append(row)
    for ev in events:
        if ev["run_id"] is not None:
            children_by_run.setdefault(
                (ev["cell_id"], ev["run_id"]), []
            ).append(ev)

    for run in runs:
        owned = children_by_run.get((run["cell_id"], run["run_id"]), [])
        run["effective_config_digest"] = c5_digests.effective_config_digest(
            run, owned
        )
        run["run_receipt_digest"] = c5_digests.run_receipt_digest(run, owned)

    tables = {
        "scenarios.jsonl": scenarios,
        "turns.jsonl": turns,
        "runs.jsonl": runs,
        "stages.jsonl": stages,
        "work_units.jsonl": work_units,
        "attempts.jsonl": attempts,
        "events.jsonl": events,
    }
    file_entries: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw = c5_digests.canonical_jsonl_bytes(tables[fname])
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[fname]),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    wm_sorted = sorted(
        stream_watermarks,
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"]),
    )
    cell_ids = [sc["cell_id"] for sc in scenarios]
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": SHA_A,
        "producer_commit": COMMIT_1,
        "experiment_id": experiment_id,
        "executor_repo": "bot",
        "plan_digest": SHA_B,
        "projection_digest": SHA_C,
        "observation_id": observation_id,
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
        "witness_manifest_sha256": witness_manifest_sha256,
        "stream_watermarks": wm_sorted,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            cell_ids
        ),
        "assigned_cell_count": len(cell_ids),
        "files": file_entries,
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    pack = c5_reader.Pack(
        manifest=c5_reader._freeze(manifest),
        scenarios=tuple(c5_reader._freeze(r) for r in scenarios),
        turns=tuple(c5_reader._freeze(r) for r in turns),
        runs=tuple(c5_reader._freeze(r) for r in runs),
        stages=tuple(c5_reader._freeze(r) for r in stages),
        work_units=tuple(c5_reader._freeze(r) for r in work_units),
        attempts=tuple(c5_reader._freeze(r) for r in attempts),
        events=tuple(c5_reader._freeze(r) for r in events),
        raw_manifest_sha256=audit_common.sha256_bytes(manifest_bytes),
    )
    return pack


def _build_single_cell_scenario(
    *,
    cell_id: str = "cell-01",
    experiment_id: str = "exp-audit-01",
    observation_mode: str = "observed",
    randomness_protocol: str = "seed_controlled",
    seed_requested: int | None = 42,
    attempts: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    stream_watermarks: list[dict[str, Any]] | None = None,
    turn_cap: int = 2,
    scenario_cap: int = 3,
    max_turns: int = 2,
    extra_turns: list[dict[str, Any]] | None = None,
    extra_runs: list[dict[str, Any]] | None = None,
    extra_stages: list[dict[str, Any]] | None = None,
    extra_units: list[dict[str, Any]] | None = None,
    run_status: str = "succeeded",
    progress_state: str = "terminal",
    terminal_status: str | None = "succeeded",
    stop_or_unrun_reason: str | None = None,
    budget_violation: bool = False,
    evidence_mode: str = "fixed_evidence",
    cache_policy: str | None = "isolated-v1",
    cache_identity: str | None = "cache-cell-01",
    dedup_policy: str | None = "isolated-v1",
    dedup_identity: str | None = "dedup-cell-01",
    selected_output_status: str = "unit_output",
    run_missing_reasons: list[str] | None = None,
    run_non_attr_reasons: list[str] | None = None,
    witness_manifest_sha256: str = SHA_E,
    cutoff_ts: str = "2026-12-20T10:05:00.000Z",
    batch_id: str = "batch-01",
    output_digest: str | None = SHA_4,
    output_revision: int | None = 1,
    output_ref: str | None = "out-run-01",
    material_digest: str | None = SHA_3,
    checkpoint_ref: str | None = "ckpt-01",
) -> c5_reader.Pack:
    bp = _budget_policy(
        turn_cap=turn_cap, scenario_cap=scenario_cap, max_turns=max_turns
    )
    if progress_state == "not_run":
        sc = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "cell_id": cell_id,
            "scenario_id": f"sc-{cell_id}",
            "question_id": "q-001",
            "replicate_id": "rep-1",
            "arm_id": "arm-a",
            "input_source_stratum": "none",
            "execution_mode": "controlled_experiment",
            "entry_mode": "direct_agent",
            "initial_goal_id": f"goal-{cell_id}",
            "initial_goal_digest": SHA_1,
            "script_digest": None,
            "budget_policy": bp,
            "progress_state": "not_run",
            "terminal_status": None,
            "stop_or_unrun_reason": stop_or_unrun_reason or "unscheduled",
            "usage": _usage(charged=0, pending=0, model_calls=0),
            "budget_violation": False,
            "shared_evidence_refs": [],
        }
        wms = (
            stream_watermarks
            if stream_watermarks is not None
            else [
                {
                    "cell_id": cell_id,
                    "producer_id": "bot-worker-1",
                    "stream_id": "stream-01",
                    "last_seq": 0,
                }
            ]
        )
        return _seal_bot_pack(
            scenarios=[sc],
            turns=[],
            runs=[],
            stages=[],
            work_units=[],
            attempts=[],
            events=[],
            stream_watermarks=wms,
            witness_manifest_sha256=witness_manifest_sha256,
            experiment_id=experiment_id,
            batch_id=batch_id,
            cutoff_ts=cutoff_ts,
        )

    if attempts is None:
        attempts = [
            _make_attempt(
                experiment_id=experiment_id,
                cell_id=cell_id,
                role_key="generator",
                call_id="call-model-1",
                attempt_no=1,
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=seed_requested,
                seed_verification=(
                    "verified"
                    if randomness_protocol == "seed_controlled"
                    else "not_applicable"
                ),
                generation_params=_gen_params(),
            ),
            _make_attempt(
                experiment_id=experiment_id,
                cell_id=cell_id,
                role_key="tool_runner",
                call_id="call-tool-1",
                attempt_no=1,
                dispatch_id="disp-tool-1",
                call_category="tool",
                counts_against_tool_budget=True,
                request_digest=SHA_1,
                response_digest=SHA_2,
            ),
        ]

    if events is None:
        ev_list: list[dict[str, Any]] = []
        seq_no = 1
        for att in attempts:
            if att["counts_against_tool_budget"]:
                ev_type = (
                    "dispatch_confirmed"
                    if att["dispatch_confirmation"] == "confirmed_sent"
                    else "budget_reserved"
                )
                ev_list.append(
                    _make_event(
                        experiment_id=experiment_id,
                        cell_id=cell_id,
                        subject_kind="attempt",
                        subject_id=att["dispatch_id"],
                        run_id=att["run_id"],
                        role_key=att["role_key"],
                        producer_id="bot-worker-1",
                        stream_id="stream-01",
                        seq=seq_no,
                        event_id=f"evt-{seq_no:02d}",
                        event_type=ev_type,
                        dispatch_id=att["dispatch_id"],
                    )
                )
                seq_no += 1
        events = ev_list

    if stream_watermarks is None:
        by_stream: dict[tuple[str, str, str], int] = {}
        for ev in events:
            k = (ev["cell_id"], ev["producer_id"], ev["stream_id"])
            by_stream[k] = max(by_stream.get(k, 0), ev["seq"])
        if not by_stream:
            by_stream[(cell_id, "bot-worker-1", "stream-01")] = 0
        stream_watermarks = [
            {
                "cell_id": k[0],
                "producer_id": k[1],
                "stream_id": k[2],
                "last_seq": v,
            }
            for k, v in sorted(by_stream.items())
        ]

    total_charged = sum(a["usage"]["tool_attempts_charged"] for a in attempts)
    total_pending = sum(a["usage"]["tool_attempts_pending"] for a in attempts)
    total_models = sum(a["usage"]["model_calls"] for a in attempts)

    t1_atts = [a for a in attempts if a["turn_seq"] == 1]
    t1_charged = sum(a["usage"]["tool_attempts_charged"] for a in t1_atts)
    t1_pending = sum(a["usage"]["tool_attempts_pending"] for a in t1_atts)
    t1_models = sum(a["usage"]["model_calls"] for a in t1_atts)

    prompt_tpls = [{"template_id": "tpl-main-v1", "sha256": SHA_6}]
    prompt_dig = c5_digests.prompt_templates_digest(prompt_tpls)

    sc = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "cell_id": cell_id,
        "scenario_id": f"sc-{cell_id}",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "none",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": f"goal-{cell_id}",
        "initial_goal_digest": SHA_1,
        "script_digest": None,
        "budget_policy": bp,
        "progress_state": progress_state,
        "terminal_status": terminal_status,
        "stop_or_unrun_reason": stop_or_unrun_reason,
        "usage": _usage(
            charged=total_charged,
            pending=total_pending,
            model_calls=total_models,
        ),
        "budget_violation": budget_violation,
        "shared_evidence_refs": [],
    }
    turns = [
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "cell_id": cell_id,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "prior_turn_id": None,
            "goal_id": f"goal-{cell_id}",
            "prior_goal_id": None,
            "script_node_id": None,
            "history_digest": c5_digests.context_digest([]),
            "input_digest": SHA_1,
            "supplement_count": 0,
            "latest_input_digest": SHA_1,
            "entry_mode": "direct_agent",
            "candidate_set_digest": None,
            "candidate_count": None,
            "c8_intent_ref": None,
            "selected_agent": "chat",
            "params_valid": True,
            "dispatched": True,
            "no_run_reason": None,
            "turn_budget_cap": turn_cap,
            "turn_usage": _usage(
                charged=t1_charged,
                pending=t1_pending,
                model_calls=t1_models,
            ),
            "delivered_run_id": "run-01",
            "delivered_output_revision": output_revision,
            "delivered_output_digest": output_digest,
        }
    ]
    if extra_turns:
        turns.extend(extra_turns)

    r1_atts = [a for a in attempts if a["run_id"] == "run-01"]
    runs = [
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "cell_id": cell_id,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": "run-01",
            "run_role": "primary",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "bot_run_id": "bot-run-01",
            "origin": "standalone",
            "submission_id": None,
            "requested_config": "cfg-a",
            "workflow_profile": "wf-chat-v1",
            "workflow_version": "wf-1.0",
            "evidence_mode": evidence_mode,
            "budget_policy": bp,
            "randomness_protocol": randomness_protocol,
            "seed_requested": seed_requested,
            "observation_mode": observation_mode,
            "progress_state": progress_state,
            "run_status": run_status,
            "output_ref": output_ref,
            "output_revision": output_revision,
            "output_digest": output_digest,
            "usage": _usage(
                charged=sum(
                    a["usage"]["tool_attempts_charged"] for a in r1_atts
                ),
                pending=sum(
                    a["usage"]["tool_attempts_pending"] for a in r1_atts
                ),
                model_calls=sum(a["usage"]["model_calls"] for a in r1_atts),
            ),
            "missing_evidence_reasons": list(run_missing_reasons or []),
            "non_attributable_reasons": list(run_non_attr_reasons or []),
            "input_digest": SHA_1,
            "effective_config_digest": SHA_A,
            "run_receipt_digest": SHA_B,
        }
    ]
    if extra_runs:
        runs.extend(extra_runs)

    stages = [
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "cell_id": cell_id,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": "run-01",
            "business_attempt_no": 1,
            "stage_id": "stage-01",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "stage_key": "generate",
            "upstream_input_source": "initial_turn",
            "upstream_section_digest": SHA_1,
            "stage_input_digest": SHA_1,
            "stage_output_digest": output_digest,
            "evidence_digest": SHA_3,
            "evidence_access_digest": SHA_3,
            "prompt_templates": prompt_tpls,
            "prompt_digest": prompt_dig,
            "tool_permissions": ["tool_a"],
            "network_access": "none",
            "network_allowlist_digest": None,
            "retry_policy": {"max_attempts": 2, "backoff": "fixed-100ms"},
            "cache_policy": cache_policy,
            "dedup_policy": dedup_policy,
            "cache_identity": cache_identity,
            "dedup_identity": dedup_identity,
            "retrieval_policy": None,
            "internal_rerank_policy": None,
            "external_rerank_policy": None,
            "non_target_service_config_digest": None,
            "expected_unit_ids": ["unit-01"],
            "expected_units_ref": None,
            "stage_status": (
                "succeeded" if run_status == "succeeded" else run_status
            ),
            "aggregation_status": "complete",
            "missing_evidence_reasons": [],
        }
    ]
    if extra_stages:
        stages.extend(extra_stages)

    work_units = [
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "cell_id": cell_id,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": "run-01",
            "business_attempt_no": 1,
            "stage_id": "stage-01",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": "unit-01",
            "unit_index": 0,
            "unit_status": (
                "succeeded" if run_status == "succeeded" else run_status
            ),
            "selected_output_status": selected_output_status,
            "substitution_source_unit_id": None,
            "substitution_reason": None,
            "material_digest": material_digest,
            "material_ref": "mat-unit-01" if material_digest else None,
            "checkpoint_ref": checkpoint_ref,
            "missing_evidence_reasons": [],
        }
    ]
    if extra_units:
        work_units.extend(extra_units)

    return _seal_bot_pack(
        scenarios=[sc],
        turns=turns,
        runs=runs,
        stages=stages,
        work_units=work_units,
        attempts=attempts,
        events=events,
        stream_watermarks=stream_watermarks,
        witness_manifest_sha256=witness_manifest_sha256,
        experiment_id=experiment_id,
        batch_id=batch_id,
        cutoff_ts=cutoff_ts,
    )


def _witness_from_pack(
    pack: c5_reader.Pack,
    *,
    custodian_id: str | None = "custodian-egress-01",
    source_origin: str | None = "independent_egress_custodian",
    include_source_origin: bool = True,
    sends_override: list[dict[str, Any]] | None = None,
    stream_directory_override: list[dict[str, Any]] | None = None,
    observed_dispatches_override: list[str] | None = None,
    zero_call_cells: list[str] | None = None,
    boundary_clear: bool = True,
    boundary_status: str = "closed",
    external_dispatches: list[dict[str, Any]] | None = None,
    cutoff_ts: str | None = None,
    self_signed: bool | None = None,
    derived_from_exporter: bool | None = None,
) -> dict[str, Any]:
    m = pack.manifest
    stream_dir = (
        list(stream_directory_override)
        if stream_directory_override is not None
        else [dict(w) for w in m["stream_watermarks"]]
    )
    if sends_override is not None:
        sends = list(sends_override)
    else:
        sends = []
        for att in pack.attempts:
            sends.append(
                {
                    "schema_version": 1,
                    "experiment_id": att["experiment_id"],
                    "executor_repo": "bot",
                    "batch_id": m["batch_id"],
                    "cell_id": att["cell_id"],
                    "run_id": att["run_id"],
                    "turn_id": att["turn_id"],
                    "turn_seq": att["turn_seq"],
                    "call_id": att["call_id"],
                    "attempt_no": att["attempt_no"],
                    "dispatch_id": att["dispatch_id"],
                    "parent_call_id": att["parent_call_id"],
                    "call_category": att["call_category"],
                    "counts_against_tool_budget": att[
                        "counts_against_tool_budget"
                    ],
                    "dispatch_confirmation": att["dispatch_confirmation"],
                    "outcome": att["outcome"],
                    "request_digest": att["request_digest"],
                    "response_digest": att["response_digest"],
                    "producer_id": (
                        stream_dir[0]["producer_id"]
                        if stream_dir
                        else "bot-worker-1"
                    ),
                    "stream_id": (
                        stream_dir[0]["stream_id"]
                        if stream_dir
                        else "stream-01"
                    ),
                    "observer_point": "egress_gateway",
                    "ts": att["started_ts"],
                }
            )
    if observed_dispatches_override is not None:
        obs_disps = list(observed_dispatches_override)
    else:
        obs_disps = sorted({s["dispatch_id"] for s in sends})

    if zero_call_cells is None:
        tool_cells = {
            s["cell_id"]
            for s in sends
            if s.get("counts_against_tool_budget", True)
        }
        zero_call_cells = sorted(
            sc["cell_id"]
            for sc in pack.scenarios
            if sc["cell_id"] not in tool_cells
        )

    wit: dict[str, Any] = {
        "schema_version": 1,
        "witness_kind": "bot_egress_witness",
        "experiment_id": m["experiment_id"],
        "executor_repo": "bot",
        "batch_id": m["batch_id"],
        "observation_id": m["observation_id"],
        "witness_ref": m["witness_ref"],
        "cutoff_ts": cutoff_ts or m["cutoff_ts"],
        "boundary_clear": boundary_clear,
        "boundary_status": boundary_status,
        "stream_directory": stream_dir,
        "observed_dispatches": obs_disps,
        "sends": sends,
        "zero_call_cells": list(zero_call_cells),
    }
    if custodian_id is not None:
        wit["custodian_id"] = custodian_id
    if include_source_origin:
        wit["source_origin"] = source_origin
    if external_dispatches is not None:
        wit["external_dispatches"] = list(external_dispatches)
    if self_signed is not None:
        wit["self_signed"] = self_signed
    if derived_from_exporter is not None:
        wit["derived_from_exporter"] = derived_from_exporter
    wit["witness_manifest_sha256"] = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(wit) + b"\n"
    )
    return wit


def _bind_real_witness(
    pack: c5_reader.Pack,
    wit: dict[str, Any],
) -> tuple[c5_reader.Pack, dict[str, Any]]:
    """Compute real canonical witness SHA-256 and reseal pack manifest."""
    body = {
        k: v for k, v in wit.items() if k != "witness_manifest_sha256"
    }
    real_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(body) + b"\n"
    )
    bound_wit = dict(body, witness_manifest_sha256=real_sha)
    m_plain = c5_audit._thaw(pack.manifest, "manifest")
    m_plain["witness_manifest_sha256"] = real_sha
    m_bytes = audit_common.canonical_json_bytes(m_plain) + b"\n"
    bound_pack = c5_reader.Pack(
        manifest=c5_reader._freeze(m_plain),
        scenarios=pack.scenarios,
        turns=pack.turns,
        runs=pack.runs,
        stages=pack.stages,
        work_units=pack.work_units,
        attempts=pack.attempts,
        events=pack.events,
        raw_manifest_sha256=audit_common.sha256_bytes(m_bytes),
    )
    return bound_pack, bound_wit


def _bound_witness(
    pack: c5_reader.Pack, **wit_kwargs: Any
) -> tuple[c5_reader.Pack, dict[str, Any]]:
    """Build witness from pack and hash-lock pack manifest to witness."""
    return _bind_real_witness(pack, _witness_from_pack(pack, **wit_kwargs))


def _make_attestation(
    *,
    attestation_id: str = "att-01",
    custodian_id: str = "custodian-verify-01",
    source_origin: str | None = "authorized_custodian",
    include_source_origin: bool = True,
    custodian_authorized: bool = True,
    revoked: bool = False,
    issued_ts: str = "2026-12-20T10:01:00.000Z",
    expires_ts: str = "2026-12-21T10:00:00.000Z",
    experiment_id: str = "exp-audit-01",
    executor_repo: str = "bot",
    batch_id: str | None = "batch-01",
    cell_id: str = "cell-01",
    run_id: str | None = "run-01",
    subject_kind: str = "run",
    subject_id: str = "run-01",
    role: str = "execution_custodian",
    visible_scope: str = "raw_content",
    verification_method: str = "authorized_attestation",
    input_digest: str | None = SHA_1,
    output_digest: str | None = SHA_4,
    presentation_digest: str | None = SHA_6,
    output_revision: int | None = 1,
    output_version: str | None = None,
    material_digest: str | None = SHA_3,
    evidence_digest: str | None = SHA_3,
    deployment_verified_version: str | None = "dep-model-a-v1",
    deployment_evidence_digest: str | None = SHA_5,
    service_version: str | None = None,
    data_snapshot_version: str | None = None,
    seed_verified: bool | None = True,
    seed_sent: int | None = 42,
    rerank_verified: bool | None = None,
    isolation_verified: bool | None = True,
    recovery_verified: bool | None = None,
    checkpoint_ref: str | None = None,
    observation_verified: bool | None = True,
    dispatch_id: str | None = None,
    work_unit_id: str | None = None,
    self_signed: bool | None = None,
    derived_from_exporter: bool | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": 1,
        "attestation_id": attestation_id,
        "custodian_id": custodian_id,
        "custodian_authorized": custodian_authorized,
        "revoked": revoked,
        "issued_ts": issued_ts,
        "expires_ts": expires_ts,
        "experiment_id": experiment_id,
        "executor_repo": executor_repo,
        "cell_id": cell_id,
        "run_id": run_id,
        "subject_kind": subject_kind,
        "subject_id": subject_id,
        "role": role,
        "visible_scope": visible_scope,
        "verification_method": verification_method,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "presentation_digest": presentation_digest,
    }
    if include_source_origin:
        rec["source_origin"] = source_origin
    optional_pairs = (
        ("batch_id", batch_id),
        ("output_revision", output_revision),
        ("output_version", output_version),
        ("material_digest", material_digest),
        ("evidence_digest", evidence_digest),
        ("deployment_verified_version", deployment_verified_version),
        ("deployment_evidence_digest", deployment_evidence_digest),
        ("service_version", service_version),
        ("data_snapshot_version", data_snapshot_version),
        ("seed_verified", seed_verified),
        ("seed_sent", seed_sent),
        ("rerank_verified", rerank_verified),
        ("isolation_verified", isolation_verified),
        ("recovery_verified", recovery_verified),
        ("checkpoint_ref", checkpoint_ref),
        ("observation_verified", observation_verified),
        ("dispatch_id", dispatch_id),
        ("work_unit_id", work_unit_id),
        ("self_signed", self_signed),
        ("derived_from_exporter", derived_from_exporter),
    )
    for k, v in optional_pairs:
        if v is not None:
            rec[k] = v
    return rec


# ---------------------------------------------------------------------------
# Deterministic synthetic Manuscript Control & Witness builders (Task 15)
# ---------------------------------------------------------------------------


def _build_control_batch(
    *,
    cell_id: str = "cell-m-01",
    experiment_id: str = "exp-audit-m-01",
    batch_id: str = "batch-m-01",
    observation_id: str = "obs-m-01",
    observation_mode: str = "observed",
    progress_state: str = "terminal",
    terminal_status: str | None = "succeeded",
    stop_or_unrun_reason: str | None = None,
    attempts: list[dict[str, Any]] | None = None,
    streams: list[dict[str, Any]] | None = None,
    turn_cap: int = 2,
    scenario_cap: int = 3,
    cutoff_ts: str = "2026-12-20T10:05:00.000Z",
    service_version: str | None = "nl2sql-svc-1.0",
    data_snapshot_version: str | None = "db-snap-2026-12",
    truncated: bool = False,
    full_result_verified: bool = True,
    witness_custodian_id: str = "m-custodian-egress-01",
    witness_source_origin: str | None = "independent_egress_custodian",
    include_source_origin: bool = True,
    witness_sends_override: list[dict[str, Any]] | None = None,
    witness_streams_override: list[dict[str, Any]] | None = None,
    witness_zero_call_cells: list[str] | None = None,
    external_dispatches: list[dict[str, Any]] | None = None,
    boundary_clear: bool = True,
) -> tuple[c5_data.Row, c5_data.Rows, dict[str, Any]]:
    cell_spec = {
        "experiment_id": experiment_id,
        "executor_repo": "manuscript",
        "cell_id": cell_id,
        "scenario_id": f"sc-{cell_id}",
        "question_id": "q-m-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-m-nl2sql",
        "input_variant": "original",
        "budget_policy": _budget_policy(
            turn_cap=turn_cap, scenario_cap=scenario_cap, max_turns=2
        ),
    }
    if progress_state == "not_run":
        cell_streams = (
            streams
            if streams is not None
            else [
                {
                    "cell_id": cell_id,
                    "producer_id": "m-nl2sql-worker-1",
                    "stream_id": "stream-m-01",
                    "last_seq": 0,
                }
            ]
        )
        rec = c5_data.record_control(
            cell_spec,
            {
                "observation_mode": observation_mode,
                "progress_state": "not_run",
                "terminal_status": None,
                "stop_or_unrun_reason": stop_or_unrun_reason or "unscheduled",
                "input_digest": SHA_1,
                "service_version": service_version,
                "data_snapshot_version": data_snapshot_version,
                "truncated": False,
                "full_result_verified": True,
                "attempts": [],
                "streams": cell_streams,
                "material_refs": [],
            },
        )
        cell_attempts: list[dict[str, Any]] = []
    else:
        if attempts is None:
            cell_attempts = [
                {
                    "call_id": "m-call-01",
                    "attempt_no": 1,
                    "dispatch_id": "m-disp-01",
                    "call_category": "nl2sql",
                    "counts_against_tool_budget": True,
                    "dispatch_confirmation": "confirmed_sent",
                    "outcome": (
                        "failed"
                        if terminal_status == "failed"
                        else "succeeded"
                    ),
                    "request_digest": SHA_1,
                    "response_digest": (
                        None if terminal_status == "failed" else SHA_2
                    ),
                    "error_reason": (
                        "upstream_err" if terminal_status == "failed" else None
                    ),
                    "started_ts": "2026-12-20T10:00:00.000Z",
                    "ended_ts": "2026-12-20T10:00:01.000Z",
                }
            ]
        else:
            cell_attempts = list(attempts)

        cell_streams = (
            streams
            if streams is not None
            else [
                {
                    "cell_id": cell_id,
                    "producer_id": "m-nl2sql-worker-1",
                    "stream_id": "stream-m-01",
                    "last_seq": len(cell_attempts),
                }
            ]
        )
        rec = c5_data.record_control(
            cell_spec,
            {
                "observation_mode": observation_mode,
                "progress_state": progress_state,
                "terminal_status": terminal_status,
                "stop_or_unrun_reason": stop_or_unrun_reason,
                "turn_id": "mturn-01",
                "turn_seq": 1,
                "run_id": "mrun-01",
                "business_attempt_no": 1,
                "prior_run_id": None,
                "output_version": "out-v1",
                "output_digest": SHA_4,
                "input_digest": SHA_1,
                "service_version": service_version,
                "data_snapshot_version": data_snapshot_version,
                "truncated": truncated,
                "full_result_verified": full_result_verified,
                "auth_calls": 1,
                "attempts": cell_attempts,
                "streams": cell_streams,
                "material_refs": [
                    {
                        "ref_id": "mat-m-01",
                        "role": "actual_input",
                        "sha256": SHA_3,
                        "byte_length": 64,
                    }
                ],
                "saved_evaluation_ref": SHA_5,
            },
        )

    wit_ref = "mwit-01"
    w_streams = (
        list(witness_streams_override)
        if witness_streams_override is not None
        else [dict(s) for s in cell_streams]
    )
    if witness_sends_override is not None:
        w_sends = list(witness_sends_override)
    else:
        w_sends = []
        for idx, att in enumerate(cell_attempts, start=1):
            w_sends.append(
                {
                    "schema_version": 1,
                    "experiment_id": experiment_id,
                    "batch_id": batch_id,
                    "executor_repo": "manuscript",
                    "cell_id": cell_id,
                    "run_id": "mrun-01",
                    "producer_id": w_streams[0]["producer_id"],
                    "stream_id": w_streams[0]["stream_id"],
                    "seq": idx,
                    "dispatch_id": att["dispatch_id"],
                    "call_id": att["call_id"],
                    "attempt_no": att["attempt_no"],
                    "call_category": att["call_category"],
                    "counts_against_tool_budget": att.get(
                        "counts_against_tool_budget", True
                    ),
                    "dispatch_confirmation": att["dispatch_confirmation"],
                    "outcome": att["outcome"],
                    "request_digest": att["request_digest"],
                    "ts": att["started_ts"],
                }
            )
    if witness_zero_call_cells is None:
        tool_cells = {
            s["cell_id"]
            for s in w_sends
            if s.get("counts_against_tool_budget", True)
        }
        witness_zero_call_cells = (
            [cell_id] if cell_id not in tool_cells else []
        )

    witness: dict[str, Any] = {
        "schema_version": 1,
        "witness_kind": c5_control.WITNESS_KIND,
        "custodian_id": witness_custodian_id,
        "experiment_id": experiment_id,
        "batch_id": batch_id,
        "observation_id": observation_id,
        "executor_repo": "manuscript",
        "witness_ref": wit_ref,
        "cutoff_ts": cutoff_ts,
        "boundary_clear": boundary_clear,
        "boundary_status": "closed" if boundary_clear else "unclear",
        "observed_dispatches": sorted({s["dispatch_id"] for s in w_sends}),
        "stream_directory": sorted(
            w_streams,
            key=lambda s: (s["cell_id"], s["producer_id"], s["stream_id"]),
        ),
        "zero_call_cells": sorted(witness_zero_call_cells),
        "sends": w_sends,
    }
    if include_source_origin:
        witness["source_origin"] = witness_source_origin
    if external_dispatches is not None:
        witness["external_dispatches"] = list(external_dispatches)

    witness_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(witness) + b"\n"
    )
    witness["witness_manifest_sha256"] = witness_sha

    sealed = c5_data.seal_controls(
        (rec,),
        {
            "experiment_id": experiment_id,
            "batch_id": batch_id,
            "observation_id": observation_id,
            "executor_repo": "manuscript",
            "witness_ref": wit_ref,
            "witness_manifest_sha256": witness_sha,
            "custodian_id": witness_custodian_id,
            "cutoff_ts": cutoff_ts,
        },
        meta={
            "plan_version": "plan-m-v1",
            "plan_digest": SHA_B,
            "projection_digest": SHA_C,
            "holder_ref": "m-holder-01",
            "cutoff_ts": cutoff_ts,
            "exported_ts": "2026-12-20T10:06:00.000Z",
            "producer_commit_sha": COMMIT_1,
            "external_registration_ref": "mreg-01",
            "assigned_cell_ids": [cell_id],
        },
    )
    return sealed["manifest"], (rec,), witness


# ---------------------------------------------------------------------------
# 1. Core Plan Test: test_independent_ledger (exact 3 Plan assertions!)
# ---------------------------------------------------------------------------


def test_independent_ledger() -> None:
    """Task 22 core ledger, dedup, ownership, zero-call, boundary, & mode."""
    # Positive control: valid observed Bot batch with independent witness
    # and authorized custodian attestation -> admitted == True!
    clean_pack, clean_witness = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )
    clean_att = (_make_attestation(),)
    clean_audit = c5_audit.audit_batch(clean_pack, clean_witness, clean_att)
    assert isinstance(clean_audit, c5_audit.Audit)
    assert clean_audit.budget == "verified"
    assert clean_audit.admitted is True
    assert not clean_audit.isolated
    assert clean_audit.charged == 1

    # (a) Omitted entire failed stream after re-signing pack (F4 / R08)
    # Pack only reports succeeded stream-02 (disp-ok-2), while independent
    # witness proves stream-01 (disp-fail-1, failed) also ran!
    ok_att = _make_attempt(
        call_id="call-tool-ok",
        attempt_no=1,
        dispatch_id="disp-ok-2",
        call_category="tool",
        counts_against_tool_budget=True,
        outcome="succeeded",
    )
    omitted_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-model-1",
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            ok_att,
        ],
        events=[
            _make_event(
                stream_id="stream-02",
                seq=1,
                event_id="evt-ok-1",
                subject_id="disp-ok-2",
                dispatch_id="disp-ok-2",
            )
        ],
        stream_watermarks=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-02",
                "last_seq": 1,
            }
        ],
    )
    omitted_pack, omitted_witness = _bound_witness(
        omitted_pack,
        stream_directory_override=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 1,
            },
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-02",
                "last_seq": 1,
            },
        ],
        sends_override=[
            {
                "schema_version": 1,
                "experiment_id": "exp-audit-01",
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "cell_id": "cell-01",
                "run_id": "run-01",
                "call_id": "call-tool-fail",
                "attempt_no": 1,
                "dispatch_id": "disp-fail-1",
                "call_category": "tool",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "failed",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "seq": 1,
                "observer_point": "egress_gateway",
                "ts": "2026-12-20T10:00:00.100Z",
            },
            {
                "schema_version": 1,
                "experiment_id": "exp-audit-01",
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "cell_id": "cell-01",
                "run_id": "run-01",
                "call_id": "call-model-1",
                "attempt_no": 1,
                "dispatch_id": "disp-model-1",
                "call_category": "model",
                "counts_against_tool_budget": False,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-02",
                "observer_point": "egress_gateway",
                "ts": "2026-12-20T10:00:00.000Z",
            },
            {
                "schema_version": 1,
                "experiment_id": "exp-audit-01",
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "cell_id": "cell-01",
                "run_id": "run-01",
                "call_id": "call-tool-ok",
                "attempt_no": 1,
                "dispatch_id": "disp-ok-2",
                "call_category": "tool",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-02",
                "seq": 1,
                "observer_point": "egress_gateway",
                "ts": "2026-12-20T10:00:00.500Z",
            },
        ],
    )
    omitted = c5_audit.audit_batch(omitted_pack, omitted_witness, clean_att)
    assert omitted.known_failures >= 1
    assert omitted.charged_lower_bound == 2
    assert "disp-fail-1" in omitted.missing_dispatches
    assert any("stream-01" in s for s in omitted.missing_streams)

    # (b) Mirrored proxy observations of the same dispatch_id -> charged == 1
    base_sends = list(clean_witness["sends"])
    tool_send = next(
        s for s in base_sends if s["dispatch_id"] == "disp-tool-1"
    )
    mirror_in = dict(tool_send, observer_point="proxy_ingress")
    mirror_out = dict(tool_send, observer_point="proxy_egress")
    mirrored_sends = [
        s for s in base_sends if s["dispatch_id"] != "disp-tool-1"
    ] + [mirror_in, mirror_out]
    mirrored_pack, mirrored_witness = _bound_witness(
        clean_pack, sends_override=mirrored_sends
    )
    mirrored = c5_audit.audit_batch(
        mirrored_pack, mirrored_witness, clean_att
    )
    assert mirrored.budget == "verified"
    assert not mirrored.isolated
    assert "disp-tool-1" in mirrored.deduplicated_dispatches

    # (c) Two independent sends with identical parameters (same request_digest)
    # and distinct dispatch_ids -> charged == 2
    sep_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-model-1",
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                call_id="call-same-a",
                attempt_no=1,
                dispatch_id="disp-sep-1",
                request_digest=SHA_1,
            ),
            _make_attempt(
                call_id="call-same-b",
                attempt_no=1,
                dispatch_id="disp-sep-2",
                request_digest=SHA_1,
            ),
        ],
    )
    sep_pack, sep_witness = _bound_witness(sep_pack)
    separate = c5_audit.audit_batch(sep_pack, sep_witness, clean_att)
    assert separate.budget == "verified"
    assert not separate.isolated

    # (d) Wrong owner / multiple ownership on same dispatch_id -> isolated
    wrong_sends = copy.deepcopy(list(clean_witness["sends"]))
    for s in wrong_sends:
        if s["dispatch_id"] == "disp-tool-1":
            s["cell_id"] = "cell-foreign-99"
    wrong_owner_pack, wrong_owner_witness = _bound_witness(
        clean_pack, sends_override=wrong_sends
    )
    wrong_owner = c5_audit.audit_batch(
        wrong_owner_pack, wrong_owner_witness, clean_att
    )
    assert wrong_owner.budget == "unverified"
    assert not wrong_owner.admitted
    assert "disp-tool-1" in wrong_owner.isolated_dispatches

    # (e) Missing zero-call proof -> unverified & not admitted
    not_run_pack, no_zero_proof_wit = _bound_witness(
        _build_single_cell_scenario(progress_state="not_run"),
        zero_call_cells=[],
    )
    no_zero = c5_audit.audit_batch(not_run_pack, no_zero_proof_wit, ())
    assert no_zero.budget == "unverified"
    assert not no_zero.admitted
    assert "cell-01" in no_zero.zero_call_unverified_cells

    # (f) Unclear boundary -> unverified & not admitted
    unclear_pack, unclear_wit = _bound_witness(
        clean_pack, boundary_clear=False, boundary_status="unclear"
    )
    unclear = c5_audit.audit_batch(unclear_pack, unclear_wit, clean_att)
    assert unclear.budget == "unverified"
    assert not unclear.admitted
    assert any(r["code"] == "unclear_boundary" for r in unclear.reasons)

    # (g) Forged observed (no independent attestation) -> not admitted
    forged_obs = c5_audit.audit_batch(clean_pack, clean_witness, ())
    assert forged_obs.budget == "verified"
    assert not forged_obs.admitted
    assert any(
        r["code"] == "missing_observation_attestation"
        for r in forged_obs.reasons
    )

    # (h) Synthetic mode -> never admitted even with valid witness & att
    syn_pack, syn_wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="synthetic")
    )
    synthetic = c5_audit.audit_batch(syn_pack, syn_wit, clean_att)
    assert synthetic.budget == "verified"
    assert any(
        r["code"] == "synthetic_observation" for r in synthetic.reasons
    )

    # Exact Plan L901-903 assertions!
    assert omitted.budget == "unverified" and not omitted.admitted
    assert mirrored.charged == 1 and separate.charged == 2
    assert wrong_owner.isolated and not synthetic.admitted


# ---------------------------------------------------------------------------
# 2. Symmetric B and M tests: omitted failed stream, zero-call, cross-batch
# ---------------------------------------------------------------------------


def test_control_omitted_stream_zero_call_and_cross_batch() -> None:
    """M audit_control: deleted failed stream, zero-call, cross-batch ID."""
    # (a) Valid observed control with 3-arg call (no attestations -> budget
    # verified, not admitted until independent attestations supplied)
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    aud3 = c5_audit.audit_control(m_man, m_cells, m_wit)
    assert aud3.source_kind == "manuscript_control"
    assert aud3.executor_repo == "manuscript"
    assert aud3.budget == "verified"
    assert aud3.charged == 1
    assert not aud3.admitted

    # With valid independent custodian attestation -> admitted!
    m_att = (
        _make_attestation(
            attestation_id="matt-01",
            custodian_id="m-custodian-verify-01",
            experiment_id="exp-audit-m-01",
            executor_repo="manuscript",
            batch_id="batch-m-01",
            cell_id="cell-m-01",
            run_id="mrun-01",
            subject_kind="run",
            subject_id="mrun-01",
            output_revision=None,
            output_version="out-v1",
            deployment_verified_version=None,
            deployment_evidence_digest=None,
            service_version="nl2sql-svc-1.0",
            data_snapshot_version="db-snap-2026-12",
            seed_verified=None,
            seed_sent=None,
            isolation_verified=None,
        ),
    )
    aud_ok = c5_audit.audit_control(m_man, m_cells, m_wit, m_att)
    assert aud_ok.budget == "verified"
    assert aud_ok.admitted is True
    assert not aud_ok.isolated

    # (b) Delete first failed stream & re-seal control batch
    man_del, cells_del, wit_del = _build_control_batch(
        observation_mode="observed",
        attempts=[
            {
                "call_id": "m-call-ok",
                "attempt_no": 1,
                "dispatch_id": "m-disp-ok-2",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "error_reason": None,
                "started_ts": "2026-12-20T10:00:02.000Z",
                "ended_ts": "2026-12-20T10:00:03.000Z",
            }
        ],
        streams=[
            {
                "cell_id": "cell-m-01",
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-m-02",
                "last_seq": 1,
            }
        ],
        witness_streams_override=[
            {
                "cell_id": "cell-m-01",
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-m-01",
                "last_seq": 1,
            },
            {
                "cell_id": "cell-m-01",
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-m-02",
                "last_seq": 1,
            },
        ],
        witness_sends_override=[
            {
                "schema_version": 1,
                "experiment_id": "exp-audit-m-01",
                "batch_id": "batch-m-01",
                "executor_repo": "manuscript",
                "cell_id": "cell-m-01",
                "run_id": "mrun-01",
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-m-01",
                "seq": 1,
                "dispatch_id": "m-disp-fail-1",
                "call_id": "m-call-fail",
                "attempt_no": 1,
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "failed",
                "ts": "2026-12-20T10:00:00.000Z",
            },
            {
                "schema_version": 1,
                "experiment_id": "exp-audit-m-01",
                "batch_id": "batch-m-01",
                "executor_repo": "manuscript",
                "cell_id": "cell-m-01",
                "run_id": "mrun-01",
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-m-02",
                "seq": 1,
                "dispatch_id": "m-disp-ok-2",
                "call_id": "m-call-ok",
                "attempt_no": 1,
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "ts": "2026-12-20T10:00:02.000Z",
            },
        ],
    )
    m_omitted = c5_audit.audit_control(man_del, cells_del, wit_del, m_att)
    assert m_omitted.budget == "unverified"
    assert not m_omitted.admitted
    assert m_omitted.known_failures == 1
    assert m_omitted.charged_lower_bound == 2
    assert "m-disp-fail-1" in m_omitted.missing_dispatches
    assert any("stream-m-01" in s for s in m_omitted.missing_streams)

    # (c) Legitimate zero-call proof vs missing zero-call proof on M
    z_man, z_cells, z_wit = _build_control_batch(
        progress_state="not_run",
        terminal_status=None,
        witness_zero_call_cells=["cell-m-01"],
    )
    z_ok = c5_audit.audit_control(z_man, z_cells, z_wit)
    assert z_ok.budget == "verified"
    assert "cell-m-01" in z_ok.zero_call_verified_cells
    assert z_ok.dispositions["cell-m-01"]["disposition"] == "not_run"
    assert not z_ok.admitted

    nz_man, nz_cells, nz_wit = _build_control_batch(
        progress_state="not_run",
        terminal_status=None,
        witness_zero_call_cells=[],
    )
    nz_aud = c5_audit.audit_control(nz_man, nz_cells, nz_wit)
    assert nz_aud.budget == "unverified"
    assert "cell-m-01" in nz_aud.zero_call_unverified_cells

    # (d) Cross-batch same dispatch_id with different owner on M & B
    xb_man, xb_cells, xb_wit = _build_control_batch(
        external_dispatches=[
            {
                "dispatch_id": "m-disp-01",
                "experiment_id": "exp-audit-m-01",
                "executor_repo": "manuscript",
                "batch_id": "batch-m-other",
                "cell_id": "cell-m-99",
            }
        ]
    )
    m_xb = c5_audit.audit_control(xb_man, xb_cells, xb_wit, m_att)
    assert m_xb.isolated is True
    assert m_xb.budget == "unverified"
    assert not m_xb.admitted
    assert "m-disp-01" in m_xb.isolated_dispatches

    b_pack, b_wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed"),
        external_dispatches=[
            {
                "dispatch_id": "disp-tool-1",
                "experiment_id": "exp-audit-01",
                "executor_repo": "bot",
                "batch_id": "batch-other-02",
                "cell_id": "cell-other-02",
            }
        ],
    )
    b_xb = c5_audit.audit_batch(b_pack, b_wit, (_make_attestation(),))
    assert b_xb.isolated is True
    assert b_xb.budget == "unverified"
    assert not b_xb.admitted
    assert "disp-tool-1" in b_xb.isolated_dispatches


# ---------------------------------------------------------------------------
# 3. Replay Tasks 09, 10, 12 sanitized behavior vectors
# ---------------------------------------------------------------------------


def test_replay_task_09_10_12_vectors() -> None:
    """Replay vectors: caps/pending (09), omission/cutoff (10), relay (12)."""
    clean_att = (_make_attestation(),)

    # Task 09: Over-cap actual == 4 vs cap 3 -> budget == "violated", actual 4
    over_atts = [
        _make_attempt(
            role_key="generator",
            call_id="call-m",
            dispatch_id="disp-m",
            call_category="model",
            counts_against_tool_budget=False,
            bound_model="model-a",
            requested_model="model-a",
            reported_model="model-a-r1",
            deployment_verified_version="dep-model-a-v1",
            deployment_evidence_digest=SHA_5,
            seed_sent=42,
            seed_verification="verified",
            generation_params=_gen_params(),
        ),
        *[
            _make_attempt(
                call_id=f"call-t-{i}",
                attempt_no=1,
                dispatch_id=f"disp-t-{i}",
                request_digest=SHA_1,
            )
            for i in range(1, 5)
        ],
    ]
    over_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=over_atts,
        turn_cap=2,
        scenario_cap=3,
        budget_violation=True,
    )
    over_pack, over_wit = _bound_witness(over_pack)
    over = c5_audit.audit_batch(over_pack, over_wit, clean_att)
    assert over.charged == 4
    assert over.budget_violation is True
    assert over.budget == "violated"
    assert not over.admitted
    codes = {r["code"] for r in over.reasons}
    assert "turn_budget_cap_exceeded" in codes
    assert "scenario_budget_cap_exceeded" in codes

    # Task 09: Unresolved send_unknown pending reservation -> unverified
    pend_atts = [
        _make_attempt(
            role_key="generator",
            call_id="call-m",
            dispatch_id="disp-m",
            call_category="model",
            counts_against_tool_budget=False,
            bound_model="model-a",
            requested_model="model-a",
            reported_model="model-a-r1",
            deployment_verified_version="dep-model-a-v1",
            deployment_evidence_digest=SHA_5,
            seed_sent=42,
            seed_verification="verified",
            generation_params=_gen_params(),
        ),
        _make_attempt(
            call_id="call-ok",
            dispatch_id="disp-ok",
            dispatch_confirmation="confirmed_sent",
            outcome="succeeded",
        ),
        _make_attempt(
            call_id="call-unk",
            dispatch_id="disp-unk",
            dispatch_confirmation="send_unknown",
            outcome="unknown",
            response_digest=None,
            finished_ts=None,
        ),
    ]
    pend_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=pend_atts,
        progress_state="awaiting_reconciliation",
        terminal_status=None,
        run_status="unknown",
    )
    pend_pack, pend_wit = _bound_witness(pend_pack)
    pend = c5_audit.audit_batch(pend_pack, pend_wit, clean_att)
    assert pend.charged == 1
    assert pend.pending == 1
    assert pend.charged_lower_bound == 1
    assert pend.budget == "unverified"
    assert not pend.admitted
    assert any(
        r["code"] == "unresolved_pending_dispatch" for r in pend.reasons
    )

    # Task 09: Settlement conflict (confirmed_sent + budget_released) -> iso
    conf_pack = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                event_type="budget_reserved",
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                event_type="budget_released",
                causal_refs=["evt-01"],
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
        ],
    )
    conf_pack, conf_wit = _bound_witness(conf_pack)
    conf_aud = c5_audit.audit_batch(conf_pack, conf_wit, clean_att)
    assert conf_aud.isolated is True
    assert conf_aud.budget == "unverified"
    assert any(r["code"] == "settlement_conflict" for r in conf_aud.reasons)

    # Task 10: Dynamic unregistered stream & post-cutoff send -> unverified
    dyn_base = _build_single_cell_scenario(observation_mode="observed")
    dyn_pack, dyn_wit = _bound_witness(
        dyn_base,
        stream_directory_override=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 1,
                "dynamic": True,
                "registered_before_first_send": False,
            }
        ],
    )
    dyn_aud = c5_audit.audit_batch(dyn_pack, dyn_wit, clean_att)
    assert dyn_aud.budget == "unverified"
    assert not dyn_aud.admitted
    assert any(
        r["code"] == "unregistered_dynamic_stream" for r in dyn_aud.reasons
    )

    late_sends = copy.deepcopy(list(_witness_from_pack(dyn_base)["sends"]))
    late_sends[1]["ts"] = "2026-12-20T10:09:00.000Z"  # after 10:05 cutoff
    late_pack, late_wit = _bound_witness(dyn_base, sends_override=late_sends)
    late_aud = c5_audit.audit_batch(late_pack, late_wit, clean_att)
    assert late_aud.budget == "unverified"
    assert not late_aud.admitted
    assert any(r["code"] == "post_cutoff_activity" for r in late_aud.reasons)

    # Task 12: Relay gateway fanout (gateway=0, 2 leaves=2, mirrored leaf=1)
    relay_atts = [
        _make_attempt(
            role_key="generator",
            call_id="call-model-1",
            dispatch_id="disp-model-1",
            call_category="model",
            counts_against_tool_budget=False,
            bound_model="model-a",
            requested_model="model-a",
            reported_model="model-a-r1",
            deployment_verified_version="dep-model-a-v1",
            deployment_evidence_digest=SHA_5,
            seed_sent=42,
            seed_verification="verified",
            generation_params=_gen_params(),
        ),
        _make_attempt(
            role_key="retriever",
            call_id="call-gw-1",
            dispatch_id="disp-gw-1",
            call_category="relay_gateway",
            counts_against_tool_budget=False,
        ),
        _make_attempt(
            role_key="retriever",
            call_id="call-leaf-1",
            parent_call_id="call-gw-1",
            dispatch_id="disp-leaf-1",
            call_category="database",
            counts_against_tool_budget=True,
        ),
        _make_attempt(
            role_key="retriever",
            call_id="call-leaf-2",
            parent_call_id="call-gw-1",
            dispatch_id="disp-leaf-2",
            call_category="database",
            counts_against_tool_budget=True,
        ),
    ]
    relay_pack = _build_single_cell_scenario(
        observation_mode="observed", attempts=relay_atts
    )
    r_wit_base = _witness_from_pack(relay_pack)
    leaf1 = next(
        s for s in r_wit_base["sends"] if s["dispatch_id"] == "disp-leaf-1"
    )
    r_sends = list(r_wit_base["sends"]) + [
        dict(leaf1, observer_point="relay_leaf_egress")
    ]
    relay_pack, relay_wit = _bound_witness(relay_pack, sends_override=r_sends)
    relay_aud = c5_audit.audit_batch(relay_pack, relay_wit, clean_att)
    assert relay_aud.budget == "verified"
    assert relay_aud.charged == 2
    assert not relay_aud.isolated
    assert "disp-leaf-1" in relay_aud.deduplicated_dispatches


# ---------------------------------------------------------------------------
# 4. Reject non-independent / exporter-derived witness & attestations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"source_origin": "exporter"},
        {"source_origin": "c5_exporter"},
        {"source_origin": "self_signed"},
        {"source_origin": "pack_derived"},
        {"source_origin": None},
        {"include_source_origin": False},
        {"custodian_id": "bot-worker-1"},  # same as pack producer_id
        {"custodian_id": None},
        {"self_signed": True},
        {"derived_from_exporter": True},
    ],
)
def test_reject_non_independent_witness_matching_c5(
    bad_kwargs: dict[str, Any],
) -> None:
    """Byte-exact witness lacking independent origin MUST be rejected."""
    pack, forged_wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed"), **bad_kwargs
    )
    aud = c5_audit.audit_batch(pack, forged_wit, (_make_attestation(),))
    assert aud.witness_verified is False
    assert aud.budget == "unverified"
    assert aud.admitted is False
    assert any(r["code"] == "non_independent_witness" for r in aud.reasons)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"witness_source_origin": "exporter"},
        {"witness_source_origin": "self_signed"},
        {"witness_source_origin": None},
        {"include_source_origin": False},
        {"witness_custodian_id": "m-nl2sql-worker-1"},  # producer_id
    ],
)
def test_reject_non_independent_control_witness(
    bad_kwargs: dict[str, Any],
) -> None:
    """M control witness lacking independent origin MUST be rejected."""
    man, cells, wit = _build_control_batch(
        observation_mode="observed", **bad_kwargs
    )
    aud = c5_audit.audit_control(man, cells, wit)
    assert aud.witness_verified is False
    assert aud.budget == "unverified"
    assert aud.admitted is False
    assert any(r["code"] == "non_independent_witness" for r in aud.reasons)


@pytest.mark.parametrize(
    ("bad_att_kwargs", "expected_code"),
    [
        ({"source_origin": "exporter"}, "non_independent_attestation"),
        ({"source_origin": "self_signed"}, "non_independent_attestation"),
        ({"source_origin": None}, "non_independent_attestation"),
        ({"include_source_origin": False}, "non_independent_attestation"),
        ({"self_signed": True}, "non_independent_attestation"),
        ({"derived_from_exporter": True}, "non_independent_attestation"),
        ({"custodian_id": "bot-worker-1"}, "non_independent_attestation"),
        ({"custodian_authorized": False}, "unauthorized_custodian"),
    ],
)
def test_reject_non_independent_attestation_matching_c5(
    bad_att_kwargs: dict[str, Any], expected_code: str
) -> None:
    """Attestation matching C5 digests without independent origin rejected."""
    pack, wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )
    forged_att = (_make_attestation(**bad_att_kwargs),)
    aud = c5_audit.audit_batch(pack, wit, forged_att)
    assert aud.budget == "verified"
    assert aud.admitted is False
    assert any(r["code"] == expected_code for r in aud.reasons)


# ---------------------------------------------------------------------------
# 5. Seven-dimension verification, 4-tier evidence levels, & full reasons
# ---------------------------------------------------------------------------


def test_evidence_levels_and_multi_reason_accumulation() -> None:
    """Distinguish raw_recomputed, authorized_attestation, digest_only."""
    pack, wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )

    # (a) Raw recomputation vs authorized attestation
    raw_att = (
        _make_attestation(
            attestation_id="att-raw",
            source_origin="raw_recomputation",
            verification_method="raw_recomputed",
            visible_scope="raw_content",
        ),
    )
    raw_aud = c5_audit.audit_batch(pack, wit, raw_att)
    assert raw_aud.admitted is True
    levels = raw_aud.dispositions["cell-01"]["evidence_levels"]
    assert levels["materials"] == "raw_recomputed"
    assert levels["output_version"] == "raw_recomputed"
    assert levels["deployment"] == "raw_recomputed"

    auth_att = (
        _make_attestation(verification_method="authorized_attestation"),
    )
    auth_aud = c5_audit.audit_batch(pack, wit, auth_att)
    assert auth_aud.admitted is True
    a_levels = auth_aud.dispositions["cell-01"]["evidence_levels"]
    assert a_levels["materials"] == "authorized_attestation"
    assert a_levels["output_version"] == "authorized_attestation"

    # (b) Digest-only attestation never upgrades to verified / admitted
    dig_only_att = (
        _make_attestation(
            attestation_id="att-dig",
            visible_scope="digest_only",
            verification_method="digest_only",
        ),
    )
    dig_aud = c5_audit.audit_batch(pack, wit, dig_only_att)
    assert dig_aud.admitted is False
    d_levels = dig_aud.dispositions["cell-01"]["evidence_levels"]
    assert d_levels["materials"] == "digest_only"
    assert d_levels["output_version"] == "digest_only"

    # (c) Missing material (null material_digest + missing_evidence_reasons)
    miss_pack, miss_wit = _bound_witness(
        _build_single_cell_scenario(
            observation_mode="observed",
            material_digest=None,
            run_missing_reasons=["missing_stage_evidence"],
        )
    )
    miss_aud = c5_audit.audit_batch(miss_pack, miss_wit, auth_att)
    assert miss_aud.admitted is False
    m_levels = miss_aud.dispositions["cell-01"]["evidence_levels"]
    assert m_levels["materials"] == "missing_material"

    # (d) Multiple failures recorded simultaneously with field paths:
    # expired + revoked + wrong run_id + wrong cell_id -> ALL reasons kept!
    bad_atts = (
        _make_attestation(
            attestation_id="att-exp",
            issued_ts="2026-12-19T00:00:00.000Z",
            expires_ts="2026-12-20T09:00:00.000Z",  # before cutoff 10:05
        ),
        _make_attestation(
            attestation_id="att-rev",
            revoked=True,
        ),
        _make_attestation(
            attestation_id="att-wrong-run",
            run_id="run-other-99",
            subject_id="run-other-99",
        ),
        _make_attestation(
            attestation_id="att-wrong-cell",
            cell_id="cell-other-99",
        ),
    )
    multi_aud = c5_audit.audit_batch(pack, wit, bad_atts)
    assert multi_aud.admitted is False
    code_path_pairs = {(r["code"], r["path"]) for r in multi_aud.reasons}
    assert ("attestation_expired", "attestations[0].expires_ts") in (
        code_path_pairs
    )
    assert ("attestation_revoked", "attestations[1].revoked") in (
        code_path_pairs
    )
    assert ("attestation_scope_mismatch", "attestations[2].run_id") in (
        code_path_pairs
    )
    assert ("attestation_scope_mismatch", "attestations[3].cell_id") in (
        code_path_pairs
    )


def test_seed_rerank_isolation_recovery_and_output_checks() -> None:
    """Verify seed echo_only, rerank degraded, cross-arm cache, & recovery."""
    # (a) Seed echo_only under seed_controlled -> not admitted
    echo_pack = _build_single_cell_scenario(
        observation_mode="observed",
        randomness_protocol="seed_controlled",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-m",
                dispatch_id="disp-m",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="echo_only",
                generation_params=_gen_params(),
            ),
            _make_attempt(call_id="call-t", dispatch_id="disp-t"),
        ],
    )
    echo_pack, echo_wit = _bound_witness(echo_pack)
    echo_aud = c5_audit.audit_batch(
        echo_pack, echo_wit, (_make_attestation(),)
    )
    assert echo_aud.admitted is False
    assert any(r["code"] == "seed_unverified" for r in echo_aud.reasons)

    # (b) Rerank degraded_off -> not admitted
    deg_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-m",
                dispatch_id="disp-m",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                role_key="reranker",
                call_id="call-r",
                dispatch_id="disp-r",
                call_category="external_rerank",
                counts_against_tool_budget=True,
                retrieval_mode="hybrid",
                retrieval_scope_digest=SHA_3,
                external_rerank={
                    "applicable": True,
                    "policy": "auto",
                    "raw_status": "degraded_off",
                    "effective": "disabled",
                    "degraded_reason": "timeout",
                },
            ),
        ],
    )
    deg_pack, deg_wit = _bound_witness(deg_pack)
    deg_aud = c5_audit.audit_batch(
        deg_pack, deg_wit, (_make_attestation(rerank_verified=True),)
    )
    assert deg_aud.admitted is False
    assert any(r["code"] == "rerank_degraded" for r in deg_aud.reasons)

    # (c) Cross-arm cache contamination -> not admitted
    iso_pack = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                event_type="dispatch_confirmed",
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                event_type="cache_hit",
                subject_kind="work_unit",
                subject_id="unit-01",
                role_key="cached_gen",
                dispatch_id=None,
                cache_source_scope="cross_arm",
                causal_refs=["evt-01"],
            ),
        ],
    )
    iso_pack, iso_wit = _bound_witness(iso_pack)
    iso_aud = c5_audit.audit_batch(iso_pack, iso_wit, (_make_attestation(),))
    assert iso_aud.admitted is False
    assert any(r["code"] == "isolation_contaminated" for r in iso_aud.reasons)

    # (d) Handover event requires recovery attestation
    rec_pack = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                event_type="handover",
                subject_kind="run",
                subject_id="run-01",
                role_key=None,
                dispatch_id=None,
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                event_type="dispatch_confirmed",
                subject_kind="attempt",
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
                causal_refs=["evt-01"],
            ),
        ],
    )
    rec_pack, rec_wit = _bound_witness(rec_pack)
    rec_unver = c5_audit.audit_batch(
        rec_pack, rec_wit, (_make_attestation(recovery_verified=None),)
    )
    assert rec_unver.admitted is False
    assert any(r["code"] == "recovery_unverified" for r in rec_unver.reasons)

    rec_ok = c5_audit.audit_batch(
        rec_pack,
        rec_wit,
        (_make_attestation(recovery_verified=True, checkpoint_ref="ckpt-01"),),
    )
    assert rec_ok.admitted is True

    # (e) Output conflict on work unit -> not admitted
    out_pack = _build_single_cell_scenario(
        observation_mode="observed", selected_output_status="conflict"
    )
    out_pack, out_wit = _bound_witness(out_pack)
    out_aud = c5_audit.audit_batch(out_pack, out_wit, (_make_attestation(),))
    assert out_aud.admitted is False
    assert any(r["code"] == "output_conflict" for r in out_aud.reasons)


# ---------------------------------------------------------------------------
# 6. Unified B/M output schema, zero Bot fields on M, & reader integration
# ---------------------------------------------------------------------------


def _assert_no_bot_keys(node: Any) -> None:
    if isinstance(node, dict) or hasattr(node, "items"):
        for k, v in node.items():
            assert not str(k).lower().startswith("bot_"), f"Forbidden key: {k}"
            _assert_no_bot_keys(v)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _assert_no_bot_keys(item)


def test_unified_audit_schema_and_reader_integration(tmp_path: Path) -> None:
    """B and M Audits share identical keys; M never contains bot_* fields."""
    b_pack, b_wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )
    b_aud = c5_audit.audit_batch(b_pack, b_wit, (_make_attestation(),))
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    m_aud = c5_audit.audit_control(m_man, m_cells, m_wit)

    # Identical dataclass fields & unified disposition/receipt_key schemas
    b_fields = {f.name for f in dataclasses.fields(b_aud)}
    m_fields = {f.name for f in dataclasses.fields(m_aud)}
    assert b_fields == m_fields

    b_disp = b_aud.dispositions["cell-01"]
    m_disp = m_aud.dispositions["cell-m-01"]
    assert set(b_disp.keys()) == set(m_disp.keys())
    assert set(b_disp["evidence_levels"].keys()) == set(
        m_disp["evidence_levels"].keys()
    )

    b_rk = b_aud.receipt_keys["cell-01"]
    m_rk = m_aud.receipt_keys["cell-m-01"]
    assert set(b_rk.keys()) == set(m_rk.keys())

    # Zero bot_* keys anywhere in M audit output & verify deep immutability
    _assert_no_bot_keys(m_aud.to_dict())
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(m_aud, "admitted", True)
    disp_map: Any = m_aud.dispositions
    with pytest.raises(TypeError):
        disp_map["cell-m-01"] = {}

    # Reject bot_run_id injected into M control witness / manifest / cell
    bad_wit = dict(m_wit, bot_run_id="bot-leak-01")
    with pytest.raises(c5_audit.AuditError) as exc_bot:
        c5_audit.audit_control(m_man, m_cells, bad_wit)
    assert exc_bot.value.code == "forbidden_bot_field"
    assert exc_bot.value.__cause__ is None

    # End-to-end integration via c5_reader.read_and_audit_batch on disk:
    # (1) Vendored static fixture (detects its synthetic mode & post-cutoff ts)
    src_case = PACK_DIR / "fixtures" / "valid" / "role_separation_and_witness"
    dst_case = tmp_path / "pack_copy"
    shutil.copytree(src_case, dst_case)
    reg = json.loads(
        (
            PACK_DIR
            / "expected"
            / "role_separation_and_witness"
            / "registration.json"
        ).read_text(encoding="utf-8")
    )
    assigned = ({"cell_id": "cell-01"}, {"cell_id": "cell-02"})
    pack_disk = c5_reader.read_batch(dst_case, reg, assigned)
    wit_disk = _witness_from_pack(pack_disk)
    aud_disk = c5_reader.read_and_audit_batch(
        dst_case, reg, assigned, wit_disk, ()
    )
    assert aud_disk.charged == 2
    assert not aud_disk.admitted
    assert any(r["code"] == "post_cutoff_activity" for r in aud_disk.reasons)

    # (2) Properly cutoff-bounded observed pack written to disk -> admitted!
    clean_dir = tmp_path / "clean_disk_pack"
    clean_dir.mkdir()
    m_bytes = audit_common.canonical_json_bytes(
        c5_audit._thaw(b_pack.manifest, "manifest")
    ) + b"\n"
    (clean_dir / "manifest.json").write_bytes(m_bytes)
    for tname, fname in (
        ("scenarios", "scenarios.jsonl"),
        ("turns", "turns.jsonl"),
        ("runs", "runs.jsonl"),
        ("stages", "stages.jsonl"),
        ("work_units", "work_units.jsonl"),
        ("attempts", "attempts.jsonl"),
        ("events", "events.jsonl"),
    ):
        (clean_dir / fname).write_bytes(
            c5_digests.canonical_jsonl_bytes(getattr(b_pack, tname))
        )
    clean_reg = {
        "schema_version": 1,
        "experiment_id": b_pack.manifest["experiment_id"],
        "batch_id": b_pack.manifest["batch_id"],
        "observation_id": b_pack.manifest["observation_id"],
        "batch_revision": b_pack.manifest["batch_revision"],
        "manifest_sha256": audit_common.sha256_bytes(m_bytes),
    }
    aud_clean = c5_reader.read_and_audit_batch(
        clean_dir,
        clean_reg,
        ({"cell_id": "cell-01"},),
        b_wit,
        (_make_attestation(),),
    )
    assert aud_clean.budget == "verified"
    assert aud_clean.charged == 1
    assert aud_clean.admitted is True


# ---------------------------------------------------------------------------
# 7. Closed schema, bool-as-int, malformed Pack, & sanitized errors
# ---------------------------------------------------------------------------


def test_closed_schema_bool_as_int_and_sanitized_errors() -> None:
    """Reject extra keys, bool-as-int, invalid Pack, with sanitized errors."""
    pack, wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )
    secret_canary = "SUPER_SECRET_CANARY_TOKEN_987654"

    # Extra key on witness
    bad_extra = dict(wit, extra_field=secret_canary)
    with pytest.raises(c5_audit.AuditError) as exc_extra:
        c5_audit.audit_batch(pack, bad_extra, ())
    assert exc_extra.value.code == "invalid_format"
    assert secret_canary not in str(exc_extra.value)
    assert exc_extra.value.__cause__ is None

    # bool-as-int on witness schema_version & stream last_seq & send attempt_no
    bad_bool_ver = dict(wit, schema_version=True)
    with pytest.raises(c5_audit.AuditError) as exc_b1:
        c5_audit.audit_batch(pack, bad_bool_ver, ())
    assert exc_b1.value.code == "invalid_format"
    assert exc_b1.value.path == "witness.schema_version"

    bad_streams = copy.deepcopy(wit["stream_directory"])
    bad_streams[0]["last_seq"] = True
    with pytest.raises(c5_audit.AuditError) as exc_b2:
        c5_audit.audit_batch(
            pack, dict(wit, stream_directory=bad_streams), ()
        )
    assert exc_b2.value.code == "invalid_format"
    assert exc_b2.value.path == "witness.stream_directory[0].last_seq"

    bad_sends = copy.deepcopy(wit["sends"])
    bad_sends[0]["attempt_no"] = True
    with pytest.raises(c5_audit.AuditError) as exc_b3:
        c5_audit.audit_batch(pack, dict(wit, sends=bad_sends), ())
    assert exc_b3.value.code == "invalid_format"
    assert exc_b3.value.path == "witness.sends[0].attempt_no"

    # Extra key & bool-as-int on attestation
    bad_att = _make_attestation()
    bad_att["unexpected_key"] = secret_canary
    with pytest.raises(c5_audit.AuditError) as exc_a1:
        c5_audit.audit_batch(pack, wit, (bad_att,))
    assert exc_a1.value.code == "invalid_format"
    assert secret_canary not in str(exc_a1.value)

    bad_att_bool_dict = _make_attestation()
    bad_att_bool_dict["output_revision"] = True
    with pytest.raises(c5_audit.AuditError) as exc_a2:
        c5_audit.audit_batch(pack, wit, (bad_att_bool_dict,))
    assert exc_a2.value.code == "invalid_format"
    assert exc_a2.value.path == "attestations[0].output_revision"

    # Invalid ID with secret value never echoed
    bad_id_wit = dict(wit, witness_ref=f"/tmp/{secret_canary}/bad")
    with pytest.raises(c5_audit.AuditError) as exc_sec:
        c5_audit.audit_batch(pack, bad_id_wit, ())
    assert exc_sec.value.code == "invalid_format"
    assert secret_canary not in str(exc_sec.value)
    assert "/tmp/" not in str(exc_sec.value)
    assert exc_sec.value.__cause__ is None

    # Extra key on control manifest & non-manuscript executor rejected
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    bad_m_man = dict(m_man)
    bad_m_man["unexpected_extra"] = secret_canary
    with pytest.raises(c5_audit.AuditError) as exc_m1:
        c5_audit.audit_control(bad_m_man, m_cells, m_wit)
    assert exc_m1.value.code == "invalid_format"
    assert secret_canary not in str(exc_m1.value)

    bad_m_exec = dict(m_man)
    bad_m_exec["executor_repo"] = "bot"
    with pytest.raises(c5_audit.AuditError) as exc_m2:
        c5_audit.audit_control(bad_m_exec, m_cells, m_wit)
    assert exc_m2.value.__cause__ is None

    # Tampered in-memory Pack rejected via c5_reader.validate_pack
    tampered_pack = c5_reader.Pack(
        manifest=pack.manifest,
        scenarios=pack.scenarios,
        turns=pack.turns,
        runs=pack.runs,
        stages=pack.stages,
        work_units=pack.work_units,
        attempts=(),  # dropped attempts without resealing!
        events=pack.events,
        raw_manifest_sha256=pack.raw_manifest_sha256,
    )
    with pytest.raises(c5_audit.AuditError) as exc_tamper:
        c5_audit.audit_batch(tampered_pack, wit, ())
    assert exc_tamper.value.__cause__ is None

    # Zero-call conflict (cell claims zero-call proof but has tool send!)
    zc_pack, conflict_wit = _bound_witness(pack, zero_call_cells=["cell-01"])
    zc_aud = c5_audit.audit_batch(
        zc_pack, conflict_wit, (_make_attestation(),)
    )
    assert zc_aud.isolated is True
    assert zc_aud.budget == "unverified"
    assert not zc_aud.admitted
    assert any(r["code"] == "zero_call_conflict" for r in zc_aud.reasons)

    # M control truncated display / missing service_version -> missing_material
    trunc_man, trunc_cells, trunc_wit = _build_control_batch(
        observation_mode="observed",
        service_version=None,
        truncated=True,
        full_result_verified=False,
    )
    trunc_aud = c5_audit.audit_control(trunc_man, trunc_cells, trunc_wit)
    assert not trunc_aud.admitted
    t_levels = trunc_aud.dispositions["cell-m-01"]["evidence_levels"]
    assert t_levels["deployment"] == "missing_material"
    assert t_levels["materials"] == "missing_material"


def test_unit_scope_mismatch_known_failure_and_multiturn_budget() -> None:
    """Wrong unit/stage/dispatch att, known failure, & Task 09 2-turn caps."""
    pack, wit = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )

    # (a) Attestations bound to wrong work_unit_id / stage_id / dispatch_id
    bad_unit_atts = (
        _make_attestation(
            attestation_id="att-bad-wu",
            subject_kind="work_unit",
            subject_id="unit-other-99",
            work_unit_id="unit-other-99",
        ),
        _make_attestation(
            attestation_id="att-bad-disp",
            subject_kind="attempt",
            subject_id="disp-other-99",
            dispatch_id="disp-other-99",
        ),
    )
    unit_aud = c5_audit.audit_batch(pack, wit, bad_unit_atts)
    assert unit_aud.admitted is False
    pairs = {(r["code"], r["path"]) for r in unit_aud.reasons}
    assert ("attestation_scope_mismatch", "attestations[0].subject_id") in (
        pairs
    )
    assert ("attestation_scope_mismatch", "attestations[0].work_unit_id") in (
        pairs
    )
    assert ("attestation_scope_mismatch", "attestations[1].subject_id") in (
        pairs
    )
    assert ("attestation_scope_mismatch", "attestations[1].dispatch_id") in (
        pairs
    )

    # (b) Known failure & charged lower bound preserved even when witness bad
    fail_pack = _build_single_cell_scenario(
        observation_mode="observed",
        run_status="failed",
        terminal_status="failed",
        attempts=[
            _make_attempt(
                call_id="call-fail-1",
                dispatch_id="disp-fail-1",
                outcome="failed",
                response_digest=None,
                error_code="upstream_500",
            )
        ],
    )
    bad_wit = _witness_from_pack(fail_pack, source_origin="exporter")
    fail_aud = c5_audit.audit_batch(fail_pack, bad_wit, ())
    assert fail_aud.budget == "unverified"
    assert fail_aud.admitted is False
    assert fail_aud.known_failures == 1
    assert fail_aud.charged_lower_bound == 1
    assert fail_aud.dispositions["cell-01"]["terminal_status"] == "failed"

    # (c) Conflicting mirrored proxy settlement -> isolated
    sends = copy.deepcopy(list(wit["sends"]))
    tool_s = next(s for s in sends if s["dispatch_id"] == "disp-tool-1")
    conflict_mirror = dict(
        tool_s,
        observer_point="proxy_egress",
        dispatch_confirmation="proved_unsent",
        outcome="failed",
    )
    conf_pack, conf_wit = _bound_witness(
        pack, sends_override=sends + [conflict_mirror]
    )
    conf_aud = c5_audit.audit_batch(
        conf_pack, conf_wit, (_make_attestation(),)
    )
    assert conf_aud.isolated is True
    assert conf_aud.budget == "unverified"
    assert not conf_aud.admitted
    assert any(r["code"] == "settlement_conflict" for r in conf_aud.reasons)

    # (d) Exact Task 09 2-turn dual cap: turn1=2 (fail+retry), turn2=1 -> 3 OK
    prompt_tpls = [{"template_id": "tpl-main-v1", "sha256": SHA_6}]
    prompt_dig = c5_digests.prompt_templates_digest(prompt_tpls)
    bp = _budget_policy(turn_cap=2, scenario_cap=3, max_turns=2)
    t1_m = _make_attempt(
        turn_id="turn-01",
        turn_seq=1,
        run_id="run-01",
        stage_id="stage-01",
        work_unit_id="unit-01",
        role_key="generator",
        call_id="call-m-1",
        dispatch_id="disp-m-1",
        call_category="model",
        counts_against_tool_budget=False,
        bound_model="model-a",
        requested_model="model-a",
        reported_model="model-a-r1",
        deployment_verified_version="dep-model-a-v1",
        deployment_evidence_digest=SHA_5,
        seed_sent=42,
        seed_verification="verified",
        generation_params=_gen_params(),
    )
    t1_a1 = _make_attempt(
        turn_id="turn-01",
        turn_seq=1,
        run_id="run-01",
        stage_id="stage-01",
        work_unit_id="unit-01",
        call_id="call-t-1",
        attempt_no=1,
        dispatch_id="disp-t-1",
        outcome="failed",
        response_digest=None,
        error_code="upstream_502",
    )
    t1_a2 = _make_attempt(
        turn_id="turn-01",
        turn_seq=1,
        run_id="run-01",
        stage_id="stage-01",
        work_unit_id="unit-01",
        call_id="call-t-1",
        attempt_no=2,
        dispatch_id="disp-t-2",
        outcome="succeeded",
    )
    t2_m = _make_attempt(
        turn_id="turn-02",
        turn_seq=2,
        run_id="run-02",
        stage_id="stage-02",
        work_unit_id="unit-02",
        role_key="generator",
        call_id="call-m-2",
        dispatch_id="disp-m-2",
        call_category="model",
        counts_against_tool_budget=False,
        bound_model="model-a",
        requested_model="model-a",
        reported_model="model-a-r1",
        deployment_verified_version="dep-model-a-v1",
        deployment_evidence_digest=SHA_5,
        seed_sent=42,
        seed_verification="verified",
        generation_params=_gen_params(),
    )
    t2_a1 = _make_attempt(
        turn_id="turn-02",
        turn_seq=2,
        run_id="run-02",
        stage_id="stage-02",
        work_unit_id="unit-02",
        call_id="call-t-2",
        attempt_no=1,
        dispatch_id="disp-t-3",
        outcome="succeeded",
    )
    extra_turn = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "prior_turn_id": "turn-01",
        "goal_id": "goal-cell-01",
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": c5_digests.context_digest([]),
        "input_digest": SHA_1,
        "supplement_count": 0,
        "latest_input_digest": SHA_1,
        "entry_mode": "direct_agent",
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": 2,
        "turn_usage": _usage(charged=1, pending=0, model_calls=1),
        "delivered_run_id": "run-02",
        "delivered_output_revision": 1,
        "delivered_output_digest": SHA_4,
    }
    extra_run = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": "bot-run-02",
        "origin": "standalone",
        "submission_id": None,
        "requested_config": "cfg-a",
        "workflow_profile": "wf-chat-v1",
        "workflow_version": "wf-1.0",
        "evidence_mode": "fixed_evidence",
        "budget_policy": bp,
        "randomness_protocol": "seed_controlled",
        "seed_requested": 42,
        "observation_mode": "observed",
        "progress_state": "terminal",
        "run_status": "succeeded",
        "output_ref": "out-run-02",
        "output_revision": 1,
        "output_digest": SHA_4,
        "usage": _usage(charged=1, pending=0, model_calls=1),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": SHA_1,
        "effective_config_digest": SHA_A,
        "run_receipt_digest": SHA_B,
    }
    extra_stage = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "business_attempt_no": 1,
        "stage_id": "stage-02",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "stage_key": "generate",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": SHA_1,
        "stage_input_digest": SHA_1,
        "stage_output_digest": SHA_4,
        "evidence_digest": SHA_3,
        "evidence_access_digest": SHA_3,
        "prompt_templates": prompt_tpls,
        "prompt_digest": prompt_dig,
        "tool_permissions": ["tool_a"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 2, "backoff": "fixed-100ms"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": "cache-cell-01",
        "dedup_identity": "dedup-cell-01",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "expected_unit_ids": ["unit-02"],
        "expected_units_ref": None,
        "stage_status": "succeeded",
        "aggregation_status": "complete",
        "missing_evidence_reasons": [],
    }
    extra_unit = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "business_attempt_no": 1,
        "stage_id": "stage-02",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-02",
        "unit_index": 0,
        "unit_status": "succeeded",
        "selected_output_status": "unit_output",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": SHA_3,
        "material_ref": "mat-unit-02",
        "checkpoint_ref": "ckpt-02",
        "missing_evidence_reasons": [],
    }
    mt_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[t1_m, t1_a1, t1_a2, t2_m, t2_a1],
        extra_turns=[extra_turn],
        extra_runs=[extra_run],
        extra_stages=[extra_stage],
        extra_units=[extra_unit],
        turn_cap=2,
        scenario_cap=3,
        max_turns=2,
    )
    mt_pack, mt_wit = _bound_witness(mt_pack)
    mt_atts = (
        _make_attestation(
            attestation_id="att-r1", run_id="run-01", subject_id="run-01"
        ),
        _make_attestation(
            attestation_id="att-r2", run_id="run-02", subject_id="run-02"
        ),
    )
    mt_aud = c5_audit.audit_batch(mt_pack, mt_wit, mt_atts)
    assert mt_aud.budget == "verified"
    assert mt_aud.charged == 3
    assert mt_aud.known_failures == 1
    assert mt_aud.admitted is True
    assert not mt_aud.budget_violation
    assert mt_aud.admitted_cells == ("cell-01",)


# ---------------------------------------------------------------------------
# 8. Adversarial regression tests for BLOCKER-1..6 & MAJOR-1..3
# ---------------------------------------------------------------------------


def test_blocker1_witness_digest_and_subfile_hashes() -> None:
    """Tampering witness body or subfile hashes while keeping w_sha fails."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    base_wit = _witness_from_pack(base_pack)
    pack, wit = _bind_real_witness(base_pack, base_wit)
    att = (_make_attestation(),)
    assert c5_audit.audit_batch(pack, wit, att).admitted is True

    # Tamper witness body (change custodian_id) while keeping w_sha intact!
    tampered = dict(wit, custodian_id="custodian-evil-99")
    aud_t = c5_audit.audit_batch(pack, tampered, att)
    assert aud_t.witness_verified is False
    assert aud_t.budget == "unverified"
    assert aud_t.admitted is False
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_t.reasons)

    # Tamper streams_sha256 & sends_sha256
    bad_s_sha = dict(wit, streams_sha256=SHA_F)
    p2, w2 = _bind_real_witness(base_pack, bad_s_sha)
    aud_s = c5_audit.audit_batch(p2, w2, att)
    assert aud_s.witness_verified is False
    assert aud_s.budget == "unverified"
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_s.reasons)

    bad_d_sha = dict(wit, sends_sha256=SHA_F)
    p3, w3 = _bind_real_witness(base_pack, bad_d_sha)
    aud_d = c5_audit.audit_batch(p3, w3, att)
    assert aud_d.witness_verified is False
    assert aud_d.budget == "unverified"
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_d.reasons)

    # Tamper streams_file & sends_file
    bad_sf = dict(
        wit,
        streams_file={
            "filename": "streams.json",
            "byte_length": 1,
            "sha256": SHA_F,
        },
    )
    p4, w4 = _bind_real_witness(base_pack, bad_sf)
    aud_sf = c5_audit.audit_batch(p4, w4, att)
    assert aud_sf.witness_verified is False
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_sf.reasons)

    bad_df = dict(
        wit,
        sends_file={
            "filename": "sends.jsonl",
            "row_count": 99,
            "byte_length": 1,
            "sha256": SHA_F,
        },
    )
    p5, w5 = _bind_real_witness(base_pack, bad_df)
    aud_df = c5_audit.audit_batch(p5, w5, att)
    assert aud_df.witness_verified is False
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_df.reasons)


def test_blocker2_run_usage_order_and_isolation_downgrade() -> None:
    """run.usage mismatch marks run not admitted; r_iso downgrades sibling."""
    pack = _build_single_cell_scenario(observation_mode="observed")
    # Tamper run[0].usage.tool_attempts_charged (1 -> 0) and reseal pack
    m_runs = [c5_audit._thaw(r, "runs[0]") for r in pack.runs]
    m_runs[0]["usage"]["tool_attempts_charged"] = 0
    bad_pack = _seal_bot_pack(
        scenarios=[c5_audit._thaw(x, "s") for x in pack.scenarios],
        turns=[c5_audit._thaw(x, "t") for x in pack.turns],
        runs=m_runs,
        stages=[c5_audit._thaw(x, "st") for x in pack.stages],
        work_units=[c5_audit._thaw(x, "wu") for x in pack.work_units],
        attempts=[c5_audit._thaw(x, "a") for x in pack.attempts],
        events=[c5_audit._thaw(x, "e") for x in pack.events],
        stream_watermarks=[
            c5_audit._thaw(x, "w") for x in pack.manifest["stream_watermarks"]
        ],
    )
    bp, bw = _bind_real_witness(bad_pack, _witness_from_pack(bad_pack))
    aud = c5_audit.audit_batch(bp, bw, (_make_attestation(),))
    assert aud.budget == "unverified"
    assert aud.admitted is False
    assert aud.dispositions["cell-01"]["runs"][0]["admitted"] is False
    assert any(
        r["code"] == "usage_reconciliation_mismatch" for r in aud.reasons
    )

    # 2 runs in one cell: run-01 clean, run-02 has mismatched output_digest
    # attestation -> r_iso=True must downgrade run-01 admitted to False too!
    prompt_tpls = [{"template_id": "tpl-main-v1", "sha256": SHA_6}]
    prompt_dig = c5_digests.prompt_templates_digest(prompt_tpls)
    bpol = _budget_policy(turn_cap=2, scenario_cap=3, max_turns=2)
    t1_m = _make_attempt(
        role_key="generator",
        call_id="call-m-1",
        dispatch_id="disp-m-1",
        call_category="model",
        counts_against_tool_budget=False,
        bound_model="model-a",
        requested_model="model-a",
        reported_model="model-a-r1",
        deployment_verified_version="dep-model-a-v1",
        deployment_evidence_digest=SHA_5,
        seed_sent=42,
        seed_verification="verified",
        generation_params=_gen_params(),
    )
    t1_t = _make_attempt(call_id="call-t-1", dispatch_id="disp-t-1")
    t2_m = _make_attempt(
        turn_id="turn-02",
        turn_seq=2,
        run_id="run-02",
        stage_id="stage-02",
        work_unit_id="unit-02",
        role_key="generator",
        call_id="call-m-2",
        dispatch_id="disp-m-2",
        call_category="model",
        counts_against_tool_budget=False,
        bound_model="model-a",
        requested_model="model-a",
        reported_model="model-a-r1",
        deployment_verified_version="dep-model-a-v1",
        deployment_evidence_digest=SHA_5,
        seed_sent=42,
        seed_verification="verified",
        generation_params=_gen_params(),
    )
    t2_t = _make_attempt(
        turn_id="turn-02",
        turn_seq=2,
        run_id="run-02",
        stage_id="stage-02",
        work_unit_id="unit-02",
        call_id="call-t-2",
        dispatch_id="disp-t-2",
    )
    extra_turn = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "prior_turn_id": "turn-01",
        "goal_id": "goal-cell-01",
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": c5_digests.context_digest([]),
        "input_digest": SHA_1,
        "supplement_count": 0,
        "latest_input_digest": SHA_1,
        "entry_mode": "direct_agent",
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": 2,
        "turn_usage": _usage(charged=1, pending=0, model_calls=1),
        "delivered_run_id": "run-02",
        "delivered_output_revision": 1,
        "delivered_output_digest": SHA_4,
    }
    extra_run = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": "bot-run-02",
        "origin": "standalone",
        "submission_id": None,
        "requested_config": "cfg-a",
        "workflow_profile": "wf-chat-v1",
        "workflow_version": "wf-1.0",
        "evidence_mode": "fixed_evidence",
        "budget_policy": bpol,
        "randomness_protocol": "seed_controlled",
        "seed_requested": 42,
        "observation_mode": "observed",
        "progress_state": "terminal",
        "run_status": "succeeded",
        "output_ref": "out-run-02",
        "output_revision": 1,
        "output_digest": SHA_4,
        "usage": _usage(charged=1, pending=0, model_calls=1),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": SHA_1,
        "effective_config_digest": SHA_A,
        "run_receipt_digest": SHA_B,
    }
    extra_stage = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "business_attempt_no": 1,
        "stage_id": "stage-02",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "stage_key": "generate",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": SHA_1,
        "stage_input_digest": SHA_1,
        "stage_output_digest": SHA_4,
        "evidence_digest": SHA_3,
        "evidence_access_digest": SHA_3,
        "prompt_templates": prompt_tpls,
        "prompt_digest": prompt_dig,
        "tool_permissions": ["tool_a"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 2, "backoff": "fixed-100ms"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": "cache-cell-01",
        "dedup_identity": "dedup-cell-01",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "expected_unit_ids": ["unit-02"],
        "expected_units_ref": None,
        "stage_status": "succeeded",
        "aggregation_status": "complete",
        "missing_evidence_reasons": [],
    }
    extra_unit = {
        "schema_version": 1,
        "experiment_id": "exp-audit-01",
        "cell_id": "cell-01",
        "turn_id": "turn-02",
        "turn_seq": 2,
        "run_id": "run-02",
        "business_attempt_no": 1,
        "stage_id": "stage-02",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-02",
        "unit_index": 0,
        "unit_status": "succeeded",
        "selected_output_status": "unit_output",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": SHA_3,
        "material_ref": "mat-unit-02",
        "checkpoint_ref": "ckpt-02",
        "missing_evidence_reasons": [],
    }
    p2r = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[t1_m, t1_t, t2_m, t2_t],
        extra_turns=[extra_turn],
        extra_runs=[extra_run],
        extra_stages=[extra_stage],
        extra_units=[extra_unit],
    )
    p2r, w2r = _bind_real_witness(p2r, _witness_from_pack(p2r))
    atts_iso = (
        _make_attestation(
            attestation_id="att-r1", run_id="run-01", subject_id="run-01"
        ),
        _make_attestation(
            attestation_id="att-r2-bad",
            run_id="run-02",
            subject_id="run-02",
            output_digest=SHA_F,  # mismatch triggers r_iso!
        ),
    )
    aud_2r = c5_audit.audit_batch(p2r, w2r, atts_iso)
    assert aud_2r.isolated is True
    assert aud_2r.admitted is False
    for rr in aud_2r.dispositions["cell-01"]["runs"]:
        assert rr["admitted"] is False


def test_blocker3_scenario_level_events_and_rerank_degraded() -> None:
    """Scenario/turn-level drift, handover, & rerank_degraded block admit."""
    att = (_make_attestation(),)
    # Scenario-level drift_detected (run_id=None)
    p_drift = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                subject_kind="scenario",
                subject_id="cell-01",
                run_id=None,
                role_key=None,
                dispatch_id=None,
                event_type="drift_detected",
                reason_code="deployment_drift",
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                causal_refs=["evt-01"],
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
        ],
    )
    p_drift, w_drift = _bind_real_witness(p_drift, _witness_from_pack(p_drift))
    aud_d = c5_audit.audit_batch(p_drift, w_drift, att)
    assert aud_d.admitted is False
    assert aud_d.dispositions["cell-01"]["evidence_levels"]["recovery"] == (
        "missing_material"
    )
    assert any(r["code"] == "drift_detected" for r in aud_d.reasons)

    # Scenario-level handover (run_id=None) without recovery attestation
    p_ho = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                subject_kind="scenario",
                subject_id="cell-01",
                run_id=None,
                role_key=None,
                dispatch_id=None,
                event_type="handover",
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                causal_refs=["evt-01"],
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
        ],
    )
    p_ho, w_ho = _bind_real_witness(p_ho, _witness_from_pack(p_ho))
    aud_ho = c5_audit.audit_batch(p_ho, w_ho, att)
    assert aud_ho.admitted is False
    assert aud_ho.dispositions["cell-01"]["evidence_levels"]["recovery"] != (
        "not_applicable"
    )
    assert any(r["code"] == "recovery_unverified" for r in aud_ho.reasons)

    # rerank_degraded event on run/turn
    p_rr = _build_single_cell_scenario(
        observation_mode="observed",
        events=[
            _make_event(
                seq=1,
                event_id="evt-01",
                subject_kind="turn",
                subject_id="turn-01",
                run_id=None,
                role_key=None,
                dispatch_id=None,
                event_type="rerank_degraded",
                reason_code="reranker_timeout",
            ),
            _make_event(
                seq=2,
                event_id="evt-02",
                causal_refs=["evt-01"],
                subject_id="disp-tool-1",
                dispatch_id="disp-tool-1",
            ),
        ],
    )
    p_rr, w_rr = _bind_real_witness(p_rr, _witness_from_pack(p_rr))
    aud_rr = c5_audit.audit_batch(p_rr, w_rr, att)
    assert aud_rr.admitted is False
    assert aud_rr.dispositions["cell-01"]["evidence_levels"]["rerank"] == (
        "missing_material"
    )
    assert any(r["code"] == "rerank_degraded" for r in aud_rr.reasons)


def test_blocker4_witness_required_executor_and_observation() -> None:
    """Omitting witness executor_repo/observation_id or null send fails."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    att = (_make_attestation(),)

    for omit_key in ("executor_repo", "observation_id"):
        w = _witness_from_pack(base_pack)
        del w[omit_key]
        bp, bw = _bind_real_witness(base_pack, w)
        aud = c5_audit.audit_batch(bp, bw, att)
        assert aud.witness_verified is False
        assert aud.budget == "unverified"
        assert aud.admitted is False
        assert any(
            r["path"] == f"witness.{omit_key}" for r in aud.reasons
        )

    # Explicit null executor_repo on send rejected with AuditError
    w_null = _witness_from_pack(base_pack)
    w_null["sends"][0]["executor_repo"] = None
    with pytest.raises(c5_audit.AuditError) as exc_null:
        c5_audit.audit_batch(base_pack, w_null, att)
    assert exc_null.value.code == "invalid_format"
    assert exc_null.value.path == "witness.sends[0].executor_repo"


def test_blocker5_seq_mirror_full_fields_and_lower_bound() -> None:
    """Seq bounds, 3-way mirror conflict, join fields, conservative lower."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    att = (_make_attestation(),)

    # (a) send.seq > last_seq -> stream_seq_out_of_range
    w_seq = _witness_from_pack(base_pack)
    w_seq["sends"][1]["seq"] = 5  # last_seq == 1
    p1, w1 = _bind_real_witness(base_pack, w_seq)
    aud_seq = c5_audit.audit_batch(p1, w1, att)
    assert aud_seq.budget == "unverified"
    assert any(r["code"] == "stream_seq_out_of_range" for r in aud_seq.reasons)

    # (b) M control witness stream seq gap (last_seq=2, only seq=1 present)
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    gap_wit = copy.deepcopy(m_wit)
    gap_wit["stream_directory"][0]["last_seq"] = 2
    gap_wit["sends"][0]["seq"] = 1
    aud_gap = c5_audit.audit_control(m_man, m_cells, gap_wit)
    assert aud_gap.budget == "unverified"
    assert any(r["code"] == "witness_stream_seq_gap" for r in aud_gap.reasons)

    # (c) 3-way mirror where obs[0].run_id=None, obs[1]=run-01, obs[2]=run-02
    w_m3 = _witness_from_pack(base_pack)
    t_row = next(
        s for s in w_m3["sends"] if s["dispatch_id"] == "disp-tool-1"
    )
    m0 = dict(t_row, run_id=None, observer_point="obs_a")
    m1 = dict(t_row, run_id="run-01", observer_point="obs_b")
    m2 = dict(t_row, run_id="run-02", observer_point="obs_c")
    w_m3["sends"] = [
        s for s in w_m3["sends"] if s["dispatch_id"] != "disp-tool-1"
    ] + [m0, m1, m2]
    p3, w3 = _bind_real_witness(base_pack, w_m3)
    aud_m3 = c5_audit.audit_batch(p3, w3, att)
    assert aud_m3.isolated is True
    assert aud_m3.budget == "unverified"

    # (d) Same dispatch_id request_digest conflict between pack & witness
    w_rd = _witness_from_pack(base_pack)
    for s in w_rd["sends"]:
        if s["dispatch_id"] == "disp-tool-1":
            s["request_digest"] = SHA_F
    p4, w4 = _bind_real_witness(base_pack, w_rd)
    aud_rd = c5_audit.audit_batch(p4, w4, att)
    assert aud_rd.isolated is True
    assert aud_rd.budget == "unverified"
    assert any(r["code"] == "settlement_conflict" for r in aud_rd.reasons)

    # (e) Conservative charged_lower_bound when pack tampers counts=False
    # while independent witness says counts_against_tool_budget=True & sent
    p_lie = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-model-1",
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                call_id="call-tool-1",
                dispatch_id="disp-tool-1",
                call_category="tool",
                counts_against_tool_budget=False,  # pack lies!
                dispatch_confirmation="confirmed_sent",
                outcome="succeeded",
            ),
        ],
    )
    w_truth = _witness_from_pack(p_lie)
    for s in w_truth["sends"]:
        if s["dispatch_id"] == "disp-tool-1":
            s["counts_against_tool_budget"] = True
    w_truth["zero_call_cells"] = []
    p5, w5 = _bind_real_witness(p_lie, w_truth)
    aud_lie = c5_audit.audit_batch(p5, w5, att)
    assert aud_lie.isolated is True
    assert aud_lie.budget == "unverified"
    assert aud_lie.charged_lower_bound == 1

    # (f) Both cells in cross_cell_stream receive explicit reasons
    c1 = _build_single_cell_scenario(
        cell_id="cell-01", progress_state="not_run"
    )
    c2 = _build_single_cell_scenario(
        cell_id="cell-02", progress_state="not_run"
    )
    p_2c = _seal_bot_pack(
        scenarios=[
            c5_audit._thaw(c1.scenarios[0], "s1"),
            c5_audit._thaw(c2.scenarios[0], "s2"),
        ],
        turns=[],
        runs=[],
        stages=[],
        work_units=[],
        attempts=[],
        events=[],
        stream_watermarks=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "s-1",
                "last_seq": 0,
            },
            {
                "cell_id": "cell-02",
                "producer_id": "bot-worker-1",
                "stream_id": "s-2",
                "last_seq": 0,
            },
        ],
    )
    w_xcs = _witness_from_pack(
        p_2c,
        stream_directory_override=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "s-shared",
                "last_seq": 0,
            },
            {
                "cell_id": "cell-02",
                "producer_id": "bot-worker-1",
                "stream_id": "s-shared",
                "last_seq": 0,
            },
        ],
    )
    p6, w6 = _bind_real_witness(p_2c, w_xcs)
    aud_xcs = c5_audit.audit_batch(p6, w6, ())
    assert aud_xcs.isolated is True
    assert any(
        r["code"] == "cross_cell_stream"
        for r in aud_xcs.dispositions["cell-01"]["reasons"]
    )
    assert any(
        r["code"] == "cross_cell_stream"
        for r in aud_xcs.dispositions["cell-02"]["reasons"]
    )


def test_blocker6_seven_dimension_bypass_closures() -> None:
    """Close all 7-dim attestation, isolation, service, & output bypasses."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    p0, w0 = _bind_real_witness(base_pack, _witness_from_pack(base_pack))

    # (a) Deployment attestation providing ONLY version (no digest) -> fail
    half_dep = _make_attestation(deployment_evidence_digest=None)
    aud_hd = c5_audit.audit_batch(p0, w0, (half_dep,))
    assert aud_hd.admitted is False
    assert aud_hd.dispositions["cell-01"]["evidence_levels"]["deployment"] == (
        "digest_only"
    )

    # (b) Bot database/nl2sql attempt requires service + data_snapshot proof
    db_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-model-1",
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                call_id="call-db-1",
                dispatch_id="disp-db-1",
                call_category="nl2sql",
                service_version=None,
                data_snapshot_version=None,
            ),
        ],
    )
    pdb, wdb = _bind_real_witness(db_pack, _witness_from_pack(db_pack))
    aud_db = c5_audit.audit_batch(pdb, wdb, (_make_attestation(),))
    assert aud_db.admitted is False
    assert aud_db.dispositions["cell-01"]["evidence_levels"]["deployment"] == (
        "missing_material"
    )

    # (c) Controlled experiment with cache_policy=None, dedup_policy=None
    # MUST still require independent isolation proof!
    nocache_pack = _build_single_cell_scenario(
        observation_mode="observed",
        cache_policy=None,
        cache_identity=None,
        dedup_policy=None,
        dedup_identity=None,
    )
    pnc, wnc = _bind_real_witness(
        nocache_pack, _witness_from_pack(nocache_pack)
    )
    aud_nc = c5_audit.audit_batch(
        pnc, wnc, (_make_attestation(isolation_verified=None),)
    )
    assert aud_nc.admitted is False
    assert any(r["code"] == "isolation_unverified" for r in aud_nc.reasons)

    # (d) Attestation with run_id=None MUST NOT verify run-level dimensions
    null_run_att = _make_attestation(
        run_id=None, subject_kind="cell", subject_id="cell-01"
    )
    aud_nr = c5_audit.audit_batch(p0, w0, (null_run_att,))
    assert aud_nr.admitted is False

    # (e) Stage evidence_digest mismatch on attestation -> isolated & rejected
    bad_ev_att = _make_attestation(evidence_digest=SHA_F)
    aud_ev = c5_audit.audit_batch(p0, w0, (bad_ev_att,))
    assert aud_ev.isolated is True
    assert aud_ev.admitted is False

    # (f) Turn delivered_output_digest mismatch -> isolated & rejected
    m_turns = [c5_audit._thaw(t, "t") for t in base_pack.turns]
    m_turns[0]["delivered_output_digest"] = SHA_F
    p_deliv = _seal_bot_pack(
        scenarios=[c5_audit._thaw(x, "s") for x in base_pack.scenarios],
        turns=m_turns,
        runs=[c5_audit._thaw(x, "r") for x in base_pack.runs],
        stages=[c5_audit._thaw(x, "st") for x in base_pack.stages],
        work_units=[c5_audit._thaw(x, "wu") for x in base_pack.work_units],
        attempts=[c5_audit._thaw(x, "a") for x in base_pack.attempts],
        events=[c5_audit._thaw(x, "e") for x in base_pack.events],
        stream_watermarks=[
            c5_audit._thaw(x, "w")
            for x in base_pack.manifest["stream_watermarks"]
        ],
    )
    p_deliv, w_deliv = _bind_real_witness(
        p_deliv, _witness_from_pack(p_deliv)
    )
    aud_dlv = c5_audit.audit_batch(p_deliv, w_deliv, (_make_attestation(),))
    assert aud_dlv.isolated is True
    assert aud_dlv.admitted is False
    assert any(
        r["code"] == "delivered_output_mismatch" for r in aud_dlv.reasons
    )

    # (g) M control: half deployment att (service_version only) -> fail
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    half_m_att = _make_attestation(
        attestation_id="matt-half",
        custodian_id="m-custodian-verify-01",
        experiment_id="exp-audit-m-01",
        executor_repo="manuscript",
        batch_id="batch-m-01",
        cell_id="cell-m-01",
        run_id="mrun-01",
        subject_kind="run",
        subject_id="mrun-01",
        output_revision=None,
        output_version="out-v1",
        deployment_verified_version=None,
        deployment_evidence_digest=None,
        service_version="nl2sql-svc-1.0",
        data_snapshot_version=None,  # missing!
        seed_verified=None,
        seed_sent=None,
        isolation_verified=None,
    )
    aud_mh = c5_audit.audit_control(m_man, m_cells, m_wit, (half_m_att,))
    assert aud_mh.admitted is False
    assert aud_mh.dispositions["cell-m-01"]["evidence_levels"][
        "deployment"
    ] == "digest_only"

    # (h) M control explicit recovery_verified=False refutes admission
    refute_m = dict(
        half_m_att,
        attestation_id="matt-refute",
        data_snapshot_version="db-snap-2026-12",
        recovery_verified=False,
    )
    aud_mr = c5_audit.audit_control(m_man, m_cells, m_wit, (refute_m,))
    assert aud_mr.admitted is False
    assert any(r["code"] == "recovery_unverified" for r in aud_mr.reasons)


def test_major1_major2_major3_timestamps_scopes_and_malformed_inputs() -> None:
    """finished_ts/ended_ts cutoff, scope downgrade, NaN/surrogate, bot_*."""
    # (a) Bot finished_ts > cutoff_ts -> post_cutoff_activity
    late_fin_pack = _build_single_cell_scenario(
        observation_mode="observed",
        attempts=[
            _make_attempt(
                role_key="generator",
                call_id="call-model-1",
                dispatch_id="disp-model-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
                started_ts="2026-12-20T10:04:59.000Z",
                finished_ts="2026-12-20T10:05:01.000Z",  # > 10:05:00 cutoff!
            ),
            _make_attempt(call_id="call-tool-1", dispatch_id="disp-tool-1"),
        ],
    )
    plf, wlf = _bind_real_witness(
        late_fin_pack, _witness_from_pack(late_fin_pack)
    )
    aud_lf = c5_audit.audit_batch(plf, wlf, (_make_attestation(),))
    assert aud_lf.budget == "unverified"
    assert any(r["code"] == "post_cutoff_activity" for r in aud_lf.reasons)

    # (b) M ended_ts > cutoff_ts -> post_cutoff_activity
    m_late, m_lcells, m_lwit = _build_control_batch(
        observation_mode="observed",
        attempts=[
            {
                "call_id": "m-call-01",
                "attempt_no": 1,
                "dispatch_id": "m-disp-01",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "error_reason": None,
                "started_ts": "2026-12-20T10:04:59.000Z",
                "ended_ts": "2026-12-20T10:05:01.000Z",  # > 10:05:00 cutoff!
            }
        ],
    )
    aud_ml = c5_audit.audit_control(m_late, m_lcells, m_lwit)
    assert aud_ml.budget == "unverified"
    assert any(r["code"] == "post_cutoff_activity" for r in aud_ml.reasons)

    # (c) metadata_only / redacted NEVER yields raw_recomputed
    p0, w0 = _bind_real_witness(
        _build_single_cell_scenario(observation_mode="observed"),
        _witness_from_pack(
            _build_single_cell_scenario(observation_mode="observed")
        ),
    )
    meta_att = _make_attestation(
        source_origin="raw_recomputation",
        verification_method="raw_recomputed",
        visible_scope="metadata_only",
    )
    aud_meta = c5_audit.audit_batch(p0, w0, (meta_att,))
    lvls = aud_meta.dispositions["cell-01"]["evidence_levels"]
    assert lvls["deployment"] != "raw_recomputed"
    assert lvls["materials"] == "digest_only"

    # (d) expires_ts <= issued_ts -> attestation_invalid_validity_window
    bad_win = _make_attestation(
        issued_ts="2026-12-22T00:00:00.000Z",
        expires_ts="2026-12-21T00:00:00.000Z",
    )
    aud_bw = c5_audit.audit_batch(p0, w0, (bad_win,))
    assert aud_bw.admitted is False
    assert any(
        r["code"] == "attestation_invalid_validity_window"
        for r in aud_bw.reasons
    )

    # (e) zero_call_proofs verified=False overrides zero_call_cells
    p_nr = _build_single_cell_scenario(progress_state="not_run")
    w_zconf = _witness_from_pack(p_nr, zero_call_cells=["cell-01"])
    w_zconf["zero_call_proofs"] = [
        {
            "cell_id": "cell-01",
            "verified": False,
            "proof_digest": SHA_1,
            "cutoff_ts": p_nr.manifest["cutoff_ts"],
        }
    ]
    p_nr, w_zconf = _bind_real_witness(p_nr, w_zconf)
    aud_zc = c5_audit.audit_batch(p_nr, w_zconf, ())
    assert aud_zc.budget == "unverified"
    assert aud_zc.isolated is True

    # (f) NaN / Infinity / unpaired surrogate \ud800 rejected with AuditError
    bad_surr = dict(w0, witness_ref="wit-\ud800-bad")
    with pytest.raises(c5_audit.AuditError) as exc_surr:
        c5_audit.audit_batch(p0, bad_surr, ())
    assert exc_surr.value.code == "invalid_format"
    assert exc_surr.value.__cause__ is None

    bad_nan = dict(w0, schema_version=float("nan"))
    with pytest.raises(c5_audit.AuditError) as exc_nan:
        c5_audit.audit_batch(p0, bad_nan, ())
    assert exc_nan.value.code == "invalid_format"

    # (g) bot_run_id rejected in manifest, cells[0], AND witness for M
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    with pytest.raises(c5_audit.AuditError) as e_bm:
        c5_audit.audit_control(
            dict(m_man, bot_run_id="b1"), m_cells, m_wit
        )
    assert e_bm.value.code == "forbidden_bot_field"

    bad_cell = dict(c5_audit._thaw(m_cells[0], "c"), bot_run_id="b1")
    with pytest.raises(c5_audit.AuditError) as e_bc:
        c5_audit.audit_control(m_man, (bad_cell,), m_wit)
    assert e_bc.value.code == "forbidden_bot_field"


@pytest.mark.parametrize(
    ("field", "bad_val", "expected_code"),
    [
        ("call_category", "database", "settlement_conflict"),
        ("outcome", "failed", "settlement_conflict"),
        ("dispatch_confirmation", "proved_unsent", "settlement_conflict"),
        ("call_id", "call-other-99", "dispatch_owner_conflict"),
        ("attempt_no", 2, "dispatch_owner_conflict"),
        ("request_digest", SHA_F, "settlement_conflict"),
    ],
)
def test_major3_same_dispatch_all_field_conflicts_and_infinity(
    field: str, bad_val: Any, expected_code: str
) -> None:
    """Every key field conflict on same dispatch_id isolates; reject Inf."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    wit = _witness_from_pack(base_pack)
    for s in wit["sends"]:
        if s["dispatch_id"] == "disp-tool-1":
            s[field] = bad_val
    bp, bw = _bind_real_witness(base_pack, wit)
    aud = c5_audit.audit_batch(bp, bw, (_make_attestation(),))
    assert aud.isolated is True
    assert aud.budget == "unverified"
    assert aud.admitted is False
    assert any(r["code"] == expected_code for r in aud.reasons)

    for inf_val in (float("inf"), float("-inf")):
        bad_inf = dict(bw, schema_version=inf_val)
        with pytest.raises(c5_audit.AuditError) as exc_inf:
            c5_audit.audit_batch(bp, bad_inf, ())
        assert exc_inf.value.code == "invalid_format"
        assert exc_inf.value.__cause__ is None


def test_major2_isolation_reuse_conflicting_atts_events_and_zero_call() -> (
    None
):
    """Cross-cell cache reuse, pass+refute downgrade, events, proved_unsent."""
    # (a) Cross-cell cache_identity & dedup_identity reuse -> rejected
    c1 = _build_single_cell_scenario(
        cell_id="cell-01",
        observation_mode="observed",
        cache_identity="shared-cache-01",
        dedup_identity="shared-dedup-01",
        attempts=[
            _make_attempt(
                cell_id="cell-01",
                run_id="run-01",
                stage_id="stage-01",
                work_unit_id="unit-01",
                role_key="generator",
                call_id="call-m-1",
                dispatch_id="disp-m-1",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                cell_id="cell-01",
                run_id="run-01",
                stage_id="stage-01",
                work_unit_id="unit-01",
                call_id="call-t-1",
                dispatch_id="disp-t-1",
            ),
        ],
        events=[
            _make_event(
                cell_id="cell-01",
                stream_id="stream-01",
                seq=1,
                event_id="evt-c1-1",
                subject_id="disp-t-1",
                dispatch_id="disp-t-1",
            )
        ],
        stream_watermarks=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 1,
            }
        ],
    )
    c2 = _build_single_cell_scenario(
        cell_id="cell-02",
        observation_mode="observed",
        cache_identity="shared-cache-01",
        dedup_identity="shared-dedup-01",
        attempts=[
            _make_attempt(
                cell_id="cell-02",
                run_id="run-01",
                stage_id="stage-01",
                work_unit_id="unit-01",
                role_key="generator",
                call_id="call-m-2",
                dispatch_id="disp-m-2",
                call_category="model",
                counts_against_tool_budget=False,
                bound_model="model-a",
                requested_model="model-a",
                reported_model="model-a-r1",
                deployment_verified_version="dep-model-a-v1",
                deployment_evidence_digest=SHA_5,
                seed_sent=42,
                seed_verification="verified",
                generation_params=_gen_params(),
            ),
            _make_attempt(
                cell_id="cell-02",
                run_id="run-01",
                stage_id="stage-01",
                work_unit_id="unit-01",
                call_id="call-t-2",
                dispatch_id="disp-t-2",
            ),
        ],
        events=[
            _make_event(
                cell_id="cell-02",
                stream_id="stream-02",
                seq=1,
                event_id="evt-c2-1",
                subject_id="disp-t-2",
                dispatch_id="disp-t-2",
            )
        ],
        stream_watermarks=[
            {
                "cell_id": "cell-02",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-02",
                "last_seq": 1,
            }
        ],
    )
    p_reuse = _seal_bot_pack(
        scenarios=[
            c5_audit._thaw(c1.scenarios[0], "s1"),
            c5_audit._thaw(c2.scenarios[0], "s2"),
        ],
        turns=[
            c5_audit._thaw(c1.turns[0], "t1"),
            c5_audit._thaw(c2.turns[0], "t2"),
        ],
        runs=[
            c5_audit._thaw(c1.runs[0], "r1"),
            c5_audit._thaw(c2.runs[0], "r2"),
        ],
        stages=[
            c5_audit._thaw(c1.stages[0], "st1"),
            c5_audit._thaw(c2.stages[0], "st2"),
        ],
        work_units=[
            c5_audit._thaw(c1.work_units[0], "wu1"),
            c5_audit._thaw(c2.work_units[0], "wu2"),
        ],
        attempts=[
            c5_audit._thaw(a, "a") for a in (*c1.attempts, *c2.attempts)
        ],
        events=[c5_audit._thaw(e, "e") for e in (*c1.events, *c2.events)],
        stream_watermarks=[
            c5_audit._thaw(w, "w")
            for w in (
                *c1.manifest["stream_watermarks"],
                *c2.manifest["stream_watermarks"],
            )
        ],
    )
    w_reuse = _witness_from_pack(p_reuse)
    for s in w_reuse["sends"]:
        s["stream_id"] = (
            "stream-01" if s["cell_id"] == "cell-01" else "stream-02"
        )
    p_reuse, w_reuse = _bind_real_witness(p_reuse, w_reuse)
    aud_reuse = c5_audit.audit_batch(
        p_reuse,
        w_reuse,
        (
            _make_attestation(attestation_id="att-c1", cell_id="cell-01"),
            _make_attestation(attestation_id="att-c2", cell_id="cell-02"),
        ),
    )
    assert aud_reuse.admitted is False
    for cid in ("cell-01", "cell-02"):
        assert aud_reuse.dispositions[cid]["evidence_levels"]["isolation"] == (
            "missing_material"
        )
        assert any(
            r["code"] == "isolation_identity_reused"
            for r in aud_reuse.dispositions[cid]["reasons"]
        )

    # (b) Conflicting pass + refute attestations downgrade evidence_levels
    p0, w0 = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed")
    )
    pass_and_refute = (
        _make_attestation(
            attestation_id="att-pass",
            seed_verified=True,
            isolation_verified=True,
        ),
        _make_attestation(
            attestation_id="att-refute",
            seed_verified=False,
            isolation_verified=False,
        ),
    )
    aud_pr = c5_audit.audit_batch(p0, w0, pass_and_refute)
    assert aud_pr.admitted is False
    pr_lvls = aud_pr.dispositions["cell-01"]["evidence_levels"]
    assert pr_lvls["seed"] == "missing_material"
    assert pr_lvls["isolation"] == "missing_material"

    # (c) Omitting output_version / output_revision on attestation fails
    no_ver_bot = _make_attestation(output_revision=None, output_version=None)
    aud_nvb = c5_audit.audit_batch(p0, w0, (no_ver_bot,))
    assert aud_nvb.admitted is False
    assert any(
        r["code"] == "missing_output_version" for r in aud_nvb.reasons
    )

    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    no_ver_m = _make_attestation(
        attestation_id="matt-nover",
        custodian_id="m-custodian-verify-01",
        experiment_id="exp-audit-m-01",
        executor_repo="manuscript",
        batch_id="batch-m-01",
        cell_id="cell-m-01",
        run_id="mrun-01",
        subject_kind="run",
        subject_id="mrun-01",
        output_revision=None,
        output_version=None,
        deployment_verified_version=None,
        deployment_evidence_digest=None,
        service_version="nl2sql-svc-1.0",
        data_snapshot_version="db-snap-2026-12",
        seed_verified=None,
        seed_sent=None,
        isolation_verified=None,
    )
    aud_nvm = c5_audit.audit_control(m_man, m_cells, m_wit, (no_ver_m,))
    assert aud_nvm.admitted is False
    assert any(
        r["code"] == "missing_output_version" for r in aud_nvm.reasons
    )

    # (d) policy_deviation_codes non-empty blocks admission
    dev_att = _make_attempt(call_id="call-tool-1", dispatch_id="disp-tool-1")
    dev_att["policy_deviation_codes"] = ["tool_policy_override"]
    p_dev, w_dev = _bound_witness(
        _build_single_cell_scenario(
            observation_mode="observed",
            attempts=[
                _make_attempt(
                    role_key="generator",
                    call_id="call-model-1",
                    dispatch_id="disp-model-1",
                    call_category="model",
                    counts_against_tool_budget=False,
                    bound_model="model-a",
                    requested_model="model-a",
                    reported_model="model-a-r1",
                    deployment_verified_version="dep-model-a-v1",
                    deployment_evidence_digest=SHA_5,
                    seed_sent=42,
                    seed_verification="verified",
                    generation_params=_gen_params(),
                ),
                dev_att,
            ],
        )
    )
    aud_dev = c5_audit.audit_batch(p_dev, w_dev, (_make_attestation(),))
    assert aud_dev.admitted is False
    assert any(r["code"] == "policy_deviation" for r in aud_dev.reasons)

    # (e) send_unknown + budget_settled conflict & confirmed >= settled
    p_ev1, w_ev1 = _bound_witness(
        _build_single_cell_scenario(
            observation_mode="observed",
            progress_state="awaiting_reconciliation",
            terminal_status=None,
            run_status="unknown",
            attempts=[
                _make_attempt(
                    call_id="call-unk",
                    dispatch_id="disp-unk",
                    dispatch_confirmation="send_unknown",
                    outcome="unknown",
                    response_digest=None,
                    finished_ts=None,
                )
            ],
            events=[
                _make_event(
                    seq=1,
                    event_id="evt-1",
                    event_type="budget_reserved",
                    subject_id="disp-unk",
                    dispatch_id="disp-unk",
                ),
                _make_event(
                    seq=2,
                    event_id="evt-2",
                    event_type="budget_settled",
                    causal_refs=["evt-1"],
                    subject_id="disp-unk",
                    dispatch_id="disp-unk",
                ),
            ],
        )
    )
    aud_ev1 = c5_audit.audit_batch(p_ev1, w_ev1, (_make_attestation(),))
    assert aud_ev1.isolated is True
    assert any(r["code"] == "settlement_conflict" for r in aud_ev1.reasons)

    p_ev2, w_ev2 = _bound_witness(
        _build_single_cell_scenario(
            observation_mode="observed",
            events=[
                _make_event(
                    seq=1,
                    event_id="evt-1",
                    event_type="budget_reserved",
                    subject_id="disp-tool-1",
                    dispatch_id="disp-tool-1",
                ),
                _make_event(
                    seq=2,
                    event_id="evt-2",
                    event_type="budget_settled",
                    causal_refs=["evt-1"],
                    subject_id="disp-tool-1",
                    dispatch_id="disp-tool-1",
                ),
                _make_event(
                    seq=3,
                    event_id="evt-3",
                    event_type="dispatch_confirmed",
                    causal_refs=["evt-2"],
                    subject_id="disp-tool-1",
                    dispatch_id="disp-tool-1",
                ),
            ],
        )
    )
    aud_ev2 = c5_audit.audit_batch(p_ev2, w_ev2, (_make_attestation(),))
    assert aud_ev2.budget == "unverified"
    assert any(
        r["code"] == "causal_order_violation" for r in aud_ev2.reasons
    )

    # (f) proved_unsent-only matched cell on Bot & M -> budget verified
    p_pu, w_pu = _bound_witness(
        _build_single_cell_scenario(
            observation_mode="observed",
            attempts=[
                _make_attempt(
                    call_id="call-unsent",
                    dispatch_id="disp-unsent",
                    dispatch_confirmation="proved_unsent",
                    outcome="failed",
                    response_digest=None,
                    error_code="blocked_pre_send",
                )
            ],
            events=[
                _make_event(
                    seq=1,
                    event_id="evt-pu-1",
                    event_type="budget_reserved",
                    subject_id="disp-unsent",
                    dispatch_id="disp-unsent",
                ),
                _make_event(
                    seq=2,
                    event_id="evt-pu-2",
                    event_type="budget_released",
                    causal_refs=["evt-pu-1"],
                    subject_id="disp-unsent",
                    dispatch_id="disp-unsent",
                ),
            ],
        ),
        zero_call_cells=[],
    )
    aud_pu = c5_audit.audit_batch(p_pu, w_pu, ())
    assert aud_pu.budget == "verified"
    assert aud_pu.charged == 0
    assert "cell-01" in aud_pu.zero_call_verified_cells
    assert not any(
        r["code"] == "missing_zero_call_proof" for r in aud_pu.reasons
    )

    m_pu, c_pu, w_mpu = _build_control_batch(
        observation_mode="observed",
        terminal_status="failed",
        attempts=[
            {
                "call_id": "m-call-pu",
                "attempt_no": 1,
                "dispatch_id": "m-disp-pu",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "proved_unsent",
                "outcome": "failed",
                "request_digest": SHA_1,
                "response_digest": None,
                "error_reason": "blocked",
                "started_ts": "2026-12-20T10:00:00.000Z",
                "ended_ts": "2026-12-20T10:00:01.000Z",
            }
        ],
        witness_zero_call_cells=[],
    )
    aud_mpu = c5_audit.audit_control(m_pu, c_pu, w_mpu)
    assert aud_mpu.budget == "verified"
    assert aud_mpu.charged == 0
    assert "cell-m-01" in aud_mpu.zero_call_verified_cells

    # (g) Non-not_run cell with 0 runs gets explicit no_executed_run reason
    p_nr0 = _build_single_cell_scenario(progress_state="not_run")
    sc0 = c5_audit._thaw(p_nr0.scenarios[0], "s")
    sc0["progress_state"] = "paused"
    sc0["stop_or_unrun_reason"] = None
    p_zero_runs = _seal_bot_pack(
        scenarios=[sc0],
        turns=[],
        runs=[],
        stages=[],
        work_units=[],
        attempts=[],
        events=[],
        stream_watermarks=[
            c5_audit._thaw(w, "w")
            for w in p_nr0.manifest["stream_watermarks"]
        ],
    )
    p_zr, w_zr = _bound_witness(p_zero_runs)
    aud_zr = c5_audit.audit_batch(p_zr, w_zr, ())
    assert aud_zr.admitted is False
    assert any(
        r["code"] == "no_executed_run"
        for r in aud_zr.dispositions["cell-01"]["reasons"]
    )


def test_major2_minor3_control_multiturn_revision_and_audit_digest() -> None:
    """Control multi-turn turn_tool_cap, rev>1 checks, & audit_digest."""
    # (a) Multi-turn control cell: turn_seq=2, turn_cap=2, scenario_cap=3
    cell_spec = {
        "experiment_id": "exp-mt-01",
        "executor_repo": "manuscript",
        "cell_id": "cell-mt-01",
        "scenario_id": "sc-mt-01",
        "question_id": "q-mt-01",
        "replicate_id": "rep-1",
        "arm_id": "arm-m-nl2sql",
        "input_variant": "original",
        "budget_policy": _budget_policy(
            turn_cap=2, scenario_cap=3, max_turns=2
        ),
    }
    mt_attempts = [
        {
            "call_id": f"m-call-{i}",
            "attempt_no": 1,
            "dispatch_id": f"m-disp-{i}",
            "call_category": "nl2sql",
            "counts_against_tool_budget": True,
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "request_digest": SHA_1,
            "response_digest": SHA_2,
            "error_reason": None,
            "started_ts": f"2026-12-20T10:00:0{i}.000Z",
            "ended_ts": f"2026-12-20T10:00:0{i}.500Z",
        }
        for i in (1, 2, 3)
    ]
    mt_streams = [
        {
            "cell_id": "cell-mt-01",
            "producer_id": "m-nl2sql-worker-1",
            "stream_id": "stream-mt-01",
            "last_seq": 3,
        }
    ]
    rec = c5_data.record_control(
        cell_spec,
        {
            "observation_mode": "observed",
            "progress_state": "terminal",
            "terminal_status": "succeeded",
            "stop_or_unrun_reason": None,
            "turn_id": "mturn-02",
            "turn_seq": 2,
            "run_id": "mrun-01",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "output_version": "out-v1",
            "output_digest": SHA_4,
            "input_digest": SHA_1,
            "service_version": "nl2sql-svc-1.0",
            "data_snapshot_version": "db-snap-2026-12",
            "truncated": False,
            "full_result_verified": True,
            "auth_calls": 1,
            "attempts": mt_attempts,
            "streams": mt_streams,
            "material_refs": [],
            "saved_evaluation_ref": SHA_5,
        },
    )

    def _seal_mt(turn_seqs: tuple[int, int, int]) -> c5_audit.Audit:
        w_sends = [
            {
                "schema_version": 1,
                "experiment_id": "exp-mt-01",
                "batch_id": "batch-mt-01",
                "executor_repo": "manuscript",
                "cell_id": "cell-mt-01",
                "run_id": "mrun-01",
                "turn_id": f"mturn-0{tseq}",
                "turn_seq": tseq,
                "producer_id": "m-nl2sql-worker-1",
                "stream_id": "stream-mt-01",
                "seq": idx,
                "dispatch_id": att["dispatch_id"],
                "call_id": att["call_id"],
                "attempt_no": 1,
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "ts": att["started_ts"],
            }
            for idx, (att, tseq) in enumerate(
                zip(mt_attempts, turn_seqs), start=1
            )
        ]
        wit = {
            "schema_version": 1,
            "witness_kind": c5_control.WITNESS_KIND,
            "custodian_id": "m-custodian-egress-01",
            "source_origin": "independent_egress_custodian",
            "experiment_id": "exp-mt-01",
            "batch_id": "batch-mt-01",
            "observation_id": "obs-mt-01",
            "executor_repo": "manuscript",
            "witness_ref": "mwit-mt-01",
            "cutoff_ts": "2026-12-20T10:05:00.000Z",
            "boundary_clear": True,
            "boundary_status": "closed",
            "observed_dispatches": [a["dispatch_id"] for a in mt_attempts],
            "stream_directory": mt_streams,
            "zero_call_cells": [],
            "sends": w_sends,
        }
        w_sha = audit_common.sha256_bytes(
            audit_common.canonical_json_bytes(wit) + b"\n"
        )
        wit["witness_manifest_sha256"] = w_sha
        sealed = c5_data.seal_controls(
            (rec,),
            {
                "experiment_id": "exp-mt-01",
                "batch_id": "batch-mt-01",
                "observation_id": "obs-mt-01",
                "executor_repo": "manuscript",
                "witness_ref": "mwit-mt-01",
                "witness_manifest_sha256": w_sha,
                "custodian_id": "m-custodian-egress-01",
                "cutoff_ts": "2026-12-20T10:05:00.000Z",
            },
            meta={
                "plan_version": "plan-m-v1",
                "plan_digest": SHA_B,
                "projection_digest": SHA_C,
                "holder_ref": "m-holder-01",
                "cutoff_ts": "2026-12-20T10:05:00.000Z",
                "exported_ts": "2026-12-20T10:06:00.000Z",
                "producer_commit_sha": COMMIT_1,
                "external_registration_ref": "mreg-01",
                "assigned_cell_ids": ["cell-mt-01"],
            },
        )
        return c5_audit.audit_control(sealed["manifest"], (rec,), wit)

    # 2 sends in turn 1 + 1 send in turn 2 -> within turn_cap=2 & scen_cap=3
    aud_mt_ok = _seal_mt((1, 1, 2))
    assert aud_mt_ok.budget == "verified"
    assert aud_mt_ok.charged == 3

    # 3 sends in turn 1 -> exceeds turn_cap=2 -> violated!
    aud_mt_over = _seal_mt((1, 1, 1))
    assert aud_mt_over.budget == "violated"
    assert any(
        r["code"] == "turn_budget_cap_exceeded" for r in aud_mt_over.reasons
    )

    # (b) audit_control batch_revision > 1 rejects unknown & unsorted ids
    m_man, m_cells, m_wit = _build_control_batch(observation_mode="observed")
    rev2_man = c5_audit._thaw(m_man, "manifest")
    rev2_man["batch_revision"] = 2
    rev2_man["prior_manifest_sha256"] = SHA_A
    rev2_man["revision_reason"] = "reconciliation_correction"
    rev2_man["corrected_ts"] = "2026-12-20T10:07:00.000Z"
    rev2_man["revision_evidence_refs"] = ["rev-ev-01"]
    rev2_man["changed_cell_ids"] = ["cell-unknown-99"]
    with pytest.raises(c5_audit.AuditError) as exc_rev:
        c5_audit.audit_control(rev2_man, m_cells, m_wit)
    assert exc_rev.value.code == "assigned_cell_mismatch"

    rev2_unsorted = dict(
        rev2_man,
        revision_evidence_refs=["rev-ev-02", "rev-ev-01"],
        changed_cell_ids=["cell-m-01"],
    )
    with pytest.raises(c5_audit.AuditError) as exc_uns:
        c5_audit.audit_control(rev2_unsorted, m_cells, m_wit)
    assert exc_uns.value.code == "unsorted_records"

    # (c) Witness producer_id colliding with custodian_id -> non_independent
    p_wp, w_wp = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed"),
        custodian_id="custodian-prod-collide",
        stream_directory_override=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 1,
            },
            {
                "cell_id": "cell-01",
                "producer_id": "custodian-prod-collide",
                "stream_id": "stream-02",
                "last_seq": 0,
            },
        ],
    )
    aud_wp = c5_audit.audit_batch(p_wp, w_wp, (_make_attestation(),))
    assert aud_wp.witness_verified is False
    assert any(r["code"] == "non_independent_witness" for r in aud_wp.reasons)

    # (d) audit_digest sensitivity to witness_custodian_id & source_origin
    p_d1, w_d1 = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed"),
        custodian_id="custodian-alpha",
        source_origin="independent_egress_custodian",
    )
    p_d2, w_d2 = _bound_witness(
        _build_single_cell_scenario(observation_mode="observed"),
        custodian_id="custodian-beta",
        source_origin="egress_gateway",
    )
    a1 = c5_audit.audit_batch(p_d1, w_d1, (_make_attestation(),))
    a2 = c5_audit.audit_batch(p_d2, w_d2, (_make_attestation(),))
    assert a1.admitted is True and a2.admitted is True
    assert a1.audit_digest != a2.audit_digest


def test_blocker1_bot_witness_cryptographic_binding_and_ctrl_scope() -> None:
    """BLOCKER-1: bot_witness_custodian binds sends & attestations strictly."""
    ev_list = [
        _make_event(
            seq=1,
            event_id="evt-01",
            subject_id="disp-model-1",
            role_key="generator",
            dispatch_id="disp-model-1",
        ),
        _make_event(
            seq=2,
            event_id="evt-02",
            subject_id="disp-tool-1",
            role_key="tool_runner",
            dispatch_id="disp-tool-1",
            causal_refs=["evt-01"],
        ),
    ]
    base_pack = _build_single_cell_scenario(
        observation_mode="synthetic",
        events=ev_list,
        stream_watermarks=[
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 2,
            }
        ],
    )
    wm0 = base_pack.manifest["stream_watermarks"][0]
    sends_raw = [
        {
            "schema_version": 1,
            "experiment_id": base_pack.manifest["experiment_id"],
            "executor_repo": "bot",
            "batch_id": base_pack.manifest["batch_id"],
            "cell_id": att["cell_id"],
            "turn_id": att["turn_id"],
            "turn_seq": att["turn_seq"],
            "run_id": att["run_id"],
            "producer_id": wm0["producer_id"],
            "stream_id": wm0["stream_id"],
            "seq": idx + 1,
            "call_id": att["call_id"],
            "attempt_no": att["attempt_no"],
            "dispatch_id": att["dispatch_id"],
            "permit_id": f"perm-{att['dispatch_id']}",
            "generation": 1,
            "halt_version": 0,
            "holder_ref": "holder-01",
            "process_identity": "bot-matrix-synthetic",
            "metering_boundary": "synthetic_transport",
            "call_category": att["call_category"],
            "counts_against_tool_budget": att["counts_against_tool_budget"],
            "request_digest": att["request_digest"],
            "recorded_ts": att["started_ts"],
            "dispatch_confirmation": att["dispatch_confirmation"],
            "outcome": att["outcome"],
            "settlement_state": "settled_consumed",
            "settled_ts": att["finished_ts"],
        }
        for idx, att in enumerate(base_pack.attempts)
    ]
    att0 = base_pack.attempts[0]
    raw_send = sends_raw[0]
    sends_bytes = c5_digests.canonical_jsonl_bytes(sends_raw)
    sends_sha = audit_common.sha256_bytes(sends_bytes)
    streams_list = [
        {
            "cell_id": wm0["cell_id"],
            "last_seq": wm0["last_seq"],
            "producer_id": wm0["producer_id"],
            "stream_id": wm0["stream_id"],
        }
    ]
    streams_bytes = audit_common.canonical_json_bytes(streams_list) + b"\n"
    streams_sha = audit_common.sha256_bytes(streams_bytes)
    obs_disps = sorted(str(a["dispatch_id"]) for a in base_pack.attempts)
    w_core = {
        "schema_version": 1,
        "experiment_id": base_pack.manifest["experiment_id"],
        "batch_id": base_pack.manifest["batch_id"],
        "witness_ref": base_pack.manifest["witness_ref"],
        "stream_directory": streams_list,
        "observed_dispatches": obs_disps,
    }
    w_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(w_core) + b"\n"
    )
    pack = _seal_bot_pack(
        scenarios=[c5_audit._thaw(x, "s") for x in base_pack.scenarios],
        turns=[c5_audit._thaw(x, "t") for x in base_pack.turns],
        runs=[c5_audit._thaw(x, "r") for x in base_pack.runs],
        stages=[c5_audit._thaw(x, "st") for x in base_pack.stages],
        work_units=[c5_audit._thaw(x, "wu") for x in base_pack.work_units],
        attempts=[c5_audit._thaw(x, "a") for x in base_pack.attempts],
        events=[c5_audit._thaw(x, "e") for x in base_pack.events],
        stream_watermarks=[
            c5_audit._thaw(x, "w")
            for x in base_pack.manifest["stream_watermarks"]
        ],
        witness_manifest_sha256=w_sha,
    )
    tool_cnt = sum(
        1 for a in base_pack.attempts if a["counts_against_tool_budget"]
    )
    cell_atts = [
        {
            "cell_id": att0["cell_id"],
            "stream_ids": [wm0["stream_id"]],
            "dispatch_count": len(sends_raw),
            "tool_dispatch_count": tool_cnt,
            "confirmed_sent_count": len(sends_raw),
            "failed_count": 0,
            "proved_unsent_count": 0,
            "unknown_count": 0,
            "zero_call": False,
            "zero_tool_call": tool_cnt == 0,
            "verified": True,
            "reasons": [],
        }
    ]
    att_doc = {
        "schema_version": 1,
        "experiment_id": pack.manifest["experiment_id"],
        "batch_id": pack.manifest["batch_id"],
        "observation_id": pack.manifest["observation_id"],
        "executor_repo": "bot",
        "custodian_id": "witness-custodian-1",
        "custodian_kind": "independent_witness_custodian",
        "witness_ref": pack.manifest["witness_ref"],
        "cutoff_ts": pack.manifest["cutoff_ts"],
        "witness_manifest_sha256": w_sha,
        "streams_sha256": streams_sha,
        "sends_sha256": sends_sha,
        "metering_boundaries": ["synthetic_transport"],
        "tool_categories": ["tool"],
        "zero_call_close_conditions": ["boundary_closed"],
        "initial_streams": [],
        "stream_details": [],
        "zero_call_cells": [],
        "cell_attestations": cell_atts,
    }
    att_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(att_doc) + b"\n"
    )
    good_wit = {
        **w_core,
        "witness_kind": "bot_witness_custodian",
        "executor_repo": "bot",
        "observation_id": pack.manifest["observation_id"],
        "custodian_id": "witness-custodian-1",
        "source_origin": "independent_witness_custodian",
        "cutoff_ts": pack.manifest["cutoff_ts"],
        "boundary_clear": True,
        "boundary_status": "closed",
        "witness_manifest_sha256": w_sha,
        "streams_sha256": streams_sha,
        "sends_sha256": sends_sha,
        "attestations_sha256": att_sha,
        "custodian_attestations": att_doc,
        "zero_call_cells": [],
        "sends": sends_raw,
    }
    aud_ok = c5_audit.audit_batch(pack, good_wit, ())
    assert aud_ok.witness_verified is True
    assert aud_ok.budget == "verified"

    # (1) Omitting sends_sha256 MUST fail closed
    no_sends_sha = {k: v for k, v in good_wit.items() if k != "sends_sha256"}
    aud_no_s = c5_audit.audit_batch(pack, no_sends_sha, ())
    assert aud_no_s.witness_verified is False
    assert aud_no_s.budget == "unverified"

    # (2) Tampering sends row MUST fail sends_sha256 check
    bad_send = dict(raw_send, outcome="failed")
    aud_ts = c5_audit.audit_batch(
        pack, {**good_wit, "sends": [bad_send, *sends_raw[1:]]}, ()
    )
    assert aud_ts.witness_verified is False
    assert any(r["code"] == "witness_digest_mismatch" for r in aud_ts.reasons)

    # (3) Tampering cutoff_ts / observation_id / zero_call_cells MUST fail
    aud_cut = c5_audit.audit_batch(
        pack, {**good_wit, "cutoff_ts": "2026-12-19T12:00:00.000Z"}, ()
    )
    assert aud_cut.witness_verified is False
    aud_obs = c5_audit.audit_batch(
        pack, {**good_wit, "observation_id": "obs-evil"}, ()
    )
    assert aud_obs.witness_verified is False
    aud_zc = c5_audit.audit_batch(
        pack, {**good_wit, "zero_call_cells": [att0["cell_id"]]}, ()
    )
    assert aud_zc.witness_verified is False or aud_zc.isolated is True

    # (4) cell_attestations[].verified == False MUST clear boundary -> False
    bad_att = {
        **att_doc,
        "cell_attestations": [
            {**cell_atts[0], "verified": False, "reasons": ["observer_fault"]}
        ],
    }
    bad_att_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(bad_att) + b"\n"
    )
    aud_ca = c5_audit.audit_batch(
        pack,
        {
            **good_wit,
            "custodian_attestations": bad_att,
            "attestations_sha256": bad_att_sha,
        },
        (),
    )
    assert aud_ca.witness_verified is False
    assert any(r["code"] == "unclear_boundary" for r in aud_ca.reasons)

    # (5) ctrl_body branch MUST NOT accept executor_repo == "bot"
    ctrl_spoof_body = {
        "schema_version": 1,
        "witness_kind": "custom_bot_kind",
        "custodian_id": "witness-custodian-1",
        "experiment_id": pack.manifest["experiment_id"],
        "batch_id": pack.manifest["batch_id"],
        "observation_id": pack.manifest["observation_id"],
        "executor_repo": "bot",
        "witness_ref": pack.manifest["witness_ref"],
        "cutoff_ts": pack.manifest["cutoff_ts"],
        "observed_dispatches": [att0["dispatch_id"]],
        "stream_directory": streams_list,
        "zero_call_cells": [],
        "streams_file": {
            "filename": "streams.json",
            "byte_length": len(streams_bytes),
            "sha256": streams_sha,
        },
        "sends_file": {
            "filename": "sends.jsonl",
            "row_count": 1,
            "byte_length": len(sends_bytes),
            "sha256": sends_sha,
        },
    }
    ctrl_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(ctrl_spoof_body) + b"\n"
    )
    pack_ctrl = _seal_bot_pack(
        scenarios=[c5_audit._thaw(x, "s") for x in base_pack.scenarios],
        turns=[c5_audit._thaw(x, "t") for x in base_pack.turns],
        runs=[c5_audit._thaw(x, "r") for x in base_pack.runs],
        stages=[c5_audit._thaw(x, "st") for x in base_pack.stages],
        work_units=[c5_audit._thaw(x, "wu") for x in base_pack.work_units],
        attempts=[c5_audit._thaw(x, "a") for x in base_pack.attempts],
        events=[c5_audit._thaw(x, "e") for x in base_pack.events],
        stream_watermarks=[
            c5_audit._thaw(x, "w")
            for x in base_pack.manifest["stream_watermarks"]
        ],
        witness_manifest_sha256=ctrl_sha,
    )
    aud_spoof = c5_audit.audit_batch(
        pack_ctrl,
        {
            **ctrl_spoof_body,
            "source_origin": "independent_witness_custodian",
            "boundary_clear": True,
            "boundary_status": "closed",
            "witness_manifest_sha256": ctrl_sha,
            "sends": [
                {
                    "dispatch_id": att0["dispatch_id"],
                    "cell_id": att0["cell_id"],
                    "call_id": att0["call_id"],
                    "attempt_no": att0["attempt_no"],
                    "call_category": att0["call_category"],
                    "dispatch_confirmation": att0["dispatch_confirmation"],
                    "outcome": att0["outcome"],
                }
            ],
        },
        (),
    )
    assert aud_spoof.witness_verified is False
    assert any(
        r["code"] == "witness_digest_mismatch" for r in aud_spoof.reasons
    )


def test_major3_rev_note_watermark_tightening() -> None:
    """MAJOR-3: rev2 watermark delta requires exact correction_note match."""
    base_pack = _build_single_cell_scenario(observation_mode="observed")
    base_wit = _witness_from_pack(base_pack)
    p1, w1 = _bind_real_witness(base_pack, base_wit)
    wm0 = c5_audit._thaw(p1.manifest["stream_watermarks"][0], "wm")
    base_evs = [c5_audit._thaw(e, "e") for e in p1.events]
    next_seq = int(wm0["last_seq"]) + 1
    parent_eid = base_evs[-1]["event_id"]

    def _make_note_pack(
        *,
        batch_rev: int = 2,
        event_type: str = "correction_note",
        dispatch_id: str | None = None,
        changed_cells: list[str] | None = None,
        evidence_ref: str | None = "ev-rev2-01",
        reason_code: str | None = "pre_cutoff_export_omission",
    ) -> c5_reader.Pack:
        note = {
            **base_evs[-1],
            "seq": next_seq,
            "event_id": "ev-correction-note-01",
            "event_type": event_type,
            "event_ts": "2026-12-20T10:04:00.000Z",
            "recorded_ts": "2026-12-20T10:06:30.000Z",
            "subject_kind": "run",
            "subject_id": p1.runs[0]["run_id"],
            "dispatch_id": dispatch_id,
            "reason_code": reason_code,
            "evidence_ref": evidence_ref,
            "causal_refs": [parent_eid],
        }
        return _seal_bot_pack(
            scenarios=[c5_audit._thaw(x, "s") for x in p1.scenarios],
            turns=[c5_audit._thaw(x, "t") for x in p1.turns],
            runs=[c5_audit._thaw(x, "r") for x in p1.runs],
            stages=[c5_audit._thaw(x, "st") for x in p1.stages],
            work_units=[c5_audit._thaw(x, "wu") for x in p1.work_units],
            attempts=[c5_audit._thaw(x, "a") for x in p1.attempts],
            events=[*base_evs, note],
            stream_watermarks=[{**wm0, "last_seq": next_seq}],
            witness_manifest_sha256=w1["witness_manifest_sha256"],
            manifest_overrides={
                "batch_revision": batch_rev,
                "prior_manifest_sha256": (
                    p1.raw_manifest_sha256 if batch_rev >= 2 else None
                ),
                "revision_reason": (
                    "pre_cutoff_export_omission" if batch_rev >= 2 else None
                ),
                "revision_evidence_refs": (
                    ["ev-rev2-01"] if batch_rev >= 2 else []
                ),
                "changed_cell_ids": (
                    [wm0["cell_id"]]
                    if changed_cells is None and batch_rev >= 2
                    else (changed_cells or [])
                ),
            },
        )

    # Positive: valid rev2 correction_note passes watermark reconciliation
    aud_pos = c5_audit.audit_batch(
        _make_note_pack(), w1, (_make_attestation(),)
    )
    assert aud_pos.budget == "verified"
    assert not any(
        r["code"] == "stream_watermark_mismatch" for r in aud_pos.reasons
    )

    # Negatives: ALL must fail with stream_watermark_mismatch
    neg_cases = [
        _make_note_pack(batch_rev=1),
        _make_note_pack(event_type="paused"),
        _make_note_pack(dispatch_id=p1.attempts[0]["dispatch_id"]),
        _make_note_pack(evidence_ref="ev-wrong-99"),
        _make_note_pack(reason_code="wrong_reason_code"),
    ]
    for bad_p in neg_cases:
        aud_bad = c5_audit.audit_batch(bad_p, w1, (_make_attestation(),))
        assert aud_bad.budget == "unverified"
        assert any(
            r["code"] == "stream_watermark_mismatch" for r in aud_bad.reasons
        )

    # Also test correction_note on cell NOT in changed_cell_ids (2-cell pack)
    sc2 = {
        **c5_audit._thaw(p1.scenarios[0], "s0"),
        "cell_id": "cell-02",
        "replicate_id": "r2",
    }
    p2_unlisted = _seal_bot_pack(
        scenarios=[c5_audit._thaw(x, "s") for x in p1.scenarios] + [sc2],
        turns=[c5_audit._thaw(x, "t") for x in p1.turns],
        runs=[c5_audit._thaw(x, "r") for x in p1.runs],
        stages=[c5_audit._thaw(x, "st") for x in p1.stages],
        work_units=[c5_audit._thaw(x, "wu") for x in p1.work_units],
        attempts=[c5_audit._thaw(x, "a") for x in p1.attempts],
        events=[
            *base_evs,
            {
                **base_evs[-1],
                "seq": next_seq,
                "event_id": "ev-correction-note-01",
                "event_type": "correction_note",
                "event_ts": "2026-12-20T10:04:00.000Z",
                "recorded_ts": "2026-12-20T10:06:30.000Z",
                "subject_kind": "run",
                "subject_id": p1.runs[0]["run_id"],
                "dispatch_id": None,
                "reason_code": "pre_cutoff_export_omission",
                "evidence_ref": "ev-rev2-01",
                "causal_refs": [parent_eid],
            },
        ],
        stream_watermarks=[{**wm0, "last_seq": next_seq}],
        witness_manifest_sha256=w1["witness_manifest_sha256"],
        manifest_overrides={
            "batch_revision": 2,
            "prior_manifest_sha256": p1.raw_manifest_sha256,
            "revision_reason": "pre_cutoff_export_omission",
            "revision_evidence_refs": ["ev-rev2-01"],
            "changed_cell_ids": ["cell-02"],
        },
    )
    aud_unl = c5_audit.audit_batch(p2_unlisted, w1, (_make_attestation(),))
    assert aud_unl.budget == "unverified"
    assert any(
        r["code"] == "stream_watermark_mismatch" for r in aud_unl.reasons
    )
