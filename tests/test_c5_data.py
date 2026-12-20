"""Tests for C5 Task 15: Manuscript independent NL2SQL control & regrade."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sqlite3
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DATAAGENT_SRC = REPO_ROOT / "DataAgent Evaluation" / "src"

SQL_CFG = {
    "IAM_URL": "https://iam.invalid/token",
    "IAM_USERNAME": "tester",
    "IAM_PASSWORD": "secret-password-canary",
    "IAM_DOMAIN": "team",
    "IAM_PROJECT": "trial",
    "NL2SQL_URL": "https://sql.invalid/run",
    "WORKSPACE_ID": "work-m1",
    "SUBJECT_ID": "subj-m1",
    "CA_BUNDLE": None,
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sql_evidence(
    sql_text: str,
    *,
    verdict: str = "valid",
    method: str = "static_sql_parser_v1",
    reason: str | None = None,
) -> dict[str, Any]:
    sql_dig = _sha256_text(sql_text)
    ev_dig = _sha256_text(f"{method}:{verdict}:{sql_dig}:{reason or ''}")
    return {
        "method": method,
        "verdict": verdict,
        "sql_digest": sql_dig,
        "evidence_digest": ev_dig,
        "reason": reason,
    }


def _cell_spec(
    cell_id: str = "cell-m-01",
    *,
    question_id: str = "q-001",
    input_variant: str = "original",
    turn_cap: int = 2,
    scenario_cap: int = 3,
    max_turns: int = 2,
) -> dict[str, Any]:
    return {
        "experiment_id": "exp-c5-m-01",
        "executor_repo": "manuscript",
        "cell_id": cell_id,
        "scenario_id": f"sc-{question_id}-{input_variant}",
        "question_id": question_id,
        "replicate_id": "rep-1",
        "arm_id": "arm-m-nl2sql",
        "input_variant": input_variant,
        "budget_policy": {
            "turn_tool_cap": turn_cap,
            "scenario_tool_cap": scenario_cap,
            "max_turns": max_turns,
            "unit": "actual_outbound_attempt",
        },
    }


def _base_attempt(
    dispatch_id: str = "m-disp-001",
    *,
    call_id: str = "m-call-001",
    attempt_no: int = 1,
    confirmation: str = "confirmed_sent",
    outcome: str = "succeeded",
    error_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "attempt_no": attempt_no,
        "dispatch_id": dispatch_id,
        "call_category": "nl2sql",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": confirmation,
        "outcome": outcome,
        "request_digest": "a" * 64,
        "response_digest": "b" * 64 if outcome == "succeeded" else None,
        "error_reason": error_reason,
        "started_ts": "2026-12-20T10:00:00.000Z",
        "ended_ts": "2026-12-20T10:00:01.000Z",
    }


def _base_result(
    *,
    run_id: str = "mrun-001",
    prior_run_id: str | None = None,
    output_version: str = "out-v1",
    sql_text: str | None = "SELECT gene FROM t",
    query_data: Any = None,
    execution_status: str = "ok",
    final_answer: Any = None,
    sql_validation: dict[str, Any] | None = None,
    service_version: str | None = "nl2sql-svc-1.0",
    data_snapshot_version: str | None = "db-snap-2026-12",
    truncated: bool = False,
    full_result_verified: bool = True,
    progress_state: str = "terminal",
    terminal_status: str | None = "succeeded",
    attempts: list[dict[str, Any]] | None = None,
    auth_calls: int = 1,
    cell_id: str = "cell-m-01",
    input_variant: str = "original",
) -> dict[str, Any]:
    if query_data is None and execution_status == "ok":
        query_data = [[{"column_name": "gene"}], [{"cell_value": "OsNAC1"}]]
    if attempts is None:
        attempts = [_base_attempt()]
    return {
        "observation_mode": "synthetic",
        "progress_state": progress_state,
        "terminal_status": terminal_status,
        "stop_or_unrun_reason": None,
        "turn_id": "mturn-001",
        "turn_seq": 1,
        "run_id": run_id,
        "business_attempt_no": 1,
        "prior_run_id": prior_run_id,
        "output_version": output_version,
        "output_digest": "c" * 64,
        "input_digest": "d" * 64,
        "input_variant": input_variant,
        "service_version": service_version,
        "data_snapshot_version": data_snapshot_version,
        "truncated": truncated,
        "full_result_verified": full_result_verified,
        "auth_calls": auth_calls,
        "attempts": attempts,
        "streams": [
            {
                "cell_id": cell_id,
                "producer_id": "m-nl2sql-prod-1",
                "stream_id": "stream-nl2sql-1",
                "last_seq": len(attempts),
            }
        ],
        "material_refs": [
            {
                "ref_id": "mat-input-1",
                "role": "actual_input",
                "sha256": "1" * 64,
                "byte_length": 42,
            }
        ],
        "saved_result": {
            "input_variant": input_variant,
            "sql_text": sql_text,
            "query_data": query_data,
            "execution_status": execution_status,
            "final_answer": final_answer,
            "sql_validation": sql_validation,
            "truncated": truncated,
            "full_result_verified": full_result_verified,
            "service_version": service_version,
            "data_snapshot_version": data_snapshot_version,
        },
    }


def _make_fixed_clock(start_ms: int = 0):
    state = {"n": start_ms}

    def _next() -> str:
        val = state["n"]
        state["n"] += 1
        secs, ms = divmod(val, 1000)
        mins, secs = divmod(secs, 60)
        return f"2026-12-20T12:{mins:02d}:{secs:02d}.{ms:03d}Z"

    return _next


def _as_ns(mapping: Any) -> SimpleNamespace:
    return SimpleNamespace(**dict(mapping))


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("Unexpected real network socket access"),
    )


def test_control_regrade(tmp_path: Path) -> None:
    from scripts import c5_control, c5_data

    # 1) Result correct, independent final answer wrong -> (1, 1, 1, 0)
    sql_ok = "SELECT gene FROM rice_genes WHERE symbol = 'OsNAC1'"
    cell = _cell_spec("cell-m-wrong-ans")
    original = c5_data.record_control(
        cell,
        _base_result(
            cell_id="cell-m-wrong-ans",
            run_id="mrun-orig-001",
            sql_text=sql_ok,
            query_data=[
                [{"column_name": "gene"}],
                [{"cell_value": "OsNAC1"}],
            ],
            execution_status="ok",
            final_answer="The matched gene is OsNAC10.",
            sql_validation=_sql_evidence(sql_ok, verdict="valid"),
        ),
    )
    control = original
    assert "bot_run_id" not in control

    rule_entity = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "entity",
        "expected": "OsNAC1",
    }
    regraded_map = c5_data.regrade(original, rule_entity)
    r = _as_ns(regraded_map)
    regraded = r

    # 2) Legitimate empty set matching empty gold
    sql_empty = "SELECT gene FROM rice_genes WHERE 1 = 0"
    empty_rec = c5_data.record_control(
        _cell_spec("cell-m-empty"),
        _base_result(
            cell_id="cell-m-empty",
            run_id="mrun-empty-001",
            sql_text=sql_empty,
            query_data=[[{"column_name": "gene"}]],
            execution_status="empty_rows",
            final_answer="0 rows",
            sql_validation=_sql_evidence(sql_empty, verdict="valid"),
        ),
    )
    empty_grade = c5_data.regrade(
        empty_rec,
        {
            "rule_version": "nl2sql-regrade-v1",
            "sql_validity_method": "static_sql_parser_v1",
            "rule_type": "empty_set",
            "expected": [],
        },
    )
    assert (
        empty_grade["sql_valid"],
        empty_grade["executed"],
        empty_grade["result_ok"],
        empty_grade["answer_ok"],
    ) == (1, 1, 1, 1)

    # 3) Timeout
    timeout_rec = c5_data.record_control(
        _cell_spec("cell-m-timeout"),
        _base_result(
            cell_id="cell-m-timeout",
            run_id="mrun-timeout-001",
            sql_text=None,
            query_data="NA",
            execution_status="timed_out",
            terminal_status="timed_out",
            attempts=[
                _base_attempt(
                    dispatch_id="m-disp-timeout-1",
                    confirmation="confirmed_sent",
                    outcome="timed_out",
                    error_reason="request_error:Timeout",
                )
            ],
        ),
    )
    timeout_grade = c5_data.regrade(timeout_rec, rule_entity)
    assert timeout_grade["sql_valid"] is None
    assert timeout_grade["executed"] == 0
    assert timeout_grade["result_ok"] == 0
    assert timeout_grade["answer_ok"] is None
    assert timeout_grade["new_dispatches"] == 0

    # 4) No SQL returned
    no_sql_rec = c5_data.record_control(
        _cell_spec("cell-m-nosql"),
        _base_result(
            cell_id="cell-m-nosql",
            run_id="mrun-nosql-001",
            sql_text="",
            query_data="NA",
            execution_status="no_sql",
            terminal_status="failed",
            attempts=[
                _base_attempt(
                    dispatch_id="m-disp-nosql-1",
                    confirmation="confirmed_sent",
                    outcome="failed",
                    error_reason="no_sql",
                )
            ],
        ),
    )
    no_sql_grade = c5_data.regrade(no_sql_rec, rule_entity)
    assert (
        no_sql_grade["sql_valid"],
        no_sql_grade["executed"],
        no_sql_grade["result_ok"],
        no_sql_grade["answer_ok"],
    ) == (0, 0, 0, None)

    # 5) Missing gold standard -> never inferred correct or 0
    missing_gold_grade = c5_data.regrade(
        original,
        {
            "rule_version": "nl2sql-regrade-v1",
            "sql_validity_method": "static_sql_parser_v1",
        },
    )
    assert missing_gold_grade["sql_valid"] == 1
    assert missing_gold_grade["executed"] == 1
    assert missing_gold_grade["result_ok"] is None
    assert missing_gold_grade["answer_ok"] is None

    # 6) Truncated display snippet & missing data snapshot version
    trunc_rec = c5_data.record_control(
        _cell_spec("cell-m-trunc"),
        _base_result(
            cell_id="cell-m-trunc",
            run_id="mrun-trunc-001",
            sql_text=sql_ok,
            query_data=[
                [{"column_name": "gene"}],
                [{"cell_value": "OsNAC1"}],
            ],
            execution_status="ok",
            final_answer="OsNAC1",
            sql_validation=_sql_evidence(sql_ok, verdict="valid"),
            truncated=True,
            full_result_verified=False,
            data_snapshot_version=None,
        ),
    )
    trunc_grade = c5_data.regrade(trunc_rec, rule_entity)
    assert trunc_grade["result_ok"] is None
    assert trunc_grade["result_status"] == "unverified"
    assert trunc_grade["attribution_eligible"] is False
    assert "missing_data_snapshot_version" in trunc_grade[
        "non_attributable_reasons"
    ]
    assert "truncated_display_only" in trunc_grade["non_attributable_reasons"]

    # 7) Re-execute in an isolated copy with stub transport -> new run_id
    iso_dir = tmp_path / "isolated_rerun"
    iso_dir.mkdir()
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-m-rerun",
        process_identity="proc-m-rerun-1",
    )
    ws = c5_control.ControlWorkspace(
        iso_dir / "control_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
        expected_service_version="nl2sql-svc-1.0",
        expected_data_snapshot_version="db-snap-2026-12",
    )
    ws.register_cell(cell)
    witness = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-m-1",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws,
        witness=witness,
        producer_id="m-nl2sql-prod-1",
    )
    rerun_map = c5_data.execute_control_run(
        dispatcher=dispatcher,
        cell=cell,
        run_id="mrun-rerun-002",
        prior_run_id=original["run_id"],
        turn_id="mturn-001",
        turn_seq=1,
        business_attempt_no=2,
        call_id="m-call-rerun-1",
        output_version="out-v2",
        input_digest="d" * 64,
        clock_ts=_make_fixed_clock(),
        send_fn=lambda: {
            "sql_text": sql_ok,
            "query_data": [
                [{"column_name": "gene"}],
                [{"cell_value": "OsNAC1"}],
            ],
            "status": "ok",
            "error_reason": None,
            "final_answer": "OsNAC1",
            "sql_validation": _sql_evidence(sql_ok, verdict="valid"),
            "service_version": "nl2sql-svc-1.0",
            "data_snapshot_version": "db-snap-2026-12",
        },
    )
    ws.close()
    rerun = _as_ns(rerun_map)
    orig_ns = _as_ns(original)

    assert (r.sql_valid, r.executed, r.result_ok, r.answer_ok) == (1, 1, 1, 0)
    assert regraded.new_dispatches == 0 and rerun.run_id != orig_ns.run_id
    assert "bot_run_id" not in control
    assert "bot_run_id" not in rerun_map
    assert rerun_map["prior_run_id"] == original["run_id"]


def test_regrade_no_io(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import exp_nl2sql
    import nl2sql
    import utils
    from scripts import c5_data

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Regrade must not perform I/O or execution")

    monkeypatch.setattr(exp_nl2sql, "eval_nl2sql", _forbid)
    monkeypatch.setattr(exp_nl2sql, "_call_agent", _forbid)
    monkeypatch.setattr(utils, "get_token", _forbid)
    monkeypatch.setattr(utils, "post", _forbid)
    monkeypatch.setattr(nl2sql.NL2SQLAgent, "call_nl2sql_structured", _forbid)
    monkeypatch.setattr(nl2sql.NL2SQLAgent, "call_nl2sql", _forbid)
    monkeypatch.setattr(requests.Session, "send", _forbid)
    monkeypatch.setattr(sqlite3, "connect", _forbid)

    rule = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "entity",
        "expected": "OsNAC1",
    }

    # "not SQL" without explicit invalidation evidence -> unknown (never valid)
    not_sql_no_ev = c5_data.record_control(
        _cell_spec("cell-not-sql-unknown", input_variant="original"),
        _base_result(
            cell_id="cell-not-sql-unknown",
            input_variant="original",
            sql_text="not SQL",
            query_data=[[{"column_name": "g"}], [{"cell_value": "OsNAC1"}]],
            execution_status="ok",
            final_answer="some non-empty unrelated text",
            sql_validation=None,
        ),
    )
    g_unknown = c5_data.regrade(not_sql_no_ev, rule)
    j_unknown = exp_nl2sql.judge_saved(not_sql_no_ev["saved_result"], rule)
    assert g_unknown["sql_valid"] is None
    assert g_unknown["sql_valid_status"] == "unknown"
    assert g_unknown["answer_ok"] == 0
    assert g_unknown["input_variant"] == "original"
    assert g_unknown["new_dispatches"] == 0
    assert j_unknown["sql_valid"] is None
    assert j_unknown["sql_valid_status"] == "unknown"
    assert j_unknown["answer_ok"] == 0
    assert j_unknown["input_variant"] == "original"

    # "not SQL" WITH explicit invalidation evidence -> invalid (0)
    not_sql_inv = c5_data.record_control(
        _cell_spec("cell-not-sql-invalid", input_variant="rewrite"),
        _base_result(
            cell_id="cell-not-sql-invalid",
            input_variant="rewrite",
            sql_text="not SQL",
            query_data="NA",
            execution_status="parse_error",
            terminal_status="failed",
            final_answer=None,
            sql_validation=_sql_evidence(
                "not SQL",
                verdict="invalid",
                reason="syntax_rejected",
            ),
            attempts=[
                _base_attempt(
                    dispatch_id="m-disp-inv-1",
                    outcome="failed",
                    error_reason="parse_error",
                )
            ],
        ),
    )
    g_invalid = c5_data.regrade(not_sql_inv, rule)
    j_invalid = exp_nl2sql.judge_saved(not_sql_inv["saved_result"], rule)
    assert g_invalid["sql_valid"] == 0
    assert g_invalid["sql_valid_status"] == "invalid"
    assert g_invalid["answer_ok"] is None
    assert g_invalid["input_variant"] == "rewrite"
    assert j_invalid["sql_valid"] == 0
    assert j_invalid["sql_valid_status"] == "invalid"
    assert j_invalid["answer_ok"] is None
    assert j_invalid["input_variant"] == "rewrite"

    # Missing evidence on SELECT text -> unknown (never runs SQL to check)
    select_no_ev = c5_data.record_control(
        _cell_spec("cell-select-no-ev", input_variant="original"),
        _base_result(
            cell_id="cell-select-no-ev",
            input_variant="original",
            sql_text="SELECT 'OsNAC1' AS gene",
            query_data=[[{"column_name": "g"}], [{"cell_value": "OsNAC1"}]],
            execution_status="ok",
            final_answer=None,
            sql_validation=None,
        ),
    )
    g_no_ev = c5_data.regrade(select_no_ev, rule)
    assert g_no_ev["sql_valid"] is None
    assert g_no_ev["sql_valid_status"] == "unknown"
    # Never backfill final_answer from SQL text or query_data!
    assert g_no_ev["answer_ok"] is None
    assert g_no_ev["answer_reason"] == "missing_final_answer"

    # Method mismatch in evidence -> unknown
    wrong_method_ev = _sql_evidence(
        "SELECT gene FROM t",
        verdict="valid",
        method="other_unregistered_method",
    )
    bad_method_rec = c5_data.record_control(
        _cell_spec("cell-bad-method", input_variant="rewrite"),
        _base_result(
            cell_id="cell-bad-method",
            input_variant="rewrite",
            sql_text="SELECT gene FROM t",
            sql_validation=wrong_method_ev,
        ),
    )
    g_bad_method = c5_data.regrade(bad_method_rec, rule)
    assert g_bad_method["sql_valid"] is None
    assert g_bad_method["sql_valid_status"] == "unknown"


def test_control_authority_and_partition(tmp_path: Path) -> None:
    from scripts import c5_control, c5_data

    reg = c5_control.ControlAuthorityRegistry()
    grant_a = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-host-a",
        process_identity="proc-a-100",
    )

    # Cannot register or operate on Bot partition
    with pytest.raises(c5_control.ControlError) as bot_err:
        reg.register_holder(
            experiment_id="exp-c5-m-01",
            holder_ref="holder-bot",
            process_identity="proc-bot-1",
            executor_repo="bot",
        )
    assert bot_err.value.code == "invalid_executor"

    # Reject bot_run_id in record_control
    with pytest.raises(c5_data.DataControlError) as forbidden_err:
        c5_data.record_control(
            _cell_spec("cell-m-bad"),
            {**_base_result(cell_id="cell-m-bad"), "bot_run_id": "brun-999"},
        )
    assert forbidden_err.value.code == "forbidden_bot_field"

    ws_a_dir = tmp_path / "host_a"
    ws_a_dir.mkdir()
    ws_a = c5_control.ControlWorkspace(
        ws_a_dir / "ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant_a,
    )
    ws_a.register_cell(_cell_spec("cell-m-01"))

    # Copy SQLite snapshot to host B without external authority registration
    ws_b_dir = tmp_path / "host_b"
    ws_b_dir.mkdir()
    snap_path = ws_b_dir / "ws_copy.sqlite"
    ws_a.export_recovery_snapshot(snap_path)

    forged_grant = {
        **dict(grant_a),
        "holder_ref": "holder-host-b",
        "process_identity": "proc-b-200",
    }
    with pytest.raises(c5_control.ControlError) as copy_err:
        c5_control.ControlWorkspace(
            snap_path,
            experiment_id="exp-c5-m-01",
            batch_id="batch-m-1",
            observation_id="obs-m-1",
            plan_digest="e" * 64,
            authority_registry=reg,
            grant=forged_grant,
        )
    assert copy_err.value.code == "holder_mismatch"

    # Unreachable registry halts dispatch
    reg.set_reachable(False)
    with pytest.raises(c5_control.ControlError) as unreach_err:
        ws_a.reserve(
            {
                "cell_id": "cell-m-01",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-1",
                "call_id": "c1",
                "attempt_no": 1,
                "dispatch_id": "m-d1",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "created_ts": "2026-12-20T10:00:00.000Z",
            }
        )
    assert unreach_err.value.code == "authority_unreachable"
    reg.set_reachable(True)

    # Emergency takeover fails without human approval or isolation proof
    with pytest.raises(c5_control.ControlError) as no_iso_err:
        reg.emergency_takeover(
            experiment_id="exp-c5-m-01",
            from_generation=1,
            new_holder_ref="holder-host-b",
            new_process_identity="proc-b-200",
            human_approval_ref="apr-001",
            isolation_proof=None,
            pending_dispatches=0,
        )
    assert no_iso_err.value.code == "isolation_proof_required"

    # Normal handover freezes old generation and invalidates old holder
    reg.freeze_holder(experiment_id="exp-c5-m-01", generation=1)
    grant_b = reg.handover(
        experiment_id="exp-c5-m-01",
        from_generation=1,
        new_holder_ref="holder-host-b",
        new_process_identity="proc-b-200",
        pending_dispatches=0,
    )
    assert grant_b["generation"] == 2
    with pytest.raises(c5_control.ControlError) as stale_err:
        c5_control.verify_holder(
            reg,
            grant_a,
            {"experiment_id": "exp-c5-m-01", "executor_repo": "manuscript"},
        )
    assert stale_err.value.code == "stale_authority_generation"
    ws_a.close()


def test_dual_budget_race_no_permit_and_auth_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import nl2sql
    import utils
    from scripts import c5_control

    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-m-1",
        process_identity="proc-m-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "budget_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
    )
    cell = _cell_spec("cell-race", turn_cap=2, scenario_cap=3, max_turns=2)
    ws.register_cell(cell)
    zero_cell = _cell_spec(
        "cell-zero", turn_cap=0, scenario_cap=0, max_turns=1
    )
    ws.register_cell(zero_cell)

    witness = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-m-race",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
    )
    witness.register_stream(
        {
            "cell_id": "cell-race",
            "producer_id": "m-prod",
            "stream_id": "stream-1",
        }
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws,
        witness=witness,
        producer_id="m-prod",
    )
    clock = _make_fixed_clock()

    # Wire stub tracking real HTTP calls
    wire_calls: list[str] = []
    outcomes = [
        {"code": 502, "body": b"upstream failure"},
        {
            "code": 200,
            "body": json.dumps(
                {
                    "sql_text": "SELECT 1",
                    "query_data": [[{"c": "g"}], [{"cell_value": "OsNAC1"}]],
                }
            ).encode("utf-8"),
        },
        {
            "code": 200,
            "body": json.dumps(
                {
                    "sql_text": "SELECT 2",
                    "query_data": [[{"c": "g"}], [{"cell_value": "OsNAC2"}]],
                }
            ).encode("utf-8"),
        },
    ]

    def _fake_send(session: Any, request: Any, **kwargs: Any) -> Any:
        wire_calls.append(request.url)
        resp = requests.Response()
        if request.url == SQL_CFG["IAM_URL"]:
            resp.status_code = 201
            resp.headers["X-Subject-Token"] = "tok-m-secret"
            resp._content = b"{}"
            return resp
        spec = outcomes.pop(0)
        resp.status_code = spec["code"]
        resp._content = spec["body"]
        return resp

    monkeypatch.setattr(requests.Session, "send", _fake_send)

    # 1) No permit -> must NEVER send over wire
    unauth_agent = nl2sql.NL2SQLAgent(
        SQL_CFG, "tok-m-secret", require_authorization=True
    )
    with pytest.raises(utils.EvaluationError):
        unauth_agent.call_nl2sql_structured("q0", "0")
    assert wire_calls == []

    # 2) IAM auth is NOT counted against tool budget
    auth_obs = dispatcher.make_auth_observer(
        "cell-race", "mrun-race-1", clock_ts=clock
    )
    token = utils.get_token(SQL_CFG, observe_event=auth_obs)
    assert token == "tok-m-secret"
    assert wire_calls == [SQL_CFG["IAM_URL"]]
    pre_summary = ws.cell_budget_summary("cell-race")
    assert pre_summary["tool_attempts_charged"] == 0
    assert pre_summary["auth_calls"] == 1

    # 3) Turn 1: first send fails (502), retry succeeds -> 2 charged
    for attempt_no in (1, 2):
        auth_cb, obs_cb = dispatcher.make_nl2sql_hooks(
            {
                "cell_id": "cell-race",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-race-1",
                "call_id": "call-t1",
                "attempt_no": attempt_no,
                "dispatch_id": f"m-d-t1-{attempt_no}",
                "stream_id": "stream-1",
            },
            clock_ts=clock,
        )
        agent = nl2sql.NL2SQLAgent(
            SQL_CFG,
            token,
            authorize_send=auth_cb,
            observe_event=obs_cb,
            require_authorization=True,
        )
        res = agent.call_nl2sql_structured("q1", "1")
        if attempt_no == 1:
            assert res["status"] == "service_error"
        else:
            assert res["status"] == "ok"

    # Turn 1 cap=2 exhausted -> 3rd call blocked before wire
    auth_cb_3, obs_cb_3 = dispatcher.make_nl2sql_hooks(
        {
            "cell_id": "cell-race",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-race-1",
            "call_id": "call-t1",
            "attempt_no": 3,
            "dispatch_id": "m-d-t1-3",
            "stream_id": "stream-1",
        },
        clock_ts=clock,
    )
    agent_t1_extra = nl2sql.NL2SQLAgent(
        SQL_CFG,
        token,
        authorize_send=auth_cb_3,
        observe_event=obs_cb_3,
        require_authorization=True,
    )
    with pytest.raises(utils.EvaluationError):
        agent_t1_extra.call_nl2sql_structured("q1-extra", "1")
    assert wire_calls.count(SQL_CFG["NL2SQL_URL"]) == 2

    # 4) Turn 2: two concurrent threads race for last scenario permit (cap=3)
    barrier = threading.Barrier(2, timeout=5.0)
    winners: list[str] = []
    losers: list[str] = []
    lock = threading.Lock()

    def _racer(idx: int) -> None:
        barrier.wait(timeout=5.0)
        try:
            a_cb, o_cb = dispatcher.make_nl2sql_hooks(
                {
                    "cell_id": "cell-race",
                    "turn_id": "t2",
                    "turn_seq": 2,
                    "run_id": "mrun-race-1",
                    "call_id": f"call-t2-{idx}",
                    "attempt_no": 1,
                    "dispatch_id": f"m-d-t2-{idx}",
                    "stream_id": "stream-1",
                },
                clock_ts=clock,
            )
            ag = nl2sql.NL2SQLAgent(
                SQL_CFG,
                token,
                authorize_send=a_cb,
                observe_event=o_cb,
                require_authorization=True,
            )
            ag.call_nl2sql_structured(f"q2-{idx}", str(idx))
            with lock:
                winners.append(f"racer-{idx}")
        except (utils.EvaluationError, c5_control.ControlError):
            with lock:
                losers.append(f"racer-{idx}")

    threads = [
        threading.Thread(target=_racer, args=(1,)),
        threading.Thread(target=_racer, args=(2,)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
        assert not th.is_alive()

    assert len(winners) == 1
    assert len(losers) == 1
    assert wire_calls.count(SQL_CFG["NL2SQL_URL"]) == 3
    summary = ws.cell_budget_summary("cell-race")
    assert summary["tool_attempts_charged"] == 3
    assert summary["tool_attempts_pending"] == 0
    assert summary["auth_calls"] == 1
    assert summary["budget_violation"] is False

    # 5) Zero cap cell cannot reserve or send
    with pytest.raises(c5_control.ControlError) as zero_err:
        ws.reserve(
            {
                "cell_id": "cell-zero",
                "turn_id": "tz1",
                "turn_seq": 1,
                "run_id": "mrun-z-1",
                "call_id": "cz1",
                "attempt_no": 1,
                "dispatch_id": "m-d-z-1",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "created_ts": clock(),
            }
        )
    assert zero_err.value.code == "turn_budget_exhausted"

    # 6) Observed overage retains real count (4) and flags budget_violation
    over = ws.record_observed_overage(
        {
            "cell_id": "cell-race",
            "turn_id": "t2",
            "turn_seq": 2,
            "run_id": "mrun-race-1",
            "call_id": "call-over",
            "attempt_no": 1,
            "dispatch_id": "m-d-over-4",
            "call_category": "nl2sql",
            "counts_against_tool_budget": True,
            "created_ts": clock(),
            "settled_ts": clock(),
        }
    )
    assert over["tool_attempts_charged"] == 4
    assert over["budget_violation"] is True
    ws.close()


def test_pending_revoked_while_waiting_and_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import nl2sql
    from scripts import c5_control

    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-m-1",
        process_identity="proc-m-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "drift_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
        expected_service_version="nl2sql-svc-1.0",
        expected_data_snapshot_version="db-snap-2026-12",
    )
    ws.register_cell(_cell_spec("cell-pend", turn_cap=3, scenario_cap=5))
    ws.register_cell(_cell_spec("cell-rev", turn_cap=3, scenario_cap=5))
    ws.register_cell(_cell_spec("cell-drift", turn_cap=3, scenario_cap=5))
    witness = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-m-drift",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
    )
    witness.register_stream(
        {"cell_id": "cell-pend", "producer_id": "m-p", "stream_id": "s-p"}
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws, witness=witness, producer_id="m-p"
    )
    clock = _make_fixed_clock()

    # 1) Timeout during wire send -> send_unknown, pending=1, cell paused
    def _timeout_send(session: Any, request: Any, **kwargs: Any) -> Any:
        raise requests.exceptions.Timeout("simulated timeout secret-canary")

    monkeypatch.setattr(requests.Session, "send", _timeout_send)
    auth_cb, obs_cb = dispatcher.make_nl2sql_hooks(
        {
            "cell_id": "cell-pend",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-p-1",
            "call_id": "c-p-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-p-1",
            "stream_id": "s-p",
        },
        clock_ts=clock,
    )
    agent = nl2sql.NL2SQLAgent(
        SQL_CFG,
        "tok",
        authorize_send=auth_cb,
        observe_event=obs_cb,
        require_authorization=True,
    )
    out = agent.call_nl2sql_structured("q-timeout", "1")
    assert out["status"] == "service_error"
    assert "secret-canary" not in str(out)
    pend_summary = ws.cell_budget_summary("cell-pend")
    assert pend_summary["tool_attempts_pending"] == 1
    assert pend_summary["tool_attempts_charged"] == 0
    assert ws.cell_state("cell-pend")["progress_state"] == (
        "awaiting_reconciliation"
    )

    # Blind redispatch while pending is blocked!
    with pytest.raises(c5_control.ControlError) as paused_err:
        ws.reserve(
            {
                "cell_id": "cell-pend",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-p-1",
                "call_id": "c-p-1",
                "attempt_no": 2,
                "dispatch_id": "m-d-p-2",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "created_ts": clock(),
            }
        )
    assert paused_err.value.code == "cell_paused"

    # Reconciling as proved_unsent releases pending reservation
    ws.reconcile_pending(
        "m-d-p-1",
        dispatch_confirmation="proved_unsent",
        outcome="failed",
        settled_ts=clock(),
        error_reason="confirmed_not_sent",
    )
    after_rec = ws.cell_budget_summary("cell-pend")
    assert after_rec["tool_attempts_pending"] == 0
    assert after_rec["tool_attempts_charged"] == 0

    # 2) Drift pauses affected cell and blocks further dispatches
    ws.record_drift(
        "cell-drift",
        reason="service_version_drift",
        observed_service_version="nl2sql-svc-2.0-UNPLANNED",
    )
    with pytest.raises(c5_control.ControlError) as drift_err:
        ws.reserve(
            {
                "cell_id": "cell-drift",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-dr-1",
                "call_id": "c-dr-1",
                "attempt_no": 1,
                "dispatch_id": "m-d-dr-1",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "created_ts": clock(),
            }
        )
    assert drift_err.value.code == "drift_paused"

    # 3) Reserved permit revoked before consume() -> 0 wire sends
    permit = ws.reserve(
        {
            "cell_id": "cell-rev",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-rev-1",
            "call_id": "c-rev-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-rev-1",
            "call_category": "nl2sql",
            "counts_against_tool_budget": True,
            "created_ts": clock(),
        }
    )
    reg.revoke_holder(experiment_id="exp-c5-m-01", generation=1)
    with pytest.raises(c5_control.ControlError) as rev_err:
        ws.consume(permit)
    assert rev_err.value.code == "holder_not_active"
    ws.close()


def test_seal_controls_manifest_and_separate_witness(tmp_path: Path) -> None:
    from scripts import audit_common, c5_control, c5_data

    witness_dir = tmp_path / "private_witness"
    delivery_dir = tmp_path / "private_controls_rev1"
    delivery_rev2_dir = tmp_path / "private_controls_rev2"

    custodian = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-m-indep",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-1",
        observation_id="obs-m-1",
    )
    custodian.register_stream(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-nl2sql-1",
        }
    )
    custodian.register_stream(
        {
            "cell_id": "cell-m-02",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-nl2sql-2",
        }
    )
    custodian.record_send(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-nl2sql-1",
            "dispatch_id": "m-disp-001",
            "call_id": "m-call-001",
            "attempt_no": 1,
            "call_category": "nl2sql",
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "ts": "2026-12-20T10:00:01.000Z",
        }
    )
    witness_ref = custodian.close_boundary(
        {
            "witness_ref": "wit-m-batch-1-r1",
            "cutoff_ts": "2026-12-20T10:05:00.000Z",
        },
        dest=witness_dir,
    )
    assert sorted(p.name for p in witness_dir.iterdir()) == [
        "sends.jsonl",
        "streams.json",
        "witness.json",
    ]
    assert witness_ref["witness_manifest_sha256"] == audit_common.sha256_file(
        witness_dir / "witness.json"
    )

    cell_1 = c5_data.record_control(
        _cell_spec("cell-m-01"),
        _base_result(
            cell_id="cell-m-01",
            sql_validation=_sql_evidence("SELECT gene FROM t"),
        ),
    )
    cell_2_unrun = c5_data.record_control(
        _cell_spec("cell-m-02", question_id="q-002"),
        {
            "observation_mode": "synthetic",
            "progress_state": "not_run",
            "terminal_status": None,
            "stop_or_unrun_reason": "deferred_by_cutoff",
            "turn_id": None,
            "turn_seq": None,
            "run_id": None,
            "business_attempt_no": None,
            "prior_run_id": None,
            "output_version": None,
            "output_digest": None,
            "input_digest": "f" * 64,
            "input_variant": "original",
            "service_version": None,
            "data_snapshot_version": None,
            "truncated": False,
            "full_result_verified": False,
            "auth_calls": 0,
            "attempts": [],
            "streams": [
                {
                    "cell_id": "cell-m-02",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-nl2sql-2",
                    "last_seq": 0,
                }
            ],
            "material_refs": [],
            "saved_result": None,
        },
    )

    meta_rev1 = {
        "experiment_id": "exp-c5-m-01",
        "plan_version": "plan-m-v1",
        "plan_digest": "a" * 64,
        "projection_digest": "b" * 64,
        "observation_id": "obs-m-1",
        "prior_observation_manifest_sha256": None,
        "batch_id": "batch-m-1",
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "authority_generation": 1,
        "holder_ref": "holder-m-1",
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "corrected_ts": None,
        "producer_commit_sha": "1" * 40,
        "external_registration_ref": "reg-m-batch-1-r1",
        "assigned_cell_ids": ["cell-m-01", "cell-m-02"],
    }
    sealed = c5_data.seal_controls(
        (cell_2_unrun, cell_1),
        witness_ref,
        meta=meta_rev1,
        dest=delivery_dir,
    )

    # Private delivery contains ONLY control-manifest.json and controls.jsonl
    assert sorted(p.name for p in delivery_dir.iterdir()) == [
        "control-manifest.json",
        "controls.jsonl",
    ]
    raw_manifest = (delivery_dir / "control-manifest.json").read_bytes()
    raw_controls = (delivery_dir / "controls.jsonl").read_bytes()
    assert b"bot_run_id" not in raw_manifest
    assert b"bot_run_id" not in raw_controls
    assert b"bot-run-config" not in raw_manifest
    assert sealed["controls_row_count"] == 2
    assert sealed["controls_sha256"] == audit_common.sha256_bytes(raw_controls)
    assert sealed["manifest_bytes_sha256"] == audit_common.sha256_bytes(
        raw_manifest
    )

    verified = c5_data.read_sealed_controls(
        delivery_dir,
        sealed["registration"],
        ["cell-m-01", "cell-m-02"],
        witness_root=witness_dir,
    )
    assert len(verified["controls"]) == 2
    assert verified["controls"][0]["cell_id"] == "cell-m-01"
    assert verified["controls"][1]["progress_state"] == "not_run"

    # Revision 2 binds §10.1 version chain (prior_manifest_sha256 + metadata)
    meta_rev2 = {
        **meta_rev1,
        "batch_revision": 2,
        "prior_manifest_sha256": sealed["manifest_bytes_sha256"],
        "revision_reason": "include_contemporaneous_material_ref",
        "revision_evidence_refs": ["ev-rev2-001"],
        "changed_cell_ids": ["cell-m-01"],
        "exported_ts": "2026-12-20T10:10:00.000Z",
        "corrected_ts": "2026-12-20T10:09:00.000Z",
        "external_registration_ref": "reg-m-batch-1-r2",
    }
    sealed_v2 = c5_data.seal_controls(
        (cell_1, cell_2_unrun),
        witness_ref,
        meta=meta_rev2,
        dest=delivery_rev2_dir,
    )
    assert sealed_v2["manifest"]["prior_manifest_sha256"] == (
        sealed["manifest_bytes_sha256"]
    )
    assert sealed_v2["manifest"]["batch_revision"] == 2

    # Dropping extra file (e.g. manifest.json) into delivery dir fails read
    tampered_dir = tmp_path / "tampered_delivery"
    shutil.copytree(delivery_dir, tampered_dir)
    (tampered_dir / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(c5_data.DataControlError) as extra_err:
        c5_data.read_sealed_controls(
            tampered_dir,
            sealed["registration"],
            ["cell-m-01", "cell-m-02"],
        )
    assert extra_err.value.code == "unexpected_file"

    # Symlink inside delivery directory is rejected
    symlink_dir = tmp_path / "symlink_delivery"
    symlink_dir.mkdir()
    (symlink_dir / "control-manifest.json").write_bytes(raw_manifest)
    (symlink_dir / "controls.jsonl").symlink_to(
        delivery_dir / "controls.jsonl"
    )
    with pytest.raises(c5_data.DataControlError) as sym_err:
        c5_data.read_sealed_controls(
            symlink_dir,
            sealed["registration"],
            ["cell-m-01", "cell-m-02"],
        )
    assert sym_err.value.code == "symlink_forbidden"

    # Two-argument seal_controls(cells, combined_witness_ref) works
    combined_ref = {**dict(meta_rev1), **dict(witness_ref)}
    sealed_two_arg = c5_data.seal_controls(
        (cell_1, cell_2_unrun), combined_ref
    )
    assert sealed_two_arg["controls_sha256"] == sealed["controls_sha256"]

    # Deleting a failed stream and re-signing is caught by separate witness
    omitted_witness_dir = tmp_path / "omitted_witness"
    omitted_delivery_dir = tmp_path / "omitted_delivery"
    c_om = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-m-om",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-om",
        observation_id="obs-m-om",
    )
    c_om.register_stream(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-fail-1",
        }
    )
    c_om.register_stream(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-ok-2",
        }
    )
    c_om.record_send(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-fail-1",
            "dispatch_id": "m-disp-fail-1",
            "call_id": "m-call-1",
            "attempt_no": 1,
            "call_category": "nl2sql",
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "failed",
            "ts": "2026-12-20T10:00:01.000Z",
        }
    )
    c_om.record_send(
        {
            "cell_id": "cell-m-01",
            "producer_id": "m-nl2sql-prod-1",
            "stream_id": "stream-ok-2",
            "dispatch_id": "m-disp-ok-2",
            "call_id": "m-call-1",
            "attempt_no": 2,
            "call_category": "nl2sql",
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "ts": "2026-12-20T10:00:02.000Z",
        }
    )
    w_om_ref = c_om.close_boundary(
        {
            "witness_ref": "wit-m-om-1",
            "cutoff_ts": "2026-12-20T10:05:00.000Z",
        },
        dest=omitted_witness_dir,
    )
    # Control row omits the failed stream/dispatch and re-seals
    omitted_cell = c5_data.record_control(
        _cell_spec("cell-m-01"),
        _base_result(
            cell_id="cell-m-01",
            attempts=[_base_attempt(dispatch_id="m-disp-ok-2", attempt_no=2)],
            sql_validation=_sql_evidence("SELECT gene FROM t"),
        ),
    )
    sealed_om = c5_data.seal_controls(
        (omitted_cell,),
        w_om_ref,
        meta={
            **meta_rev1,
            "batch_id": "batch-m-om",
            "observation_id": "obs-m-om",
            "assigned_cell_ids": ["cell-m-01"],
            "external_registration_ref": "reg-m-om-1",
        },
        dest=omitted_delivery_dir,
    )
    with pytest.raises(c5_data.DataControlError) as om_err:
        c5_data.read_sealed_controls(
            omitted_delivery_dir,
            sealed_om["registration"],
            ["cell-m-01"],
            witness_root=omitted_witness_dir,
        )
    assert om_err.value.code == "witness_stream_mismatch"


def test_revoked_while_waiting_and_regrade_judge_fn_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import exp_nl2sql
    import nl2sql
    import utils
    from scripts import c5_control, c5_data

    # 1) Revoked while waiting between reserve and NL2SQLAgent send -> 0 sends
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-wait",
        process_identity="proc-wait-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "wait_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-w",
        observation_id="obs-m-w",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
    )
    ws.register_cell(_cell_spec("cell-wait"))
    witness = c5_control.ControlWitnessCustodian(
        custodian_id="custodian-wait",
        experiment_id="exp-c5-m-01",
        batch_id="batch-m-w",
        observation_id="obs-m-w",
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws, witness=witness, producer_id="m-wait"
    )
    clock = _make_fixed_clock()
    permit = ws.reserve(
        {
            "cell_id": "cell-wait",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-w-1",
            "call_id": "c-w-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-w-1",
            "call_category": "nl2sql",
            "counts_against_tool_budget": True,
            "created_ts": clock(),
        }
    )
    wire_count = 0

    def _never_send(session: Any, request: Any, **kwargs: Any) -> Any:
        nonlocal wire_count
        wire_count += 1
        raise AssertionError("Must not reach wire send after revoke")

    monkeypatch.setattr(requests.Session, "send", _never_send)
    reg.revoke_holder(experiment_id="exp-c5-m-01", generation=1)
    auth_cb, obs_cb = dispatcher.make_nl2sql_hooks(
        {
            "cell_id": "cell-wait",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-w-1",
            "call_id": "c-w-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-w-1",
            "stream_id": "s-w",
        },
        clock_ts=clock,
        permit=permit,
    )
    agent = nl2sql.NL2SQLAgent(
        SQL_CFG,
        "tok",
        authorize_send=auth_cb,
        observe_event=obs_cb,
        require_authorization=True,
    )
    with pytest.raises(utils.SendNotAuthorizedError):
        agent.call_nl2sql_structured("q-wait", "1")
    assert wire_count == 0
    ws.close()

    # 2) Parity between stdlib regrade and injected exp_nl2sql.judge_saved
    #    plus rejecting bogus valid verdict on "not SQL"
    rule = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "entity",
        "expected": "OsNAC1",
    }
    bogus_valid = c5_data.record_control(
        _cell_spec("cell-bogus", input_variant="original"),
        _base_result(
            cell_id="cell-bogus",
            sql_text="not SQL",
            sql_validation=_sql_evidence("not SQL", verdict="valid"),
            final_answer="OsNAC1",
        ),
    )
    pure_verdict = c5_data.regrade(bogus_valid, rule)
    inj_verdict = c5_data.regrade(
        bogus_valid, rule, judge_fn=exp_nl2sql.judge_saved
    )
    assert pure_verdict["sql_valid"] is None
    assert pure_verdict["sql_valid_status"] == "unknown"
    assert inj_verdict["sql_valid"] is None
    assert pure_verdict["regrade_digest"] == inj_verdict["regrade_digest"]


def test_dataagent_src_never_imports_scripts() -> None:
    py_files = sorted(DATAAGENT_SRC.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top != "scripts", f"Forbidden import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    assert top != "scripts", f"Forbidden import in {py_file}"
            elif isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Name)
                    and func.id == "__import__"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    assert not node.args[0].value.startswith("scripts")


def test_fail_closed_authorize_and_unexpected_send_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import nl2sql
    import utils
    from scripts import c5_control

    wire_sends = 0

    def _fail_if_sent(session: Any, request: Any, **kwargs: Any) -> Any:
        nonlocal wire_sends
        wire_sends += 1
        raise AssertionError("Wire send must not happen when not authorized")

    monkeypatch.setattr(requests.Session, "send", _fail_if_sent)

    # BLOCKER-1: {}, missing key, "false", 1, None, False must fail closed
    for bad_decision in (
        {},
        {"ok": True},
        {"authorized": "false"},
        {"authorized": "true"},
        {"authorized": 1},
        None,
        False,
        "true",
    ):
        agent = nl2sql.NL2SQLAgent(
            SQL_CFG,
            "tok",
            authorize_send=lambda _m, d=bad_decision: d,
            require_authorization=True,
        )
        with pytest.raises(utils.SendNotAuthorizedError):
            agent.call_nl2sql_structured("q", "1")
    assert wire_sends == 0

    # MAJOR-6: non-RequestException in session.post still emits after_send
    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-u",
        process_identity="proc-u-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "unexpected_err.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-u",
        observation_id="obs-u",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
    )
    ws.register_cell(_cell_spec("cell-u"))
    witness = c5_control.ControlWitnessCustodian(
        custodian_id="cust-u",
        experiment_id="exp-c5-m-01",
        batch_id="batch-u",
        observation_id="obs-u",
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws, witness=witness, producer_id="m-u"
    )
    clock = _make_fixed_clock()

    def _boom(session: Any, request: Any, **kwargs: Any) -> Any:
        raise RuntimeError("transport crash secret-xyz")

    monkeypatch.setattr(requests.Session, "send", _boom)
    auth_cb, obs_cb = dispatcher.make_nl2sql_hooks(
        {
            "cell_id": "cell-u",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-u-1",
            "call_id": "c-u-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-u-1",
            "stream_id": "s-u",
        },
        clock_ts=clock,
    )
    agent = nl2sql.NL2SQLAgent(
        SQL_CFG,
        "tok",
        authorize_send=auth_cb,
        observe_event=obs_cb,
        require_authorization=True,
    )
    with pytest.raises(RuntimeError):
        agent.call_nl2sql_structured("q", "1")
    attempts = ws.cell_attempts("cell-u")
    assert attempts[0]["status"] == "send_unknown"
    assert ws.cell_state("cell-u")["progress_state"] == (
        "awaiting_reconciliation"
    )
    ws.close()


def test_f3_state_machine_turn_cutoff_pause_and_takeover(
    tmp_path: Path,
) -> None:
    from scripts import c5_control

    # MINOR-8: bool timeout rejected
    with pytest.raises(c5_control.ControlError) as bool_to:
        c5_control.ControlAuthorityRegistry(lock_timeout_seconds=True)
    assert bool_to.value.code == "invalid_value"

    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-f3",
        process_identity="proc-f3-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "f3_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-f3",
        observation_id="obs-f3",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
        cutoff_ts="2026-12-20T12:00:10.000Z",
    )
    ws.register_cell(
        _cell_spec("cell-f3", turn_cap=3, scenario_cap=5, max_turns=2)
    )
    ws.register_cell(
        _cell_spec("cell-p", turn_cap=3, scenario_cap=5, max_turns=2)
    )
    ws.register_cell(
        _cell_spec("cell-cut", turn_cap=3, scenario_cap=5, max_turns=2)
    )

    # BLOCKER-2: created_ts > cutoff_ts rejected
    with pytest.raises(c5_control.ControlError) as cut_err:
        ws.reserve(
            {
                "cell_id": "cell-f3",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-1",
                "call_id": "c-cut",
                "attempt_no": 1,
                "dispatch_id": "m-d-cut-1",
                "created_ts": "2026-12-20T12:00:11.000Z",
            }
        )
    assert cut_err.value.code == "cutoff_reached"

    # BLOCKER-2: reserved_unconfirmed cannot settle directly to confirmed_sent
    p_res = ws.reserve(
        {
            "cell_id": "cell-f3",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-1",
            "call_id": "c1",
            "attempt_no": 1,
            "dispatch_id": "m-d-1",
            "created_ts": "2026-12-20T12:00:01.000Z",
        }
    )
    with pytest.raises(c5_control.ControlError) as bad_tr:
        ws.settle(
            {
                "dispatch_id": "m-d-1",
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "settled_ts": "2026-12-20T12:00:02.000Z",
            }
        )
    assert bad_tr.value.code == "invalid_settlement_transition"

    # BLOCKER-2: F3 consume -> crash without settle blocks attempt_no=2
    ws.consume(p_res)
    with pytest.raises(c5_control.ControlError) as f3_err:
        ws.reserve(
            {
                "cell_id": "cell-f3",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-1",
                "call_id": "c1",
                "attempt_no": 2,
                "dispatch_id": "m-d-2",
                "created_ts": "2026-12-20T12:00:03.000Z",
            }
        )
    assert f3_err.value.code == "unsettled_attempt_exists"

    # Settle confirmed_sent, then conflicting settle rejected
    ws.settle(
        {
            "dispatch_id": "m-d-1",
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "settled_ts": "2026-12-20T12:00:03.000Z",
        }
    )
    with pytest.raises(c5_control.ControlError) as conf_err:
        ws.settle(
            {
                "dispatch_id": "m-d-1",
                "dispatch_confirmation": "proved_unsent",
                "outcome": "failed",
                "settled_ts": "2026-12-20T12:00:04.000Z",
            }
        )
    assert conf_err.value.code == "settlement_conflict"

    # BLOCKER-2: (cell_id, turn_seq=1) cannot use different turn_id
    with pytest.raises(c5_control.ControlError) as tid_err:
        ws.reserve(
            {
                "cell_id": "cell-f3",
                "turn_id": "t1-spoof",
                "turn_seq": 1,
                "run_id": "mrun-1",
                "call_id": "c2",
                "attempt_no": 1,
                "dispatch_id": "m-d-spoof",
                "created_ts": "2026-12-20T12:00:04.000Z",
            }
        )
    assert tid_err.value.code == "turn_id_conflict"

    # BLOCKER-2: blind pause directive blocks consume() on reserved permit
    p_pause = ws.reserve(
        {
            "cell_id": "cell-p",
            "turn_id": "tp1",
            "turn_seq": 1,
            "run_id": "mrun-p",
            "call_id": "cp1",
            "attempt_no": 1,
            "dispatch_id": "m-dp-1",
            "created_ts": "2026-12-20T12:00:04.000Z",
        }
    )
    reg.apply_pause_directive(
        experiment_id="exp-c5-m-01",
        decision_version=1,
        cell_ids=["cell-p"],
    )
    with pytest.raises(c5_control.ControlError) as pause_err:
        ws.consume(p_pause)
    assert pause_err.value.code == "dispatch_paused"

    # BLOCKER-2: seal_cutoff blocks consume() on reserved permit
    p_cut = ws.reserve(
        {
            "cell_id": "cell-cut",
            "turn_id": "tc1",
            "turn_seq": 1,
            "run_id": "mrun-cut",
            "call_id": "cc1",
            "attempt_no": 1,
            "dispatch_id": "m-dc-1",
            "created_ts": "2026-12-20T12:00:04.000Z",
        }
    )
    ws.seal_cutoff("2026-12-20T12:00:05.000Z")
    with pytest.raises(c5_control.ControlError) as sealed_err:
        ws.consume(p_cut)
    assert sealed_err.value.code == "cutoff_reached"

    # BLOCKER-2: handover requires explicit pending_dispatches
    reg.freeze_holder(experiment_id="exp-c5-m-01", generation=1)
    with pytest.raises(TypeError):
        reg.handover(
            experiment_id="exp-c5-m-01",
            from_generation=1,
            new_holder_ref="holder-2",
            new_process_identity="proc-2",
        )

    # Full emergency_takeover path
    grant_2 = reg.emergency_takeover(
        experiment_id="exp-c5-m-01",
        from_generation=1,
        new_holder_ref="holder-emg",
        new_process_identity="proc-emg-2",
        human_approval_ref="apr-emg-01",
        isolation_proof={
            "isolated": True,
            "proof_ref": "iso-proof-01",
            "proof_digest": "9" * 64,
        },
        pending_dispatches=0,
    )
    assert grant_2["generation"] == 2
    assert grant_2["state"] == "active"

    # MAJOR-6: reopening with mismatched batch_id fails; closed ws fails
    with pytest.raises(c5_control.ControlError) as reopen_err:
        c5_control.ControlWorkspace(
            tmp_path / "f3_ws.sqlite",
            experiment_id="exp-c5-m-01",
            batch_id="batch-OTHER",
            observation_id="obs-f3",
            plan_digest="e" * 64,
            authority_registry=reg,
            grant=grant_2,
        )
    assert reopen_err.value.code == "workspace_plan_mismatch"
    ws.close()
    with pytest.raises(c5_control.ControlError) as closed_err:
        ws.cell_state("cell-f3")
    assert closed_err.value.code == "workspace_closed"


def test_closed_schemas_private_leak_and_witness_binding(
    tmp_path: Path,
) -> None:
    from scripts import audit_common, c5_control, c5_data

    # MINOR-8: public helpers exist
    assert callable(c5_control.ensure_fresh_dir)
    assert callable(c5_control.write_new_regular)

    # MAJOR-6: record_control rejects conflicting truncation & bad not_run
    with pytest.raises(c5_data.DataControlError) as trunc_err:
        c5_data.record_control(
            _cell_spec("cell-tr"),
            _base_result(
                cell_id="cell-tr",
                truncated=True,
                full_result_verified=True,
            ),
        )
    assert trunc_err.value.code == "conflicting_truncation_flags"

    with pytest.raises(c5_data.DataControlError) as extra_key_err:
        c5_data.record_control(
            {**_cell_spec("cell-x"), "unexpected_extra": 1},
            _base_result(cell_id="cell-x"),
        )
    assert extra_key_err.value.code == "unexpected_field"

    with pytest.raises(c5_data.DataControlError) as bot_prefix_err:
        c5_data.record_control(
            _cell_spec("cell-bp"),
            {**_base_result(cell_id="cell-bp"), "bot_custom_id": "b1"},
        )
    assert bot_prefix_err.value.code == "forbidden_bot_field"

    # Build two valid cells + witness for cross-cell & tamper checks
    w_dir = tmp_path / "wit_strict"
    cust = c5_control.ControlWitnessCustodian(
        custodian_id="cust-strict",
        experiment_id="exp-c5-m-01",
        batch_id="batch-s",
        observation_id="obs-s",
    )
    for cid, sid, did in (
        ("cell-m-01", "stream-1", "m-disp-1"),
        ("cell-m-02", "stream-2", "m-disp-2"),
    ):
        cust.register_stream(
            {
                "cell_id": cid,
                "producer_id": "m-nl2sql-prod-1",
                "stream_id": sid,
            }
        )
        cust.record_send(
            {
                "cell_id": cid,
                "producer_id": "m-nl2sql-prod-1",
                "stream_id": sid,
                "dispatch_id": did,
                "call_id": "m-call-001",
                "attempt_no": 1,
                "call_category": "nl2sql",
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "ts": "2026-12-20T10:00:01.000Z",
            }
        )
    # MAJOR-6: close_boundary with bad dest does NOT close custodian
    non_empty_dir = tmp_path / "non_empty_dest"
    non_empty_dir.mkdir()
    (non_empty_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(c5_control.ControlError) as bad_dest:
        cust.close_boundary(
            {
                "witness_ref": "wit-s-1",
                "cutoff_ts": "2026-12-20T10:05:00.000Z",
            },
            dest=non_empty_dir,
        )
    assert bad_dest.value.code == "destination_not_empty"
    assert not cust.is_closed

    w_ref = cust.close_boundary(
        {
            "witness_ref": "wit-s-1",
            "cutoff_ts": "2026-12-20T10:05:00.000Z",
        },
        dest=w_dir,
    )

    c1 = c5_data.record_control(
        _cell_spec("cell-m-01"),
        {
            **_base_result(
                cell_id="cell-m-01",
                attempts=[_base_attempt(dispatch_id="m-disp-1")],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-01",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-1",
                    "last_seq": 1,
                }
            ],
        },
    )
    c2 = c5_data.record_control(
        _cell_spec("cell-m-02", question_id="q-002"),
        {
            **_base_result(
                cell_id="cell-m-02",
                attempts=[_base_attempt(dispatch_id="m-disp-2")],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-02",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-2",
                    "last_seq": 1,
                }
            ],
        },
    )
    base_meta = {
        "experiment_id": "exp-c5-m-01",
        "plan_version": "plan-m-v1",
        "plan_digest": "a" * 64,
        "projection_digest": "b" * 64,
        "observation_id": "obs-s",
        "prior_observation_manifest_sha256": None,
        "batch_id": "batch-s",
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "authority_generation": 1,
        "holder_ref": "holder-m-1",
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "corrected_ts": None,
        "producer_commit_sha": "1" * 40,
        "external_registration_ref": "reg-s-1",
        "assigned_cell_ids": ["cell-m-01", "cell-m-02"],
    }

    # BLOCKER-3: meta["executor_repo"] = "bot" must be rejected
    with pytest.raises(c5_data.DataControlError) as bot_meta_err:
        c5_data.seal_controls(
            (c1, c2), w_ref, meta={**base_meta, "executor_repo": "bot"}
        )
    assert bot_meta_err.value.code == "invalid_executor"

    # BLOCKER-3: mismatched cutoff_ts between witness and meta rejected
    with pytest.raises(c5_data.DataControlError) as cut_mis_err:
        c5_data.seal_controls(
            (c1, c2),
            w_ref,
            meta={**base_meta, "cutoff_ts": "2026-12-20T10:09:00.000Z"},
        )
    assert cut_mis_err.value.code == "witness_cutoff_mismatch"

    # BLOCKER-3: cross-cell dispatch_id swap caught by witness
    c1_swap = c5_data.record_control(
        _cell_spec("cell-m-01"),
        {
            **_base_result(
                cell_id="cell-m-01",
                attempts=[_base_attempt(dispatch_id="m-disp-2")],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-01",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-1",
                    "last_seq": 1,
                }
            ],
        },
    )
    c2_swap = c5_data.record_control(
        _cell_spec("cell-m-02", question_id="q-002"),
        {
            **_base_result(
                cell_id="cell-m-02",
                attempts=[_base_attempt(dispatch_id="m-disp-1")],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-02",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-2",
                    "last_seq": 1,
                }
            ],
        },
    )
    swap_dir = tmp_path / "swap_delivery"
    sealed_swap = c5_data.seal_controls(
        (c1_swap, c2_swap), w_ref, meta=base_meta, dest=swap_dir
    )
    with pytest.raises(c5_data.DataControlError) as swap_err:
        c5_data.read_sealed_controls(
            swap_dir,
            sealed_swap["registration"],
            ["cell-m-01", "cell-m-02"],
            witness_root=w_dir,
        )
    assert swap_err.value.code == "witness_dispatch_mismatch"

    # BLOCKER-3: tampered confirmation/outcome caught by witness
    c1_tamp = c5_data.record_control(
        _cell_spec("cell-m-01"),
        {
            **_base_result(
                cell_id="cell-m-01",
                terminal_status="failed",
                attempts=[
                    _base_attempt(
                        dispatch_id="m-disp-1",
                        confirmation="proved_unsent",
                        outcome="failed",
                    )
                ],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-01",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-1",
                    "last_seq": 1,
                }
            ],
        },
    )
    tamp_dir = tmp_path / "tamp_conf_delivery"
    sealed_tamp = c5_data.seal_controls(
        (c1_tamp, c2), w_ref, meta=base_meta, dest=tamp_dir
    )
    with pytest.raises(c5_data.DataControlError) as tamp_err:
        c5_data.read_sealed_controls(
            tamp_dir,
            sealed_tamp["registration"],
            ["cell-m-01", "cell-m-02"],
            witness_root=w_dir,
        )
    assert tamp_err.value.code == "witness_dispatch_mismatch"

    # BLOCKER-3: duplicate dispatch_id across two cells rejected at seal
    c2_dup = c5_data.record_control(
        _cell_spec("cell-m-02", question_id="q-002"),
        {
            **_base_result(
                cell_id="cell-m-02",
                attempts=[_base_attempt(dispatch_id="m-disp-1")],
            ),
            "streams": [
                {
                    "cell_id": "cell-m-02",
                    "producer_id": "m-nl2sql-prod-1",
                    "stream_id": "stream-2",
                    "last_seq": 1,
                }
            ],
        },
    )
    with pytest.raises(c5_data.DataControlError) as dup_disp_err:
        c5_data.seal_controls((c1, c2_dup), w_ref, meta=base_meta)
    assert dup_disp_err.value.code == "duplicate_dispatch_id"

    # MAJOR-6: not_run with saved_result and turn_seq > max_turns rejected
    with pytest.raises(c5_data.DataControlError) as nr_err:
        c5_data.record_control(
            _cell_spec("cell-nr-bad"),
            {
                "observation_mode": "synthetic",
                "progress_state": "not_run",
                "terminal_status": None,
                "stop_or_unrun_reason": "deferred",
                "input_digest": "a" * 64,
                "saved_result": {"sql_text": "SELECT 1"},
            },
        )
    assert nr_err.value.code == "not_run_invariant_violation"

    with pytest.raises(c5_data.DataControlError) as mt_err:
        c5_data.record_control(
            _cell_spec("cell-mt-bad", max_turns=1),
            {**_base_result(cell_id="cell-mt-bad"), "turn_seq": 2},
        )
    assert mt_err.value.code == "max_turns_exceeded"

    # BLOCKER-3: on-disk controls.jsonl with saved_result MUST be rejected
    ok_dir = tmp_path / "ok_delivery"
    sealed_ok = c5_data.seal_controls(
        (c1, c2), w_ref, meta=base_meta, dest=ok_dir
    )
    leak_dir = tmp_path / "leak_delivery"
    leak_dir.mkdir()
    orig_lines = (
        (ok_dir / "controls.jsonl").read_text(encoding="utf-8").splitlines()
    )
    leaked_row = json.loads(orig_lines[0])
    leaked_row["saved_result"] = {"sql_text": "SELECT secret"}
    leaked_bytes = (
        audit_common.canonical_json_bytes(leaked_row)
        + b"\n"
        + orig_lines[1].encode("utf-8")
        + b"\n"
    )
    (leak_dir / "controls.jsonl").write_bytes(leaked_bytes)
    leaked_manifest = json.loads(
        (ok_dir / "control-manifest.json").read_text(encoding="utf-8")
    )
    leaked_manifest["controls_file"]["sha256"] = audit_common.sha256_bytes(
        leaked_bytes
    )
    leaked_manifest["controls_file"]["byte_length"] = len(leaked_bytes)
    leaked_m_bytes = audit_common.canonical_json_bytes(leaked_manifest) + b"\n"
    (leak_dir / "control-manifest.json").write_bytes(leaked_m_bytes)
    leaked_reg = {
        **dict(sealed_ok["registration"]),
        "control_manifest_sha256": audit_common.sha256_bytes(leaked_m_bytes),
    }
    with pytest.raises(c5_data.DataControlError) as leak_err:
        c5_data.read_sealed_controls(
            leak_dir, leaked_reg, ["cell-m-01", "cell-m-02"]
        )
    assert leak_err.value.code in {
        "forbidden_private_payload",
        "unexpected_field",
    }

    # BLOCKER-3: assigned_cell_ids as str rejected
    with pytest.raises(c5_data.DataControlError) as str_ids_err:
        c5_data.read_sealed_controls(
            ok_dir, sealed_ok["registration"], "cell-m-01"
        )
    assert str_ids_err.value.code == "invalid_type"


def test_observation_mode_and_regrade_full_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import exp_nl2sql
    from scripts import c5_data

    sql = "SELECT gene FROM t"
    rule_ent = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "entity",
        "expected": "OsNAC1",
    }

    # BLOCKER-4: missing observation_mode -> NOT attribution_eligible
    saved_no_obs = {
        "input_variant": "original",
        "sql_text": sql,
        "query_data": [[{"col": "g"}], [{"cell_value": "OsNAC1"}]],
        "execution_status": "ok",
        "final_answer": "OsNAC1",
        "sql_validation": _sql_evidence(sql, verdict="valid"),
        "service_version": "svc-1",
        "data_snapshot_version": "snap-1",
    }
    g_no_obs = c5_data.regrade(saved_no_obs, rule_ent)
    j_no_obs = exp_nl2sql.judge_saved(saved_no_obs, rule_ent)
    assert g_no_obs["attribution_eligible"] is False
    assert "missing_observation_mode" in g_no_obs["non_attributable_reasons"]
    assert j_no_obs["attribution_eligible"] is False
    assert "missing_observation_mode" in j_no_obs["non_attributable_reasons"]

    # BLOCKER-4: observed with versions & full result -> attribution_eligible
    saved_obs = {**saved_no_obs, "observation_mode": "observed"}
    assert c5_data.regrade(saved_obs, rule_ent)["attribution_eligible"] is True
    assert (
        exp_nl2sql.judge_saved(saved_obs, rule_ent)["attribution_eligible"]
        is True
    )

    # MAJOR-5: cancelled / parse_error / failed with no SQL -> sql_valid None
    for st in ("cancelled", "parse_error", "failed"):
        case = {
            "input_variant": "original",
            "observation_mode": "synthetic",
            "sql_text": None,
            "query_data": "NA",
            "execution_status": st,
            "final_answer": None,
        }
        g_st = c5_data.regrade(case, rule_ent)
        j_st = exp_nl2sql.judge_saved(case, rule_ent)
        assert g_st["sql_valid"] is None
        assert g_st["sql_valid_status"] == "unknown"
        assert j_st["sql_valid"] is None
        assert j_st["sql_valid_status"] == "unknown"

    # MAJOR-5: strict bool/tolerance & "sequence length count" parity
    seq_len_saved = {
        "input_variant": "original",
        "observation_mode": "observed",
        "sql_text": "SELECT LENGTH(seq) FROM t",
        "query_data": [[{"col": "len"}], [{"cell_value": "42.0"}]],
        "execution_status": "ok",
        "final_answer": "42",
        "sql_validation": _sql_evidence(
            "SELECT LENGTH(seq) FROM t", verdict="valid"
        ),
        "service_version": "svc-1",
        "data_snapshot_version": "snap-1",
    }
    seq_rule = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "sequence length count",
        "expected": "42",
    }
    g_seq = c5_data.regrade(seq_len_saved, seq_rule)
    j_seq = c5_data.regrade(
        seq_len_saved, seq_rule, judge_fn=exp_nl2sql.judge_saved
    )
    assert (
        g_seq["sql_valid"],
        g_seq["executed"],
        g_seq["result_ok"],
        g_seq["answer_ok"],
    ) == (1, 1, 1, 1)
    assert g_seq["regrade_digest"] == j_seq["regrade_digest"]

    # Non-bool truncated & bool/NaN tolerance rejected on both sides
    with pytest.raises(c5_data.DataControlError):
        c5_data.regrade({**saved_obs, "truncated": "false"}, rule_ent)
    with pytest.raises(ValueError):
        exp_nl2sql.judge_saved({**saved_obs, "truncated": "false"}, rule_ent)
    with pytest.raises(c5_data.DataControlError):
        c5_data.regrade(saved_obs, {**rule_ent, "abs_tol": True})
    with pytest.raises(ValueError):
        exp_nl2sql.judge_saved(saved_obs, {**rule_ent, "abs_tol": True})
    with pytest.raises(c5_data.DataControlError):
        c5_data.regrade(saved_obs, {**rule_ent, "rel_tol": float("nan")})
    with pytest.raises(ValueError):
        exp_nl2sql.judge_saved(
            saved_obs, {**rule_ent, "rel_tol": float("nan")}
        )
    # sql_validation with sql_text=None must NOT pass sql_digest check
    ev_none = {
        "method": "static_sql_parser_v1",
        "verdict": "valid",
        "sql_digest": "a" * 64,
        "evidence_digest": "b" * 64,
    }
    none_sql = {
        **saved_obs,
        "sql_text": None,
        "execution_status": "no_sql",
        "sql_validation": ev_none,
    }
    # Surrogate in sql_text raises sanitized error (never raw Unicode error)
    surrogate_case = {**saved_obs, "sql_text": "SELECT '\ud800'"}
    with pytest.raises(c5_data.DataControlError) as surr_c5:
        c5_data.regrade(surrogate_case, rule_ent)
    assert surr_c5.value.__cause__ is None
    with pytest.raises(ValueError) as surr_a:
        exp_nl2sql.judge_saved(surrogate_case, rule_ent)
    assert surr_a.value.__cause__ is None

    assert c5_data.regrade(none_sql, rule_ent)["sql_valid"] == 0
    assert exp_nl2sql.judge_saved(none_sql, rule_ent)["sql_valid"] == 0


def test_witness_failure_pauses_cell_and_permit_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DATAAGENT_SRC))
    import nl2sql
    from scripts import c5_control

    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id="exp-c5-m-01",
        holder_ref="holder-wf",
        process_identity="proc-wf-1",
    )
    ws = c5_control.ControlWorkspace(
        tmp_path / "wf_ws.sqlite",
        experiment_id="exp-c5-m-01",
        batch_id="batch-wf",
        observation_id="obs-wf",
        plan_digest="e" * 64,
        authority_registry=reg,
        grant=grant,
    )
    ws.register_cell(_cell_spec("cell-wf", turn_cap=3, scenario_cap=5))
    ws.register_cell(_cell_spec("cell-san", turn_cap=3, scenario_cap=5))

    class _FailingWitness(c5_control.ControlWitnessCustodian):
        def record_send(self, entry: Any) -> Any:
            raise c5_control.ControlError("witness_io_error", "witness")

    witness = _FailingWitness(
        custodian_id="cust-wf",
        experiment_id="exp-c5-m-01",
        batch_id="batch-wf",
        observation_id="obs-wf",
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws, witness=witness, producer_id="m-wf"
    )
    clock = _make_fixed_clock()

    # MAJOR-6: mismatched explicit permit rejected
    wrong_permit = ws.reserve(
        {
            "cell_id": "cell-san",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-san-1",
            "call_id": "c-san-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-san-1",
            "created_ts": clock(),
        }
    )
    with pytest.raises(c5_control.ControlError) as pm_err:
        dispatcher.make_nl2sql_hooks(
            {
                "cell_id": "cell-wf",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-wf-1",
                "call_id": "c-wf-1",
                "attempt_no": 1,
                "dispatch_id": "m-d-wf-1",
                "stream_id": "s-wf",
            },
            clock_ts=clock,
            permit=wrong_permit,
        )
    assert pm_err.value.code == "permit_mismatch"

    # MAJOR-6: witness failure during send pauses cell and blocks next reserve
    def _ok_send(session: Any, request: Any, **kwargs: Any) -> Any:
        resp = requests.Response()
        resp.status_code = 200
        resp._content = json.dumps(
            {"sql_text": "SELECT 1", "query_data": [[], [{"cell_value": "x"}]]}
        ).encode("utf-8")
        return resp

    monkeypatch.setattr(requests.Session, "send", _ok_send)
    auth_cb, obs_cb = dispatcher.make_nl2sql_hooks(
        {
            "cell_id": "cell-wf",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-wf-1",
            "call_id": "c-wf-1",
            "attempt_no": 1,
            "dispatch_id": "m-d-wf-1",
            "stream_id": "s-wf",
        },
        clock_ts=clock,
    )
    agent = nl2sql.NL2SQLAgent(
        SQL_CFG,
        "tok",
        authorize_send=auth_cb,
        observe_event=obs_cb,
        require_authorization=True,
    )
    with pytest.raises(c5_control.ControlError) as wf_err:
        agent.call_nl2sql_structured("q", "1")
    assert wf_err.value.code == "witness_write_failed"
    assert ws.cell_state("cell-wf")["paused_flag"] == 1
    with pytest.raises(c5_control.ControlError) as blocked_err:
        ws.reserve(
            {
                "cell_id": "cell-wf",
                "turn_id": "t1",
                "turn_seq": 1,
                "run_id": "mrun-wf-1",
                "call_id": "c-wf-2",
                "attempt_no": 1,
                "dispatch_id": "m-d-wf-2",
                "created_ts": clock(),
            }
        )
    assert blocked_err.value.code == "cell_paused"

    # MAJOR-6: dispatch sanitizes raw upstream error_reason
    good_wit = c5_control.ControlWitnessCustodian(
        custodian_id="cust-san",
        experiment_id="exp-c5-m-01",
        batch_id="batch-wf",
        observation_id="obs-wf",
    )
    san_disp = c5_control.ControlDispatcher(
        workspace=ws, witness=good_wit, producer_id="m-san"
    )
    ws.settle(
        {
            "dispatch_id": "m-d-san-1",
            "dispatch_confirmation": "proved_unsent",
            "outcome": "failed",
            "settled_ts": clock(),
        }
    )
    res = san_disp.dispatch(
        {
            "cell_id": "cell-san",
            "turn_id": "t1",
            "turn_seq": 1,
            "run_id": "mrun-san-1",
            "call_id": "c-san-2",
            "attempt_no": 1,
            "dispatch_id": "m-d-san-2",
            "stream_id": "s-san",
        },
        lambda: {
            "status": "service_error",
            "error_reason": "Bearer secret-token /home/user/private",
        },
        clock_ts=clock,
    )
    assert "secret-token" not in str(res["error_reason"])
    assert res["error_reason"] == "upstream_error"
    ws.close()
