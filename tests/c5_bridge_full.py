"""Manuscript Task 28 full bridge (prepare-full / register / check-full).

Strictly stdlib + local ``scripts.*`` modules only (safe under ``python3 -S``,
zero third-party or Bot imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT_STR = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT_STR not in sys.path:
        sys.path.insert(0, _REPO_ROOT_STR)

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_control
from scripts import c5_data
from scripts import c5_plan
from scripts import c5_reader
from scripts import c5_report
from scripts import c5_revisions

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
VENDORED_CONTRACT_DIR: Path = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
)

FULL_EXPERIMENT_ID = "exp-c5-full-01"
FULL_PLAN_VERSION = "plan-full-v1"
DEFAULT_OBSERVATION_ID = "obs-full-w1"
DEFAULT_CUTOFF_TS = "2026-12-19T10:05:00.000Z"
DEFAULT_EXPORTED_TS = "2026-12-19T10:06:00.000Z"
ALLOWED_OFFLINE_SCOPE = "offline_synthetic"
EXPECTED_SOURCE_REPO = "Phytomni-Bot"
EXPECTED_SOURCE_PATH = "docs/contracts/bot-run-config/v1"

BOT_JOB_MAP: tuple[tuple[str, str], ...] = (
    ("job-b01", "batch-full-b1"),
    ("job-b02", "batch-full-b2"),
)
MAN_CONTROL_BATCH_ID = "batch-full-m1"
MAN_CONTROL_CUSTODIAN_ID = "m-custodian-egress-01"
MAN_CONTROL_HOLDER_REF = "m-holder-full-01"
MAN_CONTROL_PRODUCER_ID = "m-nl2sql-prod-1"

COVERAGE_GAPS: tuple[str, ...] = (
    "live_llm_provider_http_transport",
    "live_css_retrieval_and_external_rerank_transport",
    "live_relay_gateway_network_transport",
    "live_nl2sql_service_network_transport",
    "real_agent_graph_dispatch_offline_double",
    "relay_gateway_controlled_double_cli_wiring",
    "multi_turn_dialogue_script_playback_cli_wiring",
    "pause_handover_resume_recovery_cli_wiring",
)
PENDING_LIVE_VERIFICATION: tuple[str, ...] = (
    "controlled_real_deployment_manifest_attestation",
    "live_provider_seed_verification",
    "live_external_rerank_degradation_probe",
    "live_multi_turn_human_approval_resume",
)

_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_EXTRA_CANARIES: tuple[bytes, ...] = (
    b"PROMPT_CANARY",
    b"SECRET_PROMPT_CANARY",
    b"PRIVATE_ARM_LABEL_CANARY",
    b"SYNTHETIC_GOLD_PRIVATE_CANARY",
)
_BOT_WITNESS_REQUIRED = frozenset(
    {"witness.json", "streams.json", "sends.jsonl", "attestations.json"}
)
_BOT_WITNESS_DOC_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "witness_ref",
        "observed_dispatches",
        "stream_directory",
    }
)
_BOT_ATT_DOC_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "custodian_id",
        "custodian_kind",
        "witness_ref",
        "cutoff_ts",
        "witness_manifest_sha256",
        "streams_sha256",
        "sends_sha256",
        "metering_boundaries",
        "tool_categories",
        "zero_call_close_conditions",
        "initial_streams",
        "stream_details",
        "zero_call_cells",
        "cell_attestations",
    }
)
_BOT_CELL_ATT_KEYS = frozenset(
    {
        "cell_id",
        "stream_ids",
        "dispatch_count",
        "tool_dispatch_count",
        "confirmed_sent_count",
        "failed_count",
        "proved_unsent_count",
        "unknown_count",
        "zero_call",
        "zero_tool_call",
        "verified",
        "reasons",
    }
)
_M_WITNESS_REQUIRED = frozenset(
    {"witness.json", "streams.json", "sends.jsonl"}
)
_REV_EV_REQUIRED = frozenset(
    {
        "schema_version",
        "kind",
        "common_cause_checked",
        "common_cause_resolved",
        "fact_time",
        "discovery_time",
        "exported_ts",
        "revision_reason",
        "revision_evidence_refs",
        "changed_cell_ids",
        "root_cause_scope",
    }
)
_REV_EV_OPTIONAL = frozenset({"scenario_shared_evidence_refs"})
_PUBLISHED_OUT_FILES = (
    "dispositions.jsonl",
    "pairs.jsonl",
    "exclusions.jsonl",
    "budget.jsonl",
    "coverage.json",
    "analysis-lock.json",
)
_JOB_ALLOWED_PRE = frozenset({"projection.json", "binding.json"})
_JOB_ALLOWED_POST = frozenset(
    {
        "projection.json",
        "binding.json",
        "delivery",
        "registration.json",
        "delivery_rev2",
        "registration_rev2.json",
    }
)


class FullBridgeError(ValueError):
    """Sanitized full-bridge error carrying only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


FULL_BRIDGE_ERROR_TYPES = (
    FullBridgeError,
    c5_plan.PlanContractError,
    c5_reader.ReaderError,
    c5_audit.AuditError,
    c5_report.ReportError,
    c5_data.DataControlError,
    c5_control.ControlError,
    c5_revisions.RevisionError,
)


def _sha_tag(tag: str) -> str:
    return audit_common.canonical_json_digest({"tag": tag})


def _utc_now_ts() -> str:
    now = datetime.now(timezone.utc)
    ms = now.microsecond // 1000
    return now.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


def _dynamic_trust_window() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end = (now + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return start, end


def current_man_git_head(repo_root: Path = REPO_ROOT) -> str:
    """Return the exact 40-hex git HEAD SHA of the Manuscript checkout."""
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                os.fspath(repo_root),
                "rev-parse",
                "--verify",
                "HEAD",
            ],
            check=True,
            capture_output=True,
        )
        sha = proc.stdout.decode("utf-8", "strict").strip()
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError):
        raise FullBridgeError("git_head_unavailable", "reader_sha") from None
    if not _COMMIT_RE.fullmatch(sha):
        raise FullBridgeError("git_head_unavailable", "reader_sha") from None
    return sha


def _arm(
    arm_id: str,
    cfg: str,
    wf: str,
    model: str,
    ev_mode: str,
    *,
    scope: str = "full_workflow",
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "requested_config": cfg,
        "workflow_profile": wf,
        "model_profile": model,
        "intervention_scope": scope,
        "stage_key": None,
        "evidence_mode": ev_mode,
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
        "arm_label_private": f"PRIVATE_ARM_LABEL_CANARY_{arm_id}",
    }


def _scenario(
    sc_id: str,
    q_id: str,
    *,
    max_turns: int = 1,
    script_digest: str | None = None,
    script_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "scenario_id": sc_id,
        "question_id": q_id,
        "input_source_stratum": "independent",
        "initial_goal_id": f"goal-{sc_id}",
        "initial_goal_digest": audit_common.canonical_json_digest(
            {"goal": sc_id}
        ),
        "material_refs": [],
        "script_digest": script_digest,
        "script_rules": script_rules,
        "budget_policy": {
            "turn_tool_cap": 2,
            "scenario_tool_cap": 4,
            "max_turns": max_turns,
            "unit": "actual_outbound_attempt",
        },
        "gold": {
            "species": "Oryza sativa",
            "answer_key": f"SYNTHETIC_GOLD_PRIVATE_CANARY_{sc_id}",
        },
        "reviewers": [f"REV-PRIVATE-FULL-{sc_id}"],
    }


def _cell(
    cid: str,
    sc_id: str,
    arm_id: str,
    batch_id: str,
    exec_repo: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "cell_id": cid,
        "scenario_id": sc_id,
        "replicate_id": "rep-1",
        "arm_id": arm_id,
        "batch_id": batch_id,
        "executor_repo": exec_repo,
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": seed,
    }


def build_full_plan() -> c5_plan.Row:
    """Build the frozen Task 28 full scenario matrix plan."""
    script_rules = {
        "script_version": "dlg-v1",
        "allowed_visible_turns": ["current"],
    }
    script_dig = audit_common.canonical_json_digest(script_rules)
    arms = [
        _arm("arm-m0-w0", "cfg-chat-a-v1", "chat-direct-v1",
             "model-profile-a", "none"),
        _arm("arm-m1-w0", "cfg-chat-b-v1", "chat-direct-v1",
             "model-profile-b", "none"),
        _arm("arm-m0-w1", "cfg-know-a-v1", "knowledge-hybrid-v1",
             "model-profile-a", "matched_retrieval_autonomous"),
        _arm("arm-m1-w1", "cfg-know-b-v1", "knowledge-hybrid-v1",
             "model-profile-b", "matched_retrieval_autonomous"),
        _arm("arm-dom-chat", "cfg-chat-a-v1", "chat-direct-v1",
             "model-profile-a", "none"),
        _arm("arm-dom-know-relay", "cfg-know-auto-a-v1", "knowledge-auto-v1",
             "model-profile-a", "matched_retrieval_autonomous"),
        _arm("arm-dom-data", "cfg-data-a-v1", "data-nl2sql-v1",
             "model-profile-a", "matched_retrieval_autonomous"),
        _arm("arm-dom-review", "cfg-review-a-v1", "review-deep-v1",
             "model-profile-a", "matched_retrieval_autonomous"),
        _arm("arm-m-nl2sql", "cfg-m-nl2sql-v1", "m-nl2sql-control-v1",
             "external-nl2sql-control", "matched_retrieval_autonomous",
             scope="external_nl2sql"),
    ]
    scenarios = [
        _scenario("sc-full-matrix-01", "q-full-matrix-01"),
        _scenario(
            "sc-full-dialogue-01",
            "q-full-dialogue-01",
            max_turns=2,
            script_digest=script_dig,
            script_rules=script_rules,
        ),
        _scenario("sc-full-domain-01", "q-full-domain-01"),
        _scenario("sc-full-nl2sql-01", "q-full-nl2sql-01"),
    ]
    cells = [
        _cell("cell-m0-w0-r1", "sc-full-matrix-01", "arm-m0-w0",
              "batch-full-b1", "bot", 41),
        _cell("cell-m1-w0-r1", "sc-full-matrix-01", "arm-m1-w0",
              "batch-full-b1", "bot", 42),
        _cell("cell-m0-w1-r1", "sc-full-matrix-01", "arm-m0-w1",
              "batch-full-b1", "bot", 43),
        _cell("cell-m1-w1-r1", "sc-full-matrix-01", "arm-m1-w1",
              "batch-full-b1", "bot", 44),
        _cell("cell-dom-chat-r1", "sc-full-dialogue-01", "arm-dom-chat",
              "batch-full-b2", "bot", 51),
        _cell("cell-dom-know-r1", "sc-full-matrix-01", "arm-dom-know-relay",
              "batch-full-b2", "bot", 52),
        _cell("cell-dom-data-r1", "sc-full-nl2sql-01", "arm-dom-data",
              "batch-full-b2", "bot", 53),
        _cell("cell-dom-review-r1", "sc-full-domain-01", "arm-dom-review",
              "batch-full-b2", "bot", 54),
        _cell("cell-m-nl2sql-r1", "sc-full-nl2sql-01", "arm-m-nl2sql",
              MAN_CONTROL_BATCH_ID, "manuscript", 61),
    ]
    comparisons = [
        {
            "comparison_id": "cmp-2x2-model-w0",
            "arm_a_id": "arm-m0-w0",
            "arm_b_id": "arm-m1-w0",
            "comparison_unit": "single_turn",
            "target_factor": "model",
            "allowed_changed_fields": [
                "bound_model",
                "deployment_verified_version",
            ],
            "expected_direction": "left_to_right",
            "applicable_stages": ["chat_generate"],
            "non_target_constraints": ["evidence_mode", "workflow_profile"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "cell-m0-w0-r1",
                    "right_cell_id": "cell-m1-w0-r1",
                }
            ],
        },
        {
            "comparison_id": "cmp-2x2-model-w1",
            "arm_a_id": "arm-m0-w1",
            "arm_b_id": "arm-m1-w1",
            "comparison_unit": "single_turn",
            "target_factor": "model",
            "allowed_changed_fields": [
                "bound_model",
                "deployment_verified_version",
            ],
            "expected_direction": "left_to_right",
            "applicable_stages": ["retrieve_and_generate"],
            "non_target_constraints": ["evidence_mode", "workflow_profile"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "cell-m0-w1-r1",
                    "right_cell_id": "cell-m1-w1-r1",
                }
            ],
        },
        {
            "comparison_id": "cmp-workflow-know-relay",
            "arm_a_id": "arm-m0-w1",
            "arm_b_id": "arm-dom-know-relay",
            "comparison_unit": "single_turn",
            "target_factor": "workflow",
            "allowed_changed_fields": [
                "workflow_profile",
                "workflow_version",
                "external_rerank_policy",
            ],
            "expected_direction": "two_sided",
            "applicable_stages": ["retrieve_and_generate"],
            "non_target_constraints": ["bound_model", "evidence_mode"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "cell-m0-w1-r1",
                    "right_cell_id": "cell-dom-know-r1",
                }
            ],
        },
        {
            "comparison_id": "cmp-nl2sql-bot-vs-man",
            "arm_a_id": "arm-m-nl2sql",
            "arm_b_id": "arm-dom-data",
            "comparison_unit": "single_turn",
            "target_factor": "nl2sql_service",
            "allowed_changed_fields": [
                "workflow_profile",
                "workflow_version",
                "service_version",
            ],
            "expected_direction": "two_sided",
            "applicable_stages": ["chat_generate"],
            "non_target_constraints": ["evidence_mode"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "cell-m-nl2sql-r1",
                    "right_cell_id": "cell-dom-data-r1",
                }
            ],
        },
    ]
    return c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": FULL_EXPERIMENT_ID,
            "plan_version": FULL_PLAN_VERSION,
            "batches": [
                "batch-full-b1",
                "batch-full-b2",
                MAN_CONTROL_BATCH_ID,
            ],
            "arms": arms,
            "scenarios": scenarios,
            "cells": cells,
            "comparisons": comparisons,
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-full-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-full-v1",
                "blinding_version": "blind-full-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )


def _collect_report_canary_tokens(plan: c5_plan.Row) -> tuple[bytes, ...]:
    tokens: set[bytes] = set(_EXTRA_CANARIES)
    for arm in plan["arms"]:
        tokens.add(str(arm["arm_label_private"]).encode("utf-8"))
    for sc in plan["scenarios"]:
        gold = sc["gold"]
        if isinstance(gold, Mapping):
            for val in gold.values():
                if isinstance(val, str) and val.strip():
                    if val != "Oryza sativa":
                        tokens.add(val.encode("utf-8"))
        for rev in sc["reviewers"]:
            tokens.add(str(rev).encode("utf-8"))
    return tuple(sorted(tokens))


def _collect_private_tokens(plan: c5_plan.Row) -> tuple[bytes, ...]:
    tokens: set[bytes] = set(_collect_report_canary_tokens(plan))
    for comp in plan["comparisons"]:
        tokens.add(str(comp["comparison_id"]).encode("utf-8"))
    ep = plan["evaluation_protocol"]
    for key in ("protocol_version", "scorer_version", "blinding_version"):
        tokens.add(str(ep[key]).encode("utf-8"))
    return tuple(sorted(tokens))


def _scan_no_leaks(
    data: bytes, tokens: Sequence[bytes], err_path: str
) -> None:
    for tok in tokens:
        if tok in data:
            raise FullBridgeError("private_leak_detected", err_path) from None


def _validate_dir_input(raw: Path | str, err_path: str) -> Path:
    if not isinstance(raw, (Path, str)):
        raise FullBridgeError("invalid_path", err_path) from None
    text = os.fspath(raw)
    if not text.strip() or "\x00" in text:
        raise FullBridgeError("invalid_path", err_path) from None
    path = Path(text)
    if ".." in path.parts:
        raise FullBridgeError("path_traversal", err_path) from None
    try:
        audit_common.reject_symlink_components(path)
    except (ValueError, OSError):
        raise FullBridgeError("symlink_rejected", err_path) from None
    return audit_common.lexical_absolute(path)


def _assert_disjoint(first: Path, second: Path, err_path: str) -> None:
    for a in (first, first.resolve(strict=False)):
        for b in (second, second.resolve(strict=False)):
            if audit_common.is_same_or_ancestor(
                a, b
            ) or audit_common.is_same_or_ancestor(b, a):
                raise FullBridgeError("path_overlap", err_path) from None


def _require_empty_dir(path: Path, err_path: str) -> None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        path.mkdir(parents=True, exist_ok=False)
        return
    except OSError:
        raise FullBridgeError("io_error", err_path) from None
    if stat.S_ISLNK(st.st_mode):
        raise FullBridgeError("symlink_rejected", err_path) from None
    if not stat.S_ISDIR(st.st_mode):
        raise FullBridgeError("invalid_path", err_path) from None
    if any(path.iterdir()):
        raise FullBridgeError("non_empty_dir", err_path) from None


def _read_regular_bytes(
    path: Path, err_path: str, *, missing_code: str = "missing_file"
) -> bytes:
    try:
        audit_common.reject_symlink_components(path)
        st = path.lstat()
    except FileNotFoundError:
        raise FullBridgeError(missing_code, err_path) from None
    except (ValueError, OSError):
        raise FullBridgeError("symlink_rejected", err_path) from None
    if stat.S_ISLNK(st.st_mode):
        raise FullBridgeError("symlink_rejected", err_path) from None
    if not stat.S_ISREG(st.st_mode):
        raise FullBridgeError("invalid_file", err_path) from None
    try:
        return path.read_bytes()
    except OSError:
        raise FullBridgeError("io_error", err_path) from None


def _parse_json_obj(raw: bytes, err_path: str) -> dict[str, Any]:
    if b"\r" in raw:
        raise FullBridgeError("invalid_json", err_path) from None
    try:
        obj = audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        raise FullBridgeError(code, err_path) from None
    if not isinstance(obj, dict):
        raise FullBridgeError("invalid_type", err_path) from None
    return obj


def _parse_jsonl_objs(raw: bytes, err_path: str) -> list[dict[str, Any]]:
    if raw == b"":
        return []
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise FullBridgeError("invalid_json", err_path) from None
    if not raw.endswith(b"\n"):
        raise FullBridgeError("invalid_json", err_path) from None
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw[:-1].split(b"\n")):
        rpath = f"{err_path}[{idx}]"
        if not line.strip():
            raise FullBridgeError("invalid_json", rpath) from None
        rows.append(_parse_json_obj(line, rpath))
    return rows


def _write_canonical_json(path: Path, obj: Any) -> bytes:
    raw = audit_common.canonical_json_bytes(obj) + b"\n"
    c5_control.write_new_regular(path, raw)
    return raw


def _resolve_witness_root(
    witness_root: Path | None, *, required: bool
) -> Path | None:
    if witness_root is not None:
        return _validate_dir_input(witness_root, "B_WITNESS")
    raw = (
        os.environ.get("B_WITNESS")
        or os.environ.get("C5_TEST_WITNESS_DIR")
        or ""
    ).strip()
    if not raw:
        if required:
            raise FullBridgeError("missing_env", "B_WITNESS") from None
        return None
    return _validate_dir_input(raw, "B_WITNESS")


def _resolve_trust_path(trust_path: Path | None) -> Path:
    if trust_path is not None:
        return _validate_dir_input(trust_path, "C5_TEST_TRUST")
    raw = os.environ.get("C5_TEST_TRUST", "").strip()
    if not raw:
        raise FullBridgeError("missing_env", "C5_TEST_TRUST") from None
    return _validate_dir_input(raw, "C5_TEST_TRUST")


def _verify_vendored_source(
    vendored_pack_dir: Path = VENDORED_CONTRACT_DIR,
) -> dict[str, Any]:
    try:
        src = c5_reader.verify_vendored_pack(vendored_pack_dir)
    except OSError:
        raise FullBridgeError("io_error", "vendored_pack") from None
    if src["repo"] != EXPECTED_SOURCE_REPO:
        raise FullBridgeError(
            "invalid_contract_source", "source.repo"
        ) from None
    if src["path"] != EXPECTED_SOURCE_PATH:
        raise FullBridgeError(
            "invalid_contract_source", "source.path"
        ) from None
    if src["schema_version"] != c5_reader.SCHEMA_VERSION:
        raise FullBridgeError(
            "invalid_contract_source", "source.schema_version"
        ) from None
    return dict(src)


def _execute_manuscript_control(
    plan: c5_plan.Row,
    man_case: Path,
    *,
    observation_id: str,
    reader_sha: str,
    cutoff_ts: str,
    exported_ts: str,
) -> dict[str, Any]:
    """Execute Task 15 independent NL2SQL control & isolated witness."""
    m_proj = c5_plan.project(plan, "manuscript", MAN_CONTROL_BATCH_ID)
    m_cell_pub = m_proj["assigned_cells"][0]
    m_sc = m_proj["scenarios"][0]
    cid = str(m_cell_pub["cell_id"])

    reg = c5_control.ControlAuthorityRegistry()
    grant = reg.register_holder(
        experiment_id=str(plan["experiment_id"]),
        holder_ref=MAN_CONTROL_HOLDER_REF,
        process_identity="proc-m-full-01",
    )
    ws_dir = man_case / "m_workspace"
    ws_dir.mkdir(parents=True, exist_ok=False)
    ws = c5_control.ControlWorkspace(
        ws_dir / "control_ws.sqlite",
        experiment_id=str(plan["experiment_id"]),
        batch_id=MAN_CONTROL_BATCH_ID,
        observation_id=observation_id,
        plan_digest=str(plan["plan_digest"]),
        authority_registry=reg,
        grant=grant,
        expected_service_version="nl2sql-svc-1.0",
        expected_data_snapshot_version="db-snap-2026-12",
    )
    cell_spec = {
        "experiment_id": str(plan["experiment_id"]),
        "executor_repo": "manuscript",
        "cell_id": cid,
        "scenario_id": str(m_cell_pub["scenario_id"]),
        "question_id": str(m_sc["question_id"]),
        "replicate_id": str(m_cell_pub["replicate_id"]),
        "arm_id": str(m_cell_pub["arm_id"]),
        "input_variant": "original",
        "budget_policy": c5_plan.thaw_row(m_sc["budget_policy"]),
    }
    ws.register_cell(cell_spec)
    witness = c5_control.ControlWitnessCustodian(
        custodian_id=MAN_CONTROL_CUSTODIAN_ID,
        experiment_id=str(plan["experiment_id"]),
        batch_id=MAN_CONTROL_BATCH_ID,
        observation_id=observation_id,
    )
    dispatcher = c5_control.ControlDispatcher(
        workspace=ws,
        witness=witness,
        producer_id=MAN_CONTROL_PRODUCER_ID,
    )

    clock_state = {"n": 0}

    def _clock() -> str:
        val = clock_state["n"]
        clock_state["n"] += 1
        return f"2026-12-19T10:00:{val:02d}.000Z"

    sql_text = "SELECT gene FROM rice_genes WHERE symbol = 'OsNAC1'"
    sql_dig = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()
    ev_dig = hashlib.sha256(
        f"static_sql_parser_v1:valid:{sql_dig}:".encode("utf-8")
    ).hexdigest()
    in_dig = audit_common.canonical_json_digest(
        {"question_id": str(m_sc["question_id"]), "variant": "original"}
    )
    rec = c5_data.execute_control_run(
        dispatcher=dispatcher,
        cell=cell_spec,
        run_id=f"mrun-{cid}-1",
        turn_id=f"mturn-{cid}-1",
        turn_seq=1,
        business_attempt_no=1,
        call_id=f"mcall-{cid}-1",
        output_version="out-v1",
        input_digest=in_dig,
        clock_ts=_clock,
        observation_mode="synthetic",
        send_fn=lambda: {
            "sql_text": sql_text,
            "query_data": [
                [{"column_name": "gene"}],
                [{"cell_value": "OsNAC1"}],
            ],
            "status": "ok",
            "error_reason": None,
            "final_answer": "OsNAC1",
            "sql_validation": {
                "method": "static_sql_parser_v1",
                "verdict": "valid",
                "sql_digest": sql_dig,
                "evidence_digest": ev_dig,
                "reason": None,
            },
            "service_version": "nl2sql-svc-1.0",
            "data_snapshot_version": "db-snap-2026-12",
        },
    )
    ws.seal_cutoff(cutoff_ts)
    ws.close()

    m_wit_dir = man_case / "m_witness"
    wit_rcpt = witness.close_boundary(
        {
            "witness_ref": f"mwit-{MAN_CONTROL_BATCH_ID}",
            "cutoff_ts": cutoff_ts,
        },
        dest=m_wit_dir,
    )
    m_ctrl_dir = man_case / "m_control"
    sealed = c5_data.seal_controls(
        (rec,),
        {
            "experiment_id": str(plan["experiment_id"]),
            "batch_id": MAN_CONTROL_BATCH_ID,
            "observation_id": observation_id,
            "executor_repo": "manuscript",
            "witness_ref": str(wit_rcpt["witness_ref"]),
            "witness_manifest_sha256": str(
                wit_rcpt["witness_manifest_sha256"]
            ),
            "custodian_id": MAN_CONTROL_CUSTODIAN_ID,
            "cutoff_ts": cutoff_ts,
        },
        meta={
            "plan_version": str(plan["plan_version"]),
            "plan_digest": str(plan["plan_digest"]),
            "projection_digest": str(m_proj["projection_digest"]),
            "holder_ref": MAN_CONTROL_HOLDER_REF,
            "cutoff_ts": cutoff_ts,
            "exported_ts": exported_ts,
            "producer_commit_sha": reader_sha,
            "external_registration_ref": f"mreg-{MAN_CONTROL_BATCH_ID}",
            "assigned_cell_ids": [cid],
        },
        dest=m_ctrl_dir,
    )
    reg_doc = c5_control.thaw_value(sealed["registration"])
    _write_canonical_json(man_case / "m_control_registration.json", reg_doc)
    return {
        "batch_id": MAN_CONTROL_BATCH_ID,
        "cell_ids": [cid],
        "witness_ref": str(wit_rcpt["witness_ref"]),
        "control_manifest_sha256": str(sealed["manifest_bytes_sha256"]),
    }


def _load_trust_locks(
    trust_path: Path,
    *,
    expected_shas: Mapping[str, str],
    now_ts: str,
    expected_contract_version: int,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], list[dict[str, Any]]]:
    raw = _read_regular_bytes(trust_path, "C5_TEST_TRUST")
    obj = _parse_json_obj(raw, "trust")
    if "locks" in obj:
        if set(obj.keys()) != {"schema_version", "locks"}:
            raise FullBridgeError("invalid_format", "trust") from None
        sv = obj["schema_version"]
        if isinstance(sv, bool) or sv != 1:
            raise FullBridgeError(
                "invalid_schema_version", "trust.schema_version"
            ) from None
        raw_locks = obj["locks"]
        if not isinstance(raw_locks, list) or not raw_locks:
            raise FullBridgeError("invalid_type", "trust.locks") from None
    else:
        raw_locks = [obj]

    validated: list[dict[str, Any]] = []
    by_part: dict[tuple[str, str, str], dict[str, Any]] = {}
    for idx, entry in enumerate(raw_locks):
        if not isinstance(entry, dict):
            raise FullBridgeError("invalid_type", f"trust[{idx}]") from None
        vlock = c5_plan.validate_trust_lock(
            entry, expected_shas=expected_shas, now_ts=now_ts
        )
        if vlock["allowed_scope"] != ALLOWED_OFFLINE_SCOPE:
            raise FullBridgeError(
                "invalid_allowed_scope", "trust.allowed_scope"
            ) from None
        if vlock["contract_version"] != expected_contract_version:
            raise FullBridgeError(
                "invalid_contract_version", "trust.contract_version"
            ) from None
        plain = c5_plan.thaw_row(vlock)
        pkey = (
            str(plain["executor_repo"]),
            str(plain["batch_id"]),
            str(plain["observation_id"]),
        )
        if pkey in by_part:
            raise FullBridgeError("duplicate_key", f"trust[{idx}]") from None
        by_part[pkey] = plain
        validated.append(plain)
    return by_part, validated


def prepare_full(
    run_dir: Path,
    man_case: Path,
    *,
    trust_path: Path | None = None,
    witness_root: Path | None = None,
    observation_id: str | None = None,
    producer_sha: str | None = None,
    cutoff_ts: str = DEFAULT_CUTOFF_TS,
    exported_ts: str = DEFAULT_EXPORTED_TS,
    now_ts: str | None = None,
    vendored_pack_dir: Path = VENDORED_CONTRACT_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Prepare Task 28 blind Bot jobs in RUN_DIR and private state in M."""
    rdir = _validate_dir_input(run_dir, "run_dir")
    mdir = _validate_dir_input(man_case, "man_case")
    _assert_disjoint(rdir, mdir, "man_case")

    ext_trust_path = _resolve_trust_path(trust_path)
    _assert_disjoint(ext_trust_path, rdir, "C5_TEST_TRUST")
    _assert_disjoint(ext_trust_path, mdir, "C5_TEST_TRUST")

    wroot = _resolve_witness_root(witness_root, required=False)
    if wroot is not None:
        _assert_disjoint(wroot, rdir, "B_WITNESS")
        _assert_disjoint(wroot, mdir, "B_WITNESS")
        _assert_disjoint(ext_trust_path, wroot, "C5_TEST_TRUST")

    _require_empty_dir(rdir, "run_dir")
    _require_empty_dir(mdir, "man_case")

    eff_obs = (
        observation_id
        or os.environ.get("C5_OBSERVATION_ID")
        or DEFAULT_OBSERVATION_ID
    )
    if not _ID_RE.fullmatch(eff_obs):
        raise FullBridgeError("invalid_format", "observation_id") from None

    source = _verify_vendored_source(vendored_pack_dir)
    reader_sha = current_man_git_head(repo_root)
    eff_prod = (
        producer_sha
        or os.environ.get("C5_TEST_PRODUCER_SHA")
        or str(source["commit"])
    )
    if not _COMMIT_RE.fullmatch(eff_prod):
        raise FullBridgeError("invalid_commit_sha", "producer_sha") from None

    plan = build_full_plan()
    private_tokens = _collect_private_tokens(plan)
    eff_now = now_ts or _utc_now_ts()

    vf_ts, vu_ts = _dynamic_trust_window()
    bot_locks: list[dict[str, Any]] = []
    jobs_dir = rdir / "jobs"
    jobs_dir.mkdir(mode=0o755)
    job_summaries: dict[str, dict[str, Any]] = {}

    for job_id, batch_id in BOT_JOB_MAP:
        proj = c5_plan.project(plan, "bot", batch_id)
        bind = c5_plan.build_binding(plan, proj, observation_id=eff_obs)
        proj_bytes = (
            audit_common.canonical_json_bytes(c5_plan.thaw_row(proj)) + b"\n"
        )
        bind_bytes = (
            audit_common.canonical_json_bytes(c5_plan.thaw_row(bind)) + b"\n"
        )
        _scan_no_leaks(
            proj_bytes, private_tokens, f"jobs.{job_id}.projection.json"
        )
        _scan_no_leaks(
            bind_bytes, private_tokens, f"jobs.{job_id}.binding.json"
        )
        jdir = jobs_dir / job_id
        jdir.mkdir(mode=0o755)
        c5_control.write_new_regular(jdir / "projection.json", proj_bytes)
        c5_control.write_new_regular(jdir / "binding.json", bind_bytes)
        if wroot is not None:
            wsub = wroot / job_id
            _require_empty_dir(wsub, f"B_WITNESS.{job_id}")
        lock = c5_plan.thaw_row(
            c5_plan.build_trust_lock(
                experiment_id=str(plan["experiment_id"]),
                executor_repo="bot",
                batch_id=batch_id,
                observation_id=eff_obs,
                authority_generation=1,
                holder_ref="holder-full-01",
                def_sha=str(source["commit"]),
                plan_sha=reader_sha,
                producer_sha=eff_prod,
                reader_sha=reader_sha,
                contract_version=int(source["schema_version"]),
                plan_digest=str(plan["plan_digest"]),
                projection_digest=str(proj["projection_digest"]),
                allowed_scope=ALLOWED_OFFLINE_SCOPE,
                valid_from_ts=vf_ts,
                valid_until_ts=vu_ts,
                revoked=False,
            )
        )
        bot_locks.append(lock)
        job_summaries[job_id] = {
            "batch_id": batch_id,
            "projection_digest": str(proj["projection_digest"]),
            "assigned_cell_set_digest": str(proj["assigned_cell_set_digest"]),
            "assigned_cells": [
                str(c["cell_id"]) for c in proj["assigned_cells"]
            ],
        }

    # Manuscript control lock stays private in MAN_CASE (never in Bot trust)
    m_proj = c5_plan.project(plan, "manuscript", MAN_CONTROL_BATCH_ID)
    m_ctrl_lock = c5_plan.thaw_row(
        c5_plan.build_trust_lock(
            experiment_id=str(plan["experiment_id"]),
            executor_repo="manuscript",
            batch_id=MAN_CONTROL_BATCH_ID,
            observation_id=eff_obs,
            authority_generation=1,
            holder_ref=MAN_CONTROL_HOLDER_REF,
            def_sha=str(source["commit"]),
            plan_sha=reader_sha,
            producer_sha=reader_sha,
            reader_sha=reader_sha,
            contract_version=int(source["schema_version"]),
            plan_digest=str(plan["plan_digest"]),
            projection_digest=str(m_proj["projection_digest"]),
            allowed_scope=ALLOWED_OFFLINE_SCOPE,
            valid_from_ts=vf_ts,
            valid_until_ts=vu_ts,
            revoked=False,
        )
    )
    _write_canonical_json(
        mdir / "m_control_trust.json",
        {"schema_version": 1, "locks": [m_ctrl_lock]},
    )

    if ext_trust_path.exists():
        ext_by_part, ext_list = _load_trust_locks(
            ext_trust_path,
            expected_shas={
                "def_sha": str(source["commit"]),
                "reader_sha": reader_sha,
            },
            now_ts=eff_now,
            expected_contract_version=int(source["schema_version"]),
        )
        for idx, lk in enumerate(ext_list):
            if lk["executor_repo"] != "bot":
                raise FullBridgeError(
                    "unexpected_executor_lock", f"trust[{idx}].executor_repo"
                ) from None
        for job_id, batch_id in BOT_JOB_MAP:
            lock_ext = ext_by_part.get(("bot", batch_id, eff_obs))
            if lock_ext is None:
                raise FullBridgeError(
                    "trust_lock_not_found", f"trust.{batch_id}"
                ) from None
            jdir = jobs_dir / job_id
            c5_plan.verify_projection_against_trust(
                (jdir / "projection.json").read_bytes(),
                (jdir / "binding.json").read_bytes(),
                lock_ext,
                expected_shas={
                    "def_sha": str(source["commit"]),
                    "reader_sha": reader_sha,
                },
                now_ts=eff_now,
            )
    else:
        ext_trust_path.parent.mkdir(parents=True, exist_ok=True)
        _write_canonical_json(
            ext_trust_path, {"schema_version": 1, "locks": bot_locks}
        )

    _write_canonical_json(mdir / "plan.json", c5_plan.thaw_row(plan))
    _write_canonical_json(
        mdir / "scores.json",
        {
            "schema_version": 1,
            "experiment_id": str(plan["experiment_id"]),
            "single_answer": [],
            "goal_records": [],
        },
    )
    ctrl_info = _execute_manuscript_control(
        plan,
        mdir,
        observation_id=eff_obs,
        reader_sha=reader_sha,
        cutoff_ts=cutoff_ts,
        exported_ts=exported_ts,
    )
    expected_cells = sorted(str(c["cell_id"]) for c in plan["cells"])
    case_meta = {
        "schema_version": 1,
        "experiment_id": str(plan["experiment_id"]),
        "plan_version": str(plan["plan_version"]),
        "plan_digest": str(plan["plan_digest"]),
        "observation_id": eff_obs,
        "def_sha": str(source["commit"]),
        "contract_manifest_sha256": str(source["manifest_sha256"]),
        "reader_sha": reader_sha,
        "producer_sha": eff_prod,
        "jobs": job_summaries,
        "manuscript_control": ctrl_info,
        "expected_cells": expected_cells,
        "coverage_gaps": list(COVERAGE_GAPS),
        "pending_live_verification": list(PENDING_LIVE_VERIFICATION),
    }
    _write_canonical_json(mdir / "case_meta.json", case_meta)

    return {
        "schema_version": 1,
        "action": "prepare-full",
        "experiment_id": str(plan["experiment_id"]),
        "observation_id": eff_obs,
        "plan_digest": str(plan["plan_digest"]),
        "jobs": sorted(job_summaries.keys()),
        "expected_cells": expected_cells,
        "manuscript_control_batch": MAN_CONTROL_BATCH_ID,
        "trust_file": "external:C5_TEST_TRUST",
        "coverage_gaps": list(COVERAGE_GAPS),
        "pending_live_verification": list(PENDING_LIVE_VERIFICATION),
    }


def _check_proj_vs_pack(projection: c5_plan.Row, pack: c5_reader.Pack) -> None:
    arms_by_id = {str(a["arm_id"]): a for a in projection["arms"]}
    scs_by_id = {str(s["scenario_id"]): s for s in projection["scenarios"]}
    cells_by_id = {
        str(c["cell_id"]): c for c in projection["assigned_cells"]
    }
    if {str(sc["cell_id"]) for sc in pack.scenarios} != set(cells_by_id):
        raise FullBridgeError(
            "projection_batch_mismatch", "scenarios"
        ) from None
    for idx, sc in enumerate(pack.scenarios):
        cell = cells_by_id[str(sc["cell_id"])]
        arm = arms_by_id[str(cell["arm_id"])]
        psc = scs_by_id[str(cell["scenario_id"])]
        for fld, act, exp in (
            ("scenario_id", sc["scenario_id"], cell["scenario_id"]),
            ("replicate_id", sc["replicate_id"], cell["replicate_id"]),
            ("arm_id", sc["arm_id"], cell["arm_id"]),
            ("question_id", sc["question_id"], psc["question_id"]),
            ("initial_goal_id", sc["initial_goal_id"], psc["initial_goal_id"]),
            ("script_digest", sc["script_digest"], psc["script_digest"]),
            ("execution_mode", sc["execution_mode"], arm["execution_mode"]),
            ("entry_mode", sc["entry_mode"], arm["entry_mode"]),
        ):
            if act != exp:
                raise FullBridgeError(
                    "projection_batch_mismatch", f"scenarios[{idx}].{fld}"
                ) from None
    for idx, run in enumerate(pack.runs):
        cell = cells_by_id.get(str(run["cell_id"]))
        if cell is None:
            raise FullBridgeError(
                "projection_batch_mismatch", f"runs[{idx}].cell_id"
            ) from None
        arm = arms_by_id[str(cell["arm_id"])]
        for fld, act, exp in (
            ("requested_config", run["requested_config"],
             arm["requested_config"]),
            ("workflow_profile", run["workflow_profile"],
             arm["workflow_profile"]),
            ("evidence_mode", run["evidence_mode"], arm["evidence_mode"]),
            ("randomness_protocol", run["randomness_protocol"],
             arm["randomness_protocol"]),
            ("seed_requested", run["seed_requested"], cell["seed_requested"]),
        ):
            if act != exp:
                raise FullBridgeError(
                    "projection_batch_mismatch", f"runs[{idx}].{fld}"
                ) from None


def _load_bot_witness_for_audit(
    wit_dir: Path,
    pack: c5_reader.Pack,
    private_tokens: Sequence[bytes],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read & strictly verify out-of-band Bot witness directory on disk."""
    checked = _validate_dir_input(wit_dir, "B_WITNESS")
    if not checked.is_dir():
        raise FullBridgeError("missing_evidence", "witness_dir") from None
    entries = {p.name for p in checked.iterdir()}
    missing = sorted(_BOT_WITNESS_REQUIRED - entries)
    if missing:
        raise FullBridgeError("missing_evidence", missing[0]) from None
    extra = sorted(entries - _BOT_WITNESS_REQUIRED)
    if extra:
        raise FullBridgeError("unexpected_file", "witness_dir") from None

    raw_map: dict[str, bytes] = {}
    digests: dict[str, dict[str, Any]] = {}
    for fname in sorted(_BOT_WITNESS_REQUIRED):
        raw = _read_regular_bytes(
            checked / fname,
            f"witness.{fname}",
            missing_code="missing_evidence",
        )
        _scan_no_leaks(raw, private_tokens, f"witness.{fname}")
        raw_map[fname] = raw
        digests[fname] = {
            "byte_length": len(raw),
            "sha256": audit_common.sha256_bytes(raw),
        }

    w_doc = _parse_json_obj(raw_map["witness.json"], "witness.json")
    att_doc = _parse_json_obj(
        raw_map["attestations.json"], "attestations.json"
    )
    if set(w_doc.keys()) != _BOT_WITNESS_DOC_KEYS:
        raise FullBridgeError("invalid_format", "witness.json") from None
    w_sv = w_doc["schema_version"]
    if isinstance(w_sv, bool) or w_sv != 1:
        raise FullBridgeError(
            "invalid_schema_version", "witness.schema_version"
        ) from None
    if set(att_doc.keys()) != _BOT_ATT_DOC_KEYS:
        raise FullBridgeError("invalid_format", "attestations.json") from None
    att_sv = att_doc["schema_version"]
    if isinstance(att_sv, bool) or att_sv != 1:
        raise FullBridgeError(
            "invalid_schema_version", "attestations.schema_version"
        ) from None
    if att_doc["executor_repo"] != "bot":
        raise FullBridgeError(
            "witness_scope_mismatch", "attestations.executor_repo"
        ) from None
    for fld in ("experiment_id", "batch_id", "witness_ref"):
        if w_doc[fld] != pack.manifest[fld]:
            raise FullBridgeError(
                "witness_scope_mismatch", f"witness.{fld}"
            ) from None
        if att_doc[fld] != w_doc[fld]:
            raise FullBridgeError(
                "witness_scope_mismatch", f"attestations.{fld}"
            ) from None
    if att_doc["observation_id"] != pack.manifest["observation_id"]:
        raise FullBridgeError(
            "witness_scope_mismatch", "attestations.observation_id"
        ) from None

    s_raw = raw_map["streams.json"]
    if b"\r" in s_raw:
        raise FullBridgeError("invalid_json", "witness.streams.json") from None
    try:
        s_obj = audit_common.load_strict_json_bytes(s_raw)
    except audit_common.StrictJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        raise FullBridgeError(code, "witness.streams.json") from None
    if not isinstance(s_obj, list):
        raise FullBridgeError("invalid_type", "witness.streams.json") from None
    sends_raw = _parse_jsonl_objs(
        raw_map["sends.jsonl"], "witness.sends.jsonl"
    )

    w_sha = digests["witness.json"]["sha256"]
    if w_sha != pack.manifest["witness_manifest_sha256"]:
        raise FullBridgeError(
            "witness_digest_mismatch", "manifest.witness_manifest_sha256"
        ) from None
    if att_doc["witness_manifest_sha256"] != w_sha:
        raise FullBridgeError(
            "witness_digest_mismatch", "attestations.witness_manifest_sha256"
        ) from None
    if att_doc["streams_sha256"] != digests["streams.json"]["sha256"]:
        raise FullBridgeError(
            "witness_digest_mismatch", "attestations.streams_sha256"
        ) from None
    if att_doc["sends_sha256"] != digests["sends.jsonl"]["sha256"]:
        raise FullBridgeError(
            "witness_digest_mismatch", "attestations.sends_sha256"
        ) from None
    if s_obj != w_doc["stream_directory"]:
        raise FullBridgeError(
            "witness_streams_file_mismatch", "witness.streams.json"
        ) from None

    raw_cell_atts = att_doc["cell_attestations"]
    if not isinstance(raw_cell_atts, list):
        raise FullBridgeError(
            "invalid_type", "attestations.cell_attestations"
        ) from None
    unver_bounds: list[str] = []
    zero_tool_set: set[str] = set()
    for idx, ca in enumerate(raw_cell_atts):
        cpath = f"attestations.cell_attestations[{idx}]"
        if not isinstance(ca, dict) or set(ca.keys()) != _BOT_CELL_ATT_KEYS:
            raise FullBridgeError("invalid_format", cpath) from None
        if (
            not isinstance(ca["cell_id"], str)
            or not _ID_RE.fullmatch(ca["cell_id"])
            or not isinstance(ca["verified"], bool)
            or not isinstance(ca["zero_call"], bool)
            or not isinstance(ca["zero_tool_call"], bool)
            or not isinstance(ca["reasons"], list)
        ):
            raise FullBridgeError("invalid_type", cpath) from None
        if ca["verified"] is not True or ca["reasons"]:
            unver_bounds.append(f"cell:{ca['cell_id']}"[:64])
        elif ca["zero_call"] is True or ca["zero_tool_call"] is True:
            zero_tool_set.add(ca["cell_id"])

    boundary_ok = len(unver_bounds) == 0
    audit_wit: dict[str, Any] = {
        "schema_version": 1,
        "witness_kind": "bot_witness_custodian",
        "experiment_id": w_doc["experiment_id"],
        "executor_repo": "bot",
        "batch_id": w_doc["batch_id"],
        "observation_id": att_doc["observation_id"],
        "witness_ref": w_doc["witness_ref"],
        "custodian_id": att_doc["custodian_id"],
        "source_origin": att_doc["custodian_kind"],
        "cutoff_ts": att_doc["cutoff_ts"],
        "boundary_clear": boundary_ok,
        "boundary_status": "closed" if boundary_ok else "unclear",
        "unverified_boundaries": unver_bounds,
        "witness_manifest_sha256": w_sha,
        "streams_sha256": att_doc["streams_sha256"],
        "sends_sha256": att_doc["sends_sha256"],
        "attestations_sha256": digests["attestations.json"]["sha256"],
        "custodian_attestations": att_doc,
        "stream_directory": w_doc["stream_directory"],
        "observed_dispatches": w_doc["observed_dispatches"],
        "zero_call_cells": sorted(zero_tool_set),
        "sends": sends_raw,
    }
    return audit_wit, digests


def _copy_pack_to_intake(
    src_dir: Path, dst_dir: Path, private_tokens: Sequence[bytes]
) -> dict[str, dict[str, Any]]:
    dst_dir.mkdir(parents=True, exist_ok=False)
    receipts: dict[str, dict[str, Any]] = {}
    expected = ("manifest.json", *c5_reader.PACK_JSONL_FILES)
    for fname in expected:
        raw = _read_regular_bytes(src_dir / fname, fname)
        _scan_no_leaks(raw, private_tokens, f"delivery.{fname}")
        c5_control.write_new_regular(dst_dir / fname, raw)
        copied = (dst_dir / fname).read_bytes()
        if copied != raw:
            raise FullBridgeError("intake_copy_mismatch", fname) from None
        receipts[fname] = {
            "byte_length": len(raw),
            "sha256": audit_common.sha256_bytes(raw),
        }
    return receipts


def _load_manuscript_control_witness(
    m_wit_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    checked = _validate_dir_input(m_wit_dir, "m_witness")
    if not checked.is_dir():
        raise FullBridgeError("missing_evidence", "m_witness") from None
    entries = {p.name for p in checked.iterdir()}
    missing = sorted(_M_WITNESS_REQUIRED - entries)
    if missing:
        raise FullBridgeError(
            "missing_evidence", f"m_witness.{missing[0]}"
        ) from None
    extra = sorted(entries - _M_WITNESS_REQUIRED)
    if extra:
        raise FullBridgeError("unexpected_file", "m_witness") from None
    raw_map: dict[str, bytes] = {}
    digests: dict[str, dict[str, Any]] = {}
    for fname in sorted(_M_WITNESS_REQUIRED):
        raw = _read_regular_bytes(
            checked / fname,
            f"m_witness.{fname}",
            missing_code="missing_evidence",
        )
        raw_map[fname] = raw
        digests[fname] = {
            "byte_length": len(raw),
            "sha256": audit_common.sha256_bytes(raw),
        }
    w_doc = _parse_json_obj(raw_map["witness.json"], "m_witness.witness.json")
    sf = w_doc.get("streams_file")
    if (
        not isinstance(sf, dict)
        or sf.get("filename") != "streams.json"
        or sf.get("byte_length") != digests["streams.json"]["byte_length"]
        or sf.get("sha256") != digests["streams.json"]["sha256"]
    ):
        raise FullBridgeError(
            "witness_digest_mismatch", "m_witness.streams.json"
        ) from None
    df = w_doc.get("sends_file")
    if (
        not isinstance(df, dict)
        or df.get("filename") != "sends.jsonl"
        or df.get("byte_length") != digests["sends.jsonl"]["byte_length"]
        or df.get("sha256") != digests["sends.jsonl"]["sha256"]
    ):
        raise FullBridgeError(
            "witness_digest_mismatch", "m_witness.sends.jsonl"
        ) from None
    s_doc = _parse_json_obj(raw_map["streams.json"], "m_witness.streams.json")
    sends_rows = _parse_jsonl_objs(
        raw_map["sends.jsonl"], "m_witness.sends.jsonl"
    )
    if df.get("row_count") != len(sends_rows):
        raise FullBridgeError(
            "witness_digest_mismatch", "m_witness.sends.jsonl"
        ) from None
    if (
        s_doc.get("stream_directory") != w_doc.get("stream_directory")
        or s_doc.get("zero_call_cells") != w_doc.get("zero_call_cells")
    ):
        raise FullBridgeError(
            "witness_streams_file_mismatch", "m_witness.streams.json"
        ) from None
    audit_wit = {
        **w_doc,
        "source_origin": "independent_witness_custodian",
        "boundary_clear": True,
        "boundary_status": "closed",
        "witness_manifest_sha256": digests["witness.json"]["sha256"],
        "sends": sends_rows,
    }
    return audit_wit, digests


def _verify_rev2_evidence(
    mdir: Path,
    job_id: str,
    pack1: c5_reader.Pack,
    pack2: c5_reader.Pack,
) -> dict[str, Any]:
    """Verify external revision evidence and pack-vs-pack diff for rev2."""
    ev_path = mdir / "revision_evidence" / f"{job_id}.json"
    ev_raw = _read_regular_bytes(
        ev_path,
        f"revision_evidence.{job_id}",
        missing_code="missing_revision_evidence",
    )
    ev = _parse_json_obj(ev_raw, f"revision_evidence.{job_id}")
    keys = set(ev.keys())
    if not _REV_EV_REQUIRED.issubset(keys) or not keys.issubset(
        _REV_EV_REQUIRED | _REV_EV_OPTIONAL
    ):
        raise FullBridgeError(
            "invalid_format", f"revision_evidence.{job_id}"
        ) from None
    sv = ev["schema_version"]
    if isinstance(sv, bool) or sv != 1:
        raise FullBridgeError(
            "invalid_schema_version",
            f"revision_evidence.{job_id}.schema_version",
        ) from None
    if not isinstance(ev["kind"], str) or not ev["kind"].strip():
        raise FullBridgeError(
            "invalid_format", f"revision_evidence.{job_id}.kind"
        ) from None
    for bfld in ("common_cause_checked", "common_cause_resolved"):
        if not isinstance(ev[bfld], bool):
            raise FullBridgeError(
                "invalid_type", f"revision_evidence.{job_id}.{bfld}"
            ) from None
    for tfld in ("fact_time", "discovery_time", "exported_ts"):
        tval = ev[tfld]
        if not isinstance(tval, str) or not _TS_RE.fullmatch(tval):
            raise FullBridgeError(
                "invalid_format", f"revision_evidence.{job_id}.{tfld}"
            ) from None
    rc_scope = ev["root_cause_scope"]
    if (
        not isinstance(rc_scope, str)
        or rc_scope not in c5_revisions.ALLOWED_ROOT_CAUSE_SCOPES
    ):
        raise FullBridgeError(
            "invalid_root_cause_scope",
            f"revision_evidence.{job_id}.root_cause_scope",
        ) from None
    if ev["revision_reason"] != pack2.manifest["revision_reason"]:
        raise FullBridgeError(
            "revision_evidence_mismatch",
            f"revision_evidence.{job_id}.revision_reason",
        ) from None
    ev_refs = ev["revision_evidence_refs"]
    ev_cells = ev["changed_cell_ids"]
    if not isinstance(ev_refs, list) or sorted(ev_refs) != sorted(
        pack2.manifest["revision_evidence_refs"]
    ):
        raise FullBridgeError(
            "revision_evidence_mismatch",
            f"revision_evidence.{job_id}.revision_evidence_refs",
        ) from None
    if not isinstance(ev_cells, list) or sorted(ev_cells) != sorted(
        pack2.manifest["changed_cell_ids"]
    ):
        raise FullBridgeError(
            "revision_evidence_mismatch",
            f"revision_evidence.{job_id}.changed_cell_ids",
        ) from None
    fact_timing_ok = (
        ev["fact_time"] <= str(pack1.manifest["cutoff_ts"])
        and ev["discovery_time"] <= str(pack2.manifest["exported_ts"])
    )
    if not fact_timing_ok:
        raise FullBridgeError(
            "invalid_revision_timing", f"revision_evidence.{job_id}.fact_time"
        ) from None

    v1_runs = {(str(r["cell_id"]), str(r["run_id"])) for r in pack1.runs}
    v2_runs = {(str(r["cell_id"]), str(r["run_id"])) for r in pack2.runs}
    v1_disps = {str(a["dispatch_id"]) for a in pack1.attempts}
    v2_disps = {str(a["dispatch_id"]) for a in pack2.attempts}
    new_exec = bool((v2_runs - v1_runs) or (v2_disps - v1_disps))
    if new_exec:
        raise FullBridgeError(
            "post_hoc_rerun_forbidden", f"jobs.{job_id}.delivery_rev2"
        ) from None
    rc_verified = bool(
        ev["common_cause_checked"]
        and ev["common_cause_resolved"]
        and rc_scope != "unknown"
    )
    return {
        "fact_latest_ts": str(ev["fact_time"]),
        "fact_timing_verified": fact_timing_ok,
        "new_execution_detected": new_exec,
        "root_cause_scope": rc_scope,
        "root_cause_verified": rc_verified,
    }


def _verify_and_audit_bot_pack(
    *,
    delivery_dir: Path,
    reg_path: Path,
    projection: c5_plan.Row,
    lock: Mapping[str, Any],
    source: Mapping[str, Any],
    wit_dir: Path,
    private_tokens: Sequence[bytes],
    expected_revision: int,
    prior_manifest_sha: str | None = None,
) -> tuple[
    c5_reader.Pack,
    c5_audit.Audit,
    dict[str, Any],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    reg_raw = _read_regular_bytes(reg_path, "registration.json")
    _scan_no_leaks(reg_raw, private_tokens, "registration.json")
    reg = _parse_json_obj(reg_raw, "registration")
    assigned = projection["assigned_cells"]
    pack = c5_reader.read_batch(delivery_dir, reg, assigned)
    c5_reader.verify_receipts(pack)
    if pack.manifest["batch_revision"] != expected_revision:
        raise FullBridgeError(
            "revision_mismatch", "manifest.batch_revision"
        ) from None
    if (
        prior_manifest_sha is not None
        and pack.manifest["prior_manifest_sha256"] != prior_manifest_sha
    ):
        raise FullBridgeError(
            "revision_fork_detected", "manifest.prior_manifest_sha256"
        ) from None
    if pack.manifest["producer_commit"] != lock["producer_sha"]:
        raise FullBridgeError(
            "producer_commit_mismatch", "manifest.producer_commit"
        ) from None
    if pack.manifest["contract_manifest_sha256"] != source["manifest_sha256"]:
        raise FullBridgeError(
            "contract_manifest_mismatch", "manifest.contract_manifest_sha256"
        ) from None
    for fld in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "plan_digest",
        "projection_digest",
    ):
        if pack.manifest[fld] != lock[fld]:
            raise FullBridgeError(
                "trust_manifest_mismatch", f"manifest.{fld}"
            ) from None
    if (
        pack.manifest["assigned_cell_set_digest"]
        != projection["assigned_cell_set_digest"]
    ):
        raise FullBridgeError(
            "assigned_cell_set_digest_mismatch",
            "manifest.assigned_cell_set_digest",
        ) from None
    _check_proj_vs_pack(projection, pack)

    audit_wit, wit_digests = _load_bot_witness_for_audit(
        wit_dir, pack, private_tokens
    )
    # Task 22 DUAL entrypoint recomputation: audit_batch AND read_and_audit
    aud_direct = c5_audit.audit_batch(pack, audit_wit, ())
    aud_disk = c5_reader.read_and_audit_batch(
        delivery_dir, reg, assigned, audit_wit, ()
    )
    if aud_direct.audit_digest != aud_disk.audit_digest:
        raise FullBridgeError("dual_audit_mismatch", "audit") from None
    if not aud_direct.witness_verified or aud_direct.isolated:
        raise FullBridgeError("witness_audit_failed", "audit") from None
    if aud_direct.budget != "verified":
        raise FullBridgeError("budget_unverified", "audit") from None
    if aud_direct.admitted:
        raise FullBridgeError("observed_run_forbidden", "audit") from None
    return pack, aud_direct, reg, audit_wit, wit_digests


def register_full(
    run_dir: Path,
    man_case: Path,
    *,
    trust_path: Path | None = None,
    witness_root: Path | None = None,
    now_ts: str | None = None,
    vendored_pack_dir: Path = VENDORED_CONTRACT_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify Bot & Manuscript deliveries/witnesses; emit register & proof."""
    rdir = _validate_dir_input(run_dir, "run_dir")
    mdir = _validate_dir_input(man_case, "man_case")
    _assert_disjoint(rdir, mdir, "man_case")
    wroot = _resolve_witness_root(witness_root, required=True)
    assert wroot is not None
    _assert_disjoint(wroot, rdir, "B_WITNESS")
    _assert_disjoint(wroot, mdir, "B_WITNESS")

    source = _verify_vendored_source(vendored_pack_dir)
    reader_sha = current_man_git_head(repo_root)
    eff_now = now_ts or _utc_now_ts()

    plan_obj = _parse_json_obj(
        _read_regular_bytes(mdir / "plan.json", "man_case.plan.json"),
        "plan.json",
    )
    plan = c5_plan.freeze_plan(plan_obj)
    meta = _parse_json_obj(
        _read_regular_bytes(
            mdir / "case_meta.json", "man_case.case_meta.json"
        ),
        "case_meta.json",
    )
    obs_id = str(meta["observation_id"])
    private_tokens = _collect_private_tokens(plan)

    tpath = _resolve_trust_path(trust_path)
    _assert_disjoint(tpath, rdir, "C5_TEST_TRUST")
    _assert_disjoint(tpath, mdir, "C5_TEST_TRUST")
    _assert_disjoint(tpath, wroot, "C5_TEST_TRUST")

    expected_shas = {
        "def_sha": str(source["commit"]),
        "reader_sha": reader_sha,
    }
    locks_by_part, lock_list = _load_trust_locks(
        tpath,
        expected_shas=expected_shas,
        now_ts=eff_now,
        expected_contract_version=int(source["schema_version"]),
    )
    for idx, lk in enumerate(lock_list):
        if lk["executor_repo"] != "bot":
            raise FullBridgeError(
                "unexpected_executor_lock", f"trust[{idx}].executor_repo"
            ) from None

    # Check RUN_DIR top-level layout strictly
    top_entries = {p.name for p in rdir.iterdir()}
    if "plan.json" in top_entries:
        raise FullBridgeError(
            "private_plan_in_exchange", "run_dir.plan.json"
        ) from None
    if top_entries != {"jobs"}:
        raise FullBridgeError("unexpected_file", "run_dir") from None
    jobs_dir = rdir / "jobs"
    found_jobs = {p.name for p in jobs_dir.iterdir()}
    expected_jobs = {jid for jid, _ in BOT_JOB_MAP}
    if found_jobs != expected_jobs:
        raise FullBridgeError("job_inventory_mismatch", "run_dir.jobs") from (
            None
        )

    registry_entries: list[dict[str, Any]] = []
    selection_entries: list[dict[str, Any]] = []
    witnesses_list: list[dict[str, Any]] = []
    intake_receipts: dict[str, Any] = {
        "schema_version": 1,
        "observation_id": obs_id,
        "bot_jobs": {},
    }
    bot_producer_sha: str | None = None

    pending_copies: list[tuple[Path, Path, dict[str, Any]]] = []
    for job_id, batch_id in BOT_JOB_MAP:
        jdir = jobs_dir / job_id
        j_entries = {p.name for p in jdir.iterdir()}
        if j_entries - _JOB_ALLOWED_POST:
            raise FullBridgeError(
                "unexpected_file", f"jobs.{job_id}"
            ) from None
        proj_raw = _read_regular_bytes(
            jdir / "projection.json", f"jobs.{job_id}.projection.json"
        )
        bind_raw = _read_regular_bytes(
            jdir / "binding.json", f"jobs.{job_id}.binding.json"
        )
        _scan_no_leaks(
            proj_raw, private_tokens, f"jobs.{job_id}.projection.json"
        )
        _scan_no_leaks(bind_raw, private_tokens, f"jobs.{job_id}.binding.json")
        lock = locks_by_part.get(("bot", batch_id, obs_id))
        if lock is None:
            raise FullBridgeError(
                "trust_lock_not_found", f"trust.{batch_id}"
            ) from None
        bot_producer_sha = str(lock["producer_sha"])
        proj, _ = c5_plan.verify_projection_against_trust(
            proj_raw,
            bind_raw,
            lock,
            expected_shas=expected_shas,
            now_ts=eff_now,
        )
        pack1, aud1, reg1, wit1, wit1_dig = _verify_and_audit_bot_pack(
            delivery_dir=jdir / "delivery",
            reg_path=jdir / "registration.json",
            projection=proj,
            lock=lock,
            source=source,
            wit_dir=wroot / job_id,
            private_tokens=private_tokens,
            expected_revision=1,
        )
        intake_rel1 = f"intake/{job_id}/delivery"
        witnesses_list.append(wit1)
        registry_entries.append(
            {
                "pack_relpath": intake_rel1,
                "registration": reg1,
                "witness_ref": str(wit1["witness_ref"]),
            }
        )
        selected_rev = 1
        selected_msha = pack1.raw_manifest_sha256
        deliv1_rec: dict[str, Any] = {
            "source_relpath": f"jobs/{job_id}/delivery",
            "intake_relpath": intake_rel1,
            "files": {},
            "audit_digest": aud1.audit_digest,
            "witness_digests": wit1_dig,
        }
        pending_copies.append(
            (jdir / "delivery", mdir / intake_rel1, deliv1_rec)
        )
        job_rec: dict[str, Any] = {
            "batch_id": batch_id,
            "delivery": deliv1_rec,
        }

        has_rev2_dir = (jdir / "delivery_rev2").exists()
        has_rev2_reg = (jdir / "registration_rev2.json").exists()
        if has_rev2_dir != has_rev2_reg:
            raise FullBridgeError(
                "unpaired_revision_delivery", f"jobs.{job_id}"
            ) from None
        if has_rev2_dir:
            pack2, aud2, reg2, _, _ = _verify_and_audit_bot_pack(
                delivery_dir=jdir / "delivery_rev2",
                reg_path=jdir / "registration_rev2.json",
                projection=proj,
                lock=lock,
                source=source,
                wit_dir=wroot / job_id,
                private_tokens=private_tokens,
                expected_revision=2,
                prior_manifest_sha=pack1.raw_manifest_sha256,
            )
            rev2_meta = _verify_rev2_evidence(mdir, job_id, pack1, pack2)
            intake_rel2 = f"intake/{job_id}/delivery_rev2"
            registry_entries.append(
                {
                    "pack_relpath": intake_rel2,
                    "registration": reg2,
                    "witness_ref": str(wit1["witness_ref"]),
                    **rev2_meta,
                }
            )
            selected_rev = 2
            selected_msha = pack2.raw_manifest_sha256
            deliv2_rec: dict[str, Any] = {
                "source_relpath": f"jobs/{job_id}/delivery_rev2",
                "intake_relpath": intake_rel2,
                "files": {},
                "audit_digest": aud2.audit_digest,
            }
            pending_copies.append(
                (jdir / "delivery_rev2", mdir / intake_rel2, deliv2_rec)
            )
            job_rec["delivery_rev2"] = deliv2_rec

        selection_entries.append(
            {
                "executor_repo": "bot",
                "batch_id": batch_id,
                "observation_id": obs_id,
                "batch_revision": selected_rev,
                "manifest_sha256": selected_msha,
            }
        )
        intake_receipts["bot_jobs"][job_id] = job_rec

    # Verify Manuscript's own independent Task 15 NL2SQL control & witness
    m_locks_by_part, _ = _load_trust_locks(
        mdir / "m_control_trust.json",
        expected_shas=expected_shas,
        now_ts=eff_now,
        expected_contract_version=int(source["schema_version"]),
    )
    m_lock = m_locks_by_part.get(("manuscript", MAN_CONTROL_BATCH_ID, obs_id))
    if m_lock is None:
        raise FullBridgeError(
            "trust_lock_not_found", f"m_control_trust.{MAN_CONTROL_BATCH_ID}"
        ) from None
    m_reg_doc = _parse_json_obj(
        _read_regular_bytes(
            mdir / "m_control_registration.json",
            "man_case.m_control_registration.json",
        ),
        "m_control_registration",
    )
    m_assigned = tuple(
        str(c["cell_id"])
        for c in plan["cells"]
        if str(c["executor_repo"]) == "manuscript"
        and str(c["batch_id"]) == MAN_CONTROL_BATCH_ID
    )
    m_loaded = c5_data.read_sealed_controls(
        mdir / "m_control", m_reg_doc, m_assigned
    )
    m_man = m_loaded["manifest"]
    for fld in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "plan_digest",
        "projection_digest",
    ):
        if m_man[fld] != m_lock[fld]:
            raise FullBridgeError(
                "trust_manifest_mismatch", f"m_control.manifest.{fld}"
            ) from None
    if m_man["producer_commit_sha"] != m_lock["producer_sha"]:
        raise FullBridgeError(
            "producer_commit_mismatch",
            "m_control.manifest.producer_commit_sha",
        ) from None
    m_wit_doc, m_wit_dig = _load_manuscript_control_witness(mdir / "m_witness")
    m_aud = c5_audit.audit_control(
        m_loaded["manifest"], m_loaded["controls"], m_wit_doc, ()
    )
    if not m_aud.witness_verified or m_aud.isolated or m_aud.budget != (
        "verified"
    ):
        raise FullBridgeError("control_audit_failed", "m_control") from None
    if m_aud.admitted:
        raise FullBridgeError("observed_run_forbidden", "m_control") from None

    # All validations & audits passed; copy verified Bot packs to intake/
    for src_pack_dir, dst_intake_dir, rec_holder in pending_copies:
        rec_holder["files"] = _copy_pack_to_intake(
            src_pack_dir, dst_intake_dir, private_tokens
        )

    m_reg_entry = c5_revisions.build_registry_entry(
        audit=m_aud,
        exported_ts=str(m_loaded["manifest"]["exported_ts"]),
        cutoff_ts=str(m_loaded["manifest"]["cutoff_ts"]),
        manifest_raw_sha256=str(m_reg_doc["control_manifest_sha256"]),
    )
    registry_entries.append(c5_plan.thaw_row(m_reg_entry))
    selection_entries.append(
        {
            "executor_repo": "manuscript",
            "batch_id": MAN_CONTROL_BATCH_ID,
            "observation_id": obs_id,
            "batch_revision": 1,
            "manifest_sha256": m_aud.manifest_sha256,
        }
    )
    witnesses_list.append(m_wit_doc)
    intake_receipts["manuscript_control"] = {
        "batch_id": MAN_CONTROL_BATCH_ID,
        "audit_digest": m_aud.audit_digest,
        "witness_digests": m_wit_dig,
    }

    assert bot_producer_sha is not None
    deliveries_doc = {
        "schema_version": 1,
        "experiment_id": str(plan["experiment_id"]),
        "contract_manifest_sha256": str(source["manifest_sha256"]),
        "source_commits": {
            "bot_source_sha": bot_producer_sha,
            "manuscript_source_sha": reader_sha,
            "def_sha": str(source["commit"]),
            "plan_sha": reader_sha,
            "producer_sha": bot_producer_sha,
            "reader_sha": reader_sha,
        },
        "registry": registry_entries,
        "selection": selection_entries,
    }
    proof_doc = {
        "schema_version": 1,
        "experiment_id": str(plan["experiment_id"]),
        "witnesses": witnesses_list,
        "attestations": [],
        "material_digests": {
            "contract_manifest_sha256": str(source["manifest_sha256"]),
            "plan_digest": str(plan["plan_digest"]),
            "m_control_audit_digest": m_aud.audit_digest,
        },
        "bootstrap_reps": 100,
    }
    _write_canonical_json(mdir / "register.json", deliveries_doc)
    _write_canonical_json(mdir / "proof.json", proof_doc)
    _write_canonical_json(mdir / "intake_receipts.json", intake_receipts)

    return {
        "schema_version": 1,
        "action": "register",
        "experiment_id": str(plan["experiment_id"]),
        "observation_id": obs_id,
        "dual_audit_verified": True,
        "bot_jobs_registered": sorted(intake_receipts["bot_jobs"].keys()),
        "manuscript_control_audit_digest": m_aud.audit_digest,
        "selection_count": len(selection_entries),
    }


def check_full(
    run_dir: Path,
    man_case: Path,
    *,
    witness_root: Path | None = None,
) -> dict[str, Any]:
    """Independently verify published 6-file outputs and raw-byte identity."""
    rdir = _validate_dir_input(run_dir, "run_dir")
    mdir = _validate_dir_input(man_case, "man_case")
    _assert_disjoint(rdir, mdir, "man_case")
    wroot = _resolve_witness_root(witness_root, required=True)
    assert wroot is not None
    _assert_disjoint(wroot, rdir, "B_WITNESS")
    _assert_disjoint(wroot, mdir, "B_WITNESS")

    plan_obj = _parse_json_obj(
        _read_regular_bytes(mdir / "plan.json", "man_case.plan.json"),
        "plan.json",
    )
    plan = c5_plan.freeze_plan(plan_obj)
    report_canaries = _collect_report_canary_tokens(plan)

    meta = _parse_json_obj(
        _read_regular_bytes(
            mdir / "case_meta.json", "man_case.case_meta.json"
        ),
        "case_meta",
    )
    receipts = _parse_json_obj(
        _read_regular_bytes(
            mdir / "intake_receipts.json", "man_case.intake_receipts.json"
        ),
        "intake_receipts",
    )
    out_dir = mdir / "out"
    for fname in _PUBLISHED_OUT_FILES:
        raw_pub = _read_regular_bytes(out_dir / fname, f"out.{fname}")
        _scan_no_leaks(raw_pub, report_canaries, f"out.{fname}")
    lock_ver = c5_report.verify_published_outputs(out_dir)

    # Verify exact raw-byte equality: received_bytes == sent_bytes
    for job_id, job_rec in receipts["bot_jobs"].items():
        for deliv_key in ("delivery", "delivery_rev2"):
            if deliv_key not in job_rec:
                continue
            drec = job_rec[deliv_key]
            src_dir = rdir / "jobs" / job_id / deliv_key
            dst_dir = mdir / drec["intake_relpath"]
            for fname, finfo in drec["files"].items():
                sent_bytes = _read_regular_bytes(src_dir / fname, fname)
                recv_bytes = _read_regular_bytes(dst_dir / fname, fname)
                if recv_bytes != sent_bytes:
                    raise FullBridgeError(
                        "raw_bytes_mismatch", f"{job_id}.{deliv_key}.{fname}"
                    ) from None
                if (
                    len(recv_bytes) != finfo["byte_length"]
                    or audit_common.sha256_bytes(recv_bytes)
                    != finfo["sha256"]
                ):
                    raise FullBridgeError(
                        "digest_mismatch", f"{job_id}.{deliv_key}.{fname}"
                    ) from None

    cov = _parse_json_obj(
        _read_regular_bytes(out_dir / "coverage.json", "out.coverage.json"),
        "coverage.json",
    )
    disps = _parse_jsonl_objs(
        _read_regular_bytes(
            out_dir / "dispositions.jsonl", "out.dispositions.jsonl"
        ),
        "dispositions.jsonl",
    )
    pairs = _parse_jsonl_objs(
        _read_regular_bytes(out_dir / "pairs.jsonl", "out.pairs.jsonl"),
        "pairs.jsonl",
    )
    excls = _parse_jsonl_objs(
        _read_regular_bytes(
            out_dir / "exclusions.jsonl", "out.exclusions.jsonl"
        ),
        "exclusions.jsonl",
    )
    budget_rows = _parse_jsonl_objs(
        _read_regular_bytes(out_dir / "budget.jsonl", "out.budget.jsonl"),
        "budget.jsonl",
    )
    lock_doc = _parse_json_obj(
        _read_regular_bytes(
            out_dir / "analysis-lock.json", "out.analysis-lock.json"
        ),
        "analysis-lock.json",
    )

    expected_cells = sorted(str(c) for c in meta["expected_cells"])
    coverage_keys = sorted(str(row["cell_id"]) for row in disps)
    if coverage_keys != expected_cells:
        raise FullBridgeError(
            "coverage_keys_mismatch", "dispositions.jsonl"
        ) from None

    denoms = cov["denominators"]
    if denoms["planned_cells"] != len(expected_cells):
        raise FullBridgeError(
            "planned_count_mismatch", "coverage.denominators"
        ) from None
    if denoms["delivered_cells"] != len(expected_cells):
        raise FullBridgeError(
            "delivered_count_mismatch", "coverage.denominators"
        ) from None
    if (
        denoms["real_eligible_cells"] != 0
        or denoms["real_eligible_pairs"] != 0
        or denoms["real_scored_pairs"] != 0
    ):
        raise FullBridgeError(
            "observed_run_forbidden", "coverage.denominators"
        ) from None
    if denoms["synthetic_cells"] != len(expected_cells):
        raise FullBridgeError(
            "synthetic_count_mismatch", "coverage.denominators"
        ) from None
    if cov["full_cohort_releasable"] is not False:
        raise FullBridgeError(
            "synthetic_release_forbidden", "coverage.full_cohort_releasable"
        ) from None
    if cov["observation_id"] != meta["observation_id"]:
        raise FullBridgeError(
            "observation_id_mismatch", "coverage.observation_id"
        ) from None
    if (
        cov["overall"]["real_eligible"] != 0
        or cov["overall"]["synthetic_count"] != len(expected_cells)
    ):
        raise FullBridgeError(
            "observed_run_forbidden", "coverage.overall"
        ) from None
    for arm_id, arm_cov in cov["by_arm"].items():
        if arm_cov["real_eligible"] != 0:
            raise FullBridgeError(
                "observed_run_forbidden", f"coverage.by_arm.{arm_id}"
            ) from None
    for cmp_id, sp_cov in cov["strict_pairs"].items():
        if (
            sp_cov["real_eligible_pairs"] != 0
            or sp_cov["real_scored_pairs"] != 0
        ):
            raise FullBridgeError(
                "observed_run_forbidden", f"coverage.strict_pairs.{cmp_id}"
            ) from None
        for sp_grp, grp_doc in sp_cov["by_species"].items():
            if (
                grp_doc["delta"] is not None
                or grp_doc["real_denominator"] != 0
            ):
                raise FullBridgeError(
                    "observed_run_forbidden",
                    f"coverage.strict_pairs.{cmp_id}.{sp_grp}",
                ) from None
    if len(pairs) != int(denoms["planned_pairs"]):
        raise FullBridgeError(
            "pair_count_mismatch", "pairs.jsonl"
        ) from None
    for idx, prow in enumerate(pairs):
        if (
            prow["real_eligible"] is not False
            or prow["scored"] is not False
            or prow["real_scored"] is not False
            or prow["item_delta"] is not None
        ):
            raise FullBridgeError(
                "observed_run_forbidden", f"pairs[{idx}]"
            ) from None

    synth_excl_cells = sorted(
        {
            str(row["cell_id"])
            for row in excls
            if row["level"] == "cell"
            and row["reason_code"] == "synthetic_observation"
        }
    )
    if synth_excl_cells != expected_cells:
        raise FullBridgeError(
            "exclusion_coverage_mismatch", "exclusions.jsonl"
        ) from None
    if any(row["level"] in ("unexpected", "global") for row in excls):
        raise FullBridgeError(
            "unexpected_exclusion_level", "exclusions.jsonl"
        ) from None
    excl_counts = cov["exclusion_counts"]
    if (
        int(excl_counts.get("synthetic_observation", 0)) < len(expected_cells)
        or sum(int(v) for v in excl_counts.values()) != len(excls)
    ):
        raise FullBridgeError(
            "exclusion_count_mismatch", "coverage.exclusion_counts"
        ) from None

    if sorted(str(row["cell_id"]) for row in budget_rows) != expected_cells:
        raise FullBridgeError(
            "budget_coverage_mismatch", "budget.jsonl"
        ) from None
    for idx, brow in enumerate(budget_rows):
        if (
            brow["budget_status"] != "verified"
            or brow["budget_verified"] is not True
            or brow["budget_violated"] is not False
            or brow["witness_verified"] is not True
        ):
            raise FullBridgeError(
                "unexpected_budget_state", f"budget[{idx}]"
            ) from None

    for idx, row in enumerate(disps):
        if row["disposition"] != "synthetic_only":
            raise FullBridgeError(
                "unexpected_disposition", f"dispositions[{idx}]"
            ) from None
        if (
            row["real_eligible"] is not False
            or row["observation_mode"] != "synthetic"
            or row["observation_id"] != meta["observation_id"]
            or row["budget_status"] != "verified"
            or row["budget_verified"] is not True
            or row["budget_violated"] is not False
        ):
            raise FullBridgeError(
                "unexpected_cell_state", f"dispositions[{idx}]"
            ) from None

    # Verify external analysis lock matches exact on-disk input SHA-256s
    for key, fname in (
        ("manifest_file_sha256", "plan.json"),
        ("deliveries_digest", "register.json"),
        ("evidence_digest", "proof.json"),
        ("judgments_digest", "scores.json"),
    ):
        if lock_doc[key] != audit_common.sha256_file(mdir / fname):
            raise FullBridgeError(
                "analysis_lock_input_mismatch", f"analysis-lock.{key}"
            ) from None

    return {
        "schema_version": 1,
        "action": "check-full",
        "experiment_id": str(cov["experiment_id"]),
        "observation_id": str(cov["observation_id"]),
        "received_bytes_eq_sent_bytes": True,
        "coverage_keys": coverage_keys,
        "expected_cells": expected_cells,
        "real_eligible": int(denoms["real_eligible_cells"]),
        "synthetic_cells": int(denoms["synthetic_cells"]),
        "exclusion_count": len(excls),
        "analysis_lock_verified": bool(lock_ver["verified"]),
        "analysis_lock_sha256": str(lock_ver["analysis_lock_sha256"]),
        "report_digest": str(lock_ver["report_digest"]),
        "coverage_gaps": list(meta["coverage_gaps"]),
        "pending_live_verification": list(meta["pending_live_verification"]),
    }
