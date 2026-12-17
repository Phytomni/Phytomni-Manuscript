"""Offline unit and integration tests for Milestone M4-A blinded decision trial setup."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common, decision_trial


ROOT = Path(__file__).resolve().parents[1]


def _make_protocol(num_tasks: int = 4) -> dict:
    return {
        "protocol_id": "trial-proto-2026",
        "data_cutoff": "2026-07-01T00:00:00Z",
        "primary_endpoints": ["decision_accuracy", "net_improvement"],
        "time_budget_seconds": 300.0,
        "tool_budget": {"max_tool_calls": 8, "allowed_tools": ["search", "kb"]},
        "arms": list(decision_trial.TRIAL_ARMS),
        "tasks": [
            {
                "task_id": f"TASK-{idx:03d}",
                "visible_materials": f"Gene dossier {idx} functional summary",
                "evidence_ids": [f"EV-{idx:03d}-A", f"EV-{idx:03d}-B"],
            }
            for idx in range(1, num_tasks + 1)
        ],
    }


def _make_sealed_lock(protocol_dict: dict, participants: list[str], *, locked: bool = True) -> dict:
    frozen = decision_trial.freeze_trial_protocol(protocol_dict)
    judgments = [
        {
            "task_id": task.task_id,
            "participant_id": participant,
            "initial_judgment": f"initial-call-{task.task_id}-{participant}",
            "recorded_at": "2026-07-10T12:00:00Z",
        }
        for task in frozen.tasks
        for participant in participants
    ]
    return decision_trial.seal_initial_judgments(frozen, judgments, locked=locked)


def test_python_dash_s_import_and_cli_help(tmp_path):
    res_help = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/decision_trial.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--protocol" in res_help.stdout
    assert "--crosswalk-path" in res_help.stdout

    res_import = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.decision_trial as m; assert len(m.TRIAL_ARMS) == 4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr


def test_freeze_protocol_rejects_unequal_arm_budgets_and_validates_input_sha256():
    proto = _make_protocol(4)
    proto["arm_budgets"] = {
        arm: {
            "time_budget_seconds": 600.0 if arm == "expert_plus_system" else 300.0,
            "tool_budget": {"max_tool_calls": 8, "allowed_tools": ["search", "kb"]},
        }
        for arm in decision_trial.TRIAL_ARMS
    }
    with pytest.raises(ValueError, match="Unequal budget"):
        decision_trial.freeze_trial_protocol(proto)

    proto_ok = _make_protocol(4)
    frozen = decision_trial.freeze_trial_protocol(proto_ok)
    assert len(frozen.tasks) == 4
    assert all(len(t.input_sha256) == 64 for t in frozen.tasks)

    # Supplying a mismatched input_sha256 fails loudly.
    bad_proto = _make_protocol(2)
    bad_proto["tasks"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="input_sha256 mismatch"):
        decision_trial.freeze_trial_protocol(bad_proto)


def test_assignment_requires_locked_initial_judgment():
    proto = _make_protocol(4)
    participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    unlocked = _make_sealed_lock(proto, participants, locked=False)

    with pytest.raises(ValueError, match="unlocked|locked=True"):
        decision_trial.assign_trial_conditions(proto, unlocked, participants)


def test_tamper_detection_on_initial_judgment_and_post_hoc_input():
    proto = _make_protocol(4)
    participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    sealed = _make_sealed_lock(proto, participants, locked=True)

    # 1. Tamper initial_judgment text after sealing
    tampered_text = json.loads(json.dumps(sealed))
    tampered_text["records"][0]["initial_judgment"] = "post-hoc-altered-judgment"
    with pytest.raises(ValueError, match="Tampered initial_judgment_sha256"):
        decision_trial.assign_trial_conditions(proto, tampered_text, participants)

    # 2. Tamper lock_seal_sha256
    tampered_seal = json.loads(json.dumps(sealed))
    tampered_seal["lock_seal_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Tampered initial judgment lock seal"):
        decision_trial.assign_trial_conditions(proto, tampered_seal, participants)

    # 3. Swap task visible_materials after locking initial judgments
    swapped_proto = json.loads(json.dumps(proto))
    swapped_proto["tasks"][0]["visible_materials"] = "Modified materials after lock"
    with pytest.raises(ValueError, match="protocol_sha256 mismatch"):
        decision_trial.assign_trial_conditions(swapped_proto, sealed, participants)


def test_deterministic_seeded_assignment_and_no_repeated_task_per_participant():
    proto = _make_protocol(4)
    participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    sealed = _make_sealed_lock(proto, participants, locked=True)

    assign_a, _ = decision_trial.assign_trial_conditions(
        proto, sealed, participants, seed=20260714, require_all_arms_per_participant=True
    )
    assign_b, _ = decision_trial.assign_trial_conditions(
        proto, sealed, list(reversed(participants)), seed=20260714, require_all_arms_per_participant=True
    )
    assign_c, _ = decision_trial.assign_trial_conditions(
        proto, sealed, participants, seed=99999, require_all_arms_per_participant=True
    )

    assert [a.to_crosswalk_dict() for a in assign_a] == [b.to_crosswalk_dict() for b in assign_b]
    assert [a.to_crosswalk_dict() for a in assign_a] != [c.to_crosswalk_dict() for c in assign_c]

    # Every participant sees at most 1 arm per task, and covers all 4 arms across 4 tasks.
    seen_task_part = {(a.task_id, a.participant_id) for a in assign_a}
    assert len(seen_task_part) == len(assign_a) == 16
    for p in participants:
        p_arms = {a.arm for a in assign_a if a.participant_id == p}
        assert p_arms == set(decision_trial.TRIAL_ARMS)


def test_infeasible_assignment_fails_loudly():
    proto = _make_protocol(4)
    # Only 3 participants for 4 arms -> impossible without repeating a task for a participant.
    small_pool = ["PART-001", "PART-002", "PART-003"]
    sealed_small = _make_sealed_lock(proto, small_pool, locked=True)
    with pytest.raises(ValueError, match="Infeasible non-repeating cross-arm assignment"):
        decision_trial.assign_trial_conditions(proto, sealed_small, small_pool)

    # 2 tasks cannot give each participant all 4 arms without repeating a task.
    two_task_proto = _make_protocol(2)
    four_pool = ["PART-001", "PART-002", "PART-003", "PART-004"]
    sealed_two = _make_sealed_lock(two_task_proto, four_pool, locked=True)
    with pytest.raises(ValueError, match="Infeasible balanced cross-arm assignment"):
        decision_trial.assign_trial_conditions(
            two_task_proto, sealed_two, four_pool, require_all_arms_per_participant=True
        )

    # Missing initial judgment on a task drops eligible participants below 4 -> fails loudly.
    partial_lock = decision_trial.seal_initial_judgments(
        proto,
        [
            {
                "task_id": f"TASK-{t:03d}",
                "participant_id": p,
                "initial_judgment": "call",
            }
            for t in range(1, 5)
            for p in (four_pool[:3] if t == 1 else four_pool)
        ],
        locked=True,
    )
    with pytest.raises(ValueError, match="Infeasible non-repeating assignment"):
        decision_trial.assign_trial_conditions(proto, partial_lock, four_pool)


def test_crosswalk_outside_repo_with_0600_0700_and_blinded_sheet_strips_leaks(tmp_path):
    proto = _make_protocol(4)
    participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    sealed = _make_sealed_lock(proto, participants, locked=True)

    # Reject in-repo crosswalk
    in_repo_crosswalk = ROOT / "local_exports" / "decision-trial" / "leaked_crosswalk.json"
    out_dir = tmp_path / "trial_out"
    with pytest.raises(ValueError, match="inside the repository"):
        decision_trial.export_decision_trial(
            proto,
            sealed,
            participants,
            output_dir=out_dir,
            crosswalk_path=in_repo_crosswalk,
        )

    ext_crosswalk = tmp_path / "private_keys" / "crosswalk.json"
    session_records = [
        {
            "task_id": "TASK-001",
            "participant_id": "PART-001",
            "elapsed_seconds": 299.5,
            "timeout_flag": True,
            "missing_record_flag": False,
            "evidence_ids": ["EV-SESS-1"],
            "final_response": "Tentative candidate summary",
            "arm": "expert_plus_system",
            "model_identity": "secret-model-x",
            "post_hoc_outcome": "correct",
        },
        {
            "task_id": "TASK-001",
            "participant_id": "PART-002",
            "elapsed_seconds": None,
            "timeout_flag": False,
            "missing_record_flag": True,
            "evidence_ids": [],
            "final_response": "",
        },
    ]

    result = decision_trial.export_decision_trial(
        proto,
        sealed,
        participants,
        output_dir=out_dir,
        crosswalk_path=ext_crosswalk,
        model_identities_by_arm={"expert_plus_system": "Phyto-Reasoner-Internal"},
        session_records=session_records,
    )

    # External crosswalk permissions: 0700 parent, 0600 file
    parent_mode = stat.S_IMODE(ext_crosswalk.parent.lstat().st_mode)
    file_mode = stat.S_IMODE(ext_crosswalk.lstat().st_mode)
    assert parent_mode == 0o700
    assert file_mode == 0o600

    # Exclusive creation refuses overwrite
    with pytest.raises(FileExistsError):
        decision_trial.export_decision_trial(
            proto,
            sealed,
            participants,
            output_dir=tmp_path / "trial_out_2",
            crosswalk_path=ext_crosswalk,
        )

    # Blind sheet strips model identity, arm hints, and post-hoc outcomes while preserving timeouts/missing
    blind_text = result["blind_review_sheet_path"].read_text(encoding="utf-8")
    for forbidden_token in (
        "expert_plus_system",
        "time_matched_second_thought",
        "expert_independent",
        "conventional",
        "Phyto-Reasoner-Internal",
        "secret-model-x",
        "post_hoc_outcome",
    ):
        assert forbidden_token not in blind_text

    blind_df = pd.read_csv(result["blind_review_sheet_path"], sep="\t", keep_default_na=False)
    assert tuple(blind_df.columns) == decision_trial.BLIND_SHEET_ALLOWED_COLUMNS
    row_timeout = blind_df[(blind_df["task_id"] == "TASK-001") & (blind_df["participant_id"] == "PART-001")].iloc[0]
    assert bool(row_timeout["timeout_flag"]) is True
    assert float(row_timeout["elapsed_seconds"]) == pytest.approx(299.5)
    assert "EV-SESS-1" in row_timeout["evidence_ids"]

    row_missing = blind_df[(blind_df["task_id"] == "TASK-001") & (blind_df["participant_id"] == "PART-002")].iloc[0]
    assert bool(row_missing["missing_record_flag"]) is True
    assert row_missing["record_status"] == audit_common.STATUS_NOT_MEASURED

    prov = json.loads(result["provenance_path"].read_text(encoding="utf-8"))
    assert prov["blind_locked"] is True
    assert prov["denominators"]["assignments"] == 16


def test_cli_end_to_end(tmp_path):
    proto = _make_protocol(4)
    participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    sealed = _make_sealed_lock(proto, participants, locked=True)

    proto_path = tmp_path / "inputs" / "protocol.json"
    lock_path = tmp_path / "inputs" / "initial_lock.json"
    part_path = tmp_path / "inputs" / "participants.json"
    proto_path.parent.mkdir(parents=True)
    proto_path.write_text(json.dumps(proto), encoding="utf-8")
    lock_path.write_text(json.dumps(sealed), encoding="utf-8")
    part_path.write_text(json.dumps(participants), encoding="utf-8")

    out_dir = tmp_path / "out"
    crosswalk_path = tmp_path / "secret_dir" / "crosswalk.json"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/decision_trial.py"),
            "--protocol",
            str(proto_path),
            "--initial-judgments",
            str(lock_path),
            "--participants",
            str(part_path),
            "--crosswalk-path",
            str(crosswalk_path),
            "--output-dir",
            str(out_dir),
            "--seed",
            "12345",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    assert (out_dir / "blind_review_sheet.tsv").is_file()
    assert (out_dir / "frozen_protocol.json").is_file()
    assert (out_dir / "decision_trial_provenance.json").is_file()
    assert crosswalk_path.is_file()
