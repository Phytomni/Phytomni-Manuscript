"""Offline unit and integration tests for Milestone M4-A unblinding & trial analysis."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import analyze_decision_trial, audit_common, decision_trial


ROOT = Path(__file__).resolve().parents[1]


def _setup_locked_trial(tmp_path: Path, *, num_tasks: int = 4, participants: list[str] | None = None):
    if participants is None:
        participants = ["PART-001", "PART-002", "PART-003", "PART-004"]
    proto = {
        "protocol_id": "trial-proto-analysis",
        "data_cutoff": "2026-07-01T00:00:00Z",
        "primary_endpoints": ["decision_accuracy", "net_improvement"],
        "time_budget_seconds": 300.0,
        "tool_budget": {"max_tool_calls": 8, "allowed_tools": ["search", "kb"]},
        "arms": list(decision_trial.TRIAL_ARMS),
        "tasks": [
            {
                "task_id": f"TASK-{idx:03d}",
                "visible_materials": f"Dossier {idx}",
                "evidence_ids": [f"EV-{idx:03d}"],
            }
            for idx in range(1, num_tasks + 1)
        ],
    }
    frozen = decision_trial.freeze_trial_protocol(proto)
    judgments = [
        {
            "task_id": t.task_id,
            "participant_id": p,
            "initial_judgment": f"init-{t.task_id}-{p}",
        }
        for t in frozen.tasks
        for p in participants
    ]
    sealed = decision_trial.seal_initial_judgments(frozen, judgments, locked=True)
    crosswalk_path = tmp_path / "keys" / "crosswalk.json"
    setup_out = decision_trial.export_decision_trial(
        frozen,
        sealed,
        participants,
        output_dir=tmp_path / "setup_out",
        crosswalk_path=crosswalk_path,
        seed=20260714,
    )
    return frozen, sealed, crosswalk_path, setup_out


def test_python_dash_s_import_and_cli_help(tmp_path):
    res_help = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/analyze_decision_trial.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--outcomes" in res_help.stdout
    assert "--crosswalk-path" in res_help.stdout

    res_import = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.analyze_decision_trial as m; assert m.BASELINE_ARM == 'time_matched_second_thought'",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr


def test_decision_changes_keep_both_directions(tmp_path):
    frozen, sealed, crosswalk_path, setup_out = _setup_locked_trial(tmp_path, num_tasks=4)
    assignments = setup_out["assignments"]
    lock_by_pair = {(r["task_id"], r["participant_id"]): r for r in sealed["records"]}

    # Assign explicit 4-direction transitions for expert_plus_system across its 4 tasks:
    # 1 fixed (False->True), 1 regressed (True->False), 1 stayed_correct (True->True), 1 stayed_wrong (False->False).
    eps_patterns = [
        (False, True),
        (True, False),
        (True, True),
        (False, False),
    ]
    eps_idx = 0
    outcomes = []
    for item in assignments:
        init_rec = lock_by_pair[(item.task_id, item.participant_id)]
        if item.arm == "expert_plus_system":
            init_ok, final_ok = eps_patterns[eps_idx]
            eps_idx += 1
        elif item.arm == "time_matched_second_thought":
            init_ok, final_ok = (False, False)
        else:
            init_ok, final_ok = (True, True)
        outcomes.append(
            {
                "blind_assignment_id": item.blind_assignment_id,
                "task_id": item.task_id,
                "participant_id": item.participant_id,
                "input_sha256": item.input_sha256,
                "initial_judgment": init_rec["initial_judgment"],
                "initial_judgment_sha256": item.initial_judgment_sha256,
                "initial_correct": init_ok,
                "final_correct": final_ok,
                "adjudication_status": "verified",
                "elapsed_seconds": 120.0,
                "incremental_time_seconds": 45.0,
                "incremental_cost": 1.25,
            }
        )

    res = analyze_decision_trial.export_decision_trial_analysis(
        outcomes,
        output_dir=tmp_path / "analysis_out",
        crosswalk_path=crosswalk_path,
        frozen_protocol=frozen.to_public_dict(),
        initial_lock=sealed,
        bootstrap_reps=200,
    )
    summary_df = res["arm_summary"]
    eps_row = summary_df[summary_df["arm"] == "expert_plus_system"].iloc[0]
    assert int(eps_row["fixed"]) == 1
    assert int(eps_row["regressed"]) == 1
    assert int(eps_row["stayed_correct"]) == 1
    assert int(eps_row["stayed_wrong"]) == 1
    assert int(eps_row["adjudicated_n"]) == 4
    assert int(eps_row["net_improvement"]) == 0
    assert float(eps_row["net_improvement_rate"]) == pytest.approx(0.0)
    assert float(eps_row["mean_incremental_time_seconds"]) == pytest.approx(45.0)
    assert float(eps_row["mean_incremental_cost"]) == pytest.approx(1.25)


def test_unadjudicated_never_counted_as_regressed_and_missing_preserved(tmp_path):
    frozen, sealed, crosswalk_path, setup_out = _setup_locked_trial(tmp_path, num_tasks=4)
    assignments = setup_out["assignments"]
    lock_by_pair = {(r["task_id"], r["participant_id"]): r for r in sealed["records"]}

    outcomes = []
    eps_seen = 0
    for item in assignments:
        init_rec = lock_by_pair[(item.task_id, item.participant_id)]
        if item.arm == "expert_plus_system":
            eps_seen += 1
            if eps_seen == 1:
                # Unadjudicated even though initial_correct=True
                outcomes.append(
                    {
                        "task_id": item.task_id,
                        "participant_id": item.participant_id,
                        "input_sha256": item.input_sha256,
                        "initial_judgment_sha256": item.initial_judgment_sha256,
                        "initial_correct": True,
                        "final_correct": None,
                        "adjudication_status": "unadjudicated",
                        "elapsed_seconds": 100.0,
                    }
                )
            elif eps_seen == 2:
                # Missing record (timeout with no final judgment)
                outcomes.append(
                    {
                        "task_id": item.task_id,
                        "participant_id": item.participant_id,
                        "input_sha256": item.input_sha256,
                        "initial_judgment_sha256": item.initial_judgment_sha256,
                        "initial_correct": True,
                        "final_correct": None,
                        "timeout_flag": True,
                        "missing_record_flag": True,
                        "elapsed_seconds": 300.0,
                    }
                )
            elif eps_seen == 3:
                # Fixed
                outcomes.append(
                    {
                        "task_id": item.task_id,
                        "participant_id": item.participant_id,
                        "input_sha256": item.input_sha256,
                        "initial_judgment_sha256": item.initial_judgment_sha256,
                        "initial_correct": False,
                        "final_correct": True,
                        "adjudication_status": "verified",
                        "elapsed_seconds": 90.0,
                    }
                )
            else:
                # Omitted entirely -> also missing
                continue
        else:
            outcomes.append(
                {
                    "task_id": item.task_id,
                    "participant_id": item.participant_id,
                    "input_sha256": item.input_sha256,
                    "initial_judgment_sha256": item.initial_judgment_sha256,
                    "initial_correct": True,
                    "final_correct": True,
                    "adjudication_status": "verified",
                    "elapsed_seconds": 80.0,
                }
            )

    res = analyze_decision_trial.analyze_decision_trial(
        outcomes,
        crosswalk_path=crosswalk_path,
        frozen_protocol=frozen.to_public_dict(),
        initial_lock=sealed,
        bootstrap_reps=100,
    )
    summary_df = res["arm_summary"]
    eps_row = summary_df[summary_df["arm"] == "expert_plus_system"].iloc[0]
    assert int(eps_row["fixed"]) == 1
    assert int(eps_row["regressed"]) == 0
    assert int(eps_row["unadjudicated"]) == 1
    assert int(eps_row["missing"]) == 2
    assert int(eps_row["timeout_count"]) == 1
    assert int(eps_row["adjudicated_n"]) == 1
    assert int(eps_row["net_improvement"]) == 1


def test_blocks_unlocked_tampered_swapped_and_timing_inference(tmp_path):
    frozen, sealed, crosswalk_path, setup_out = _setup_locked_trial(tmp_path, num_tasks=4)
    assignments = setup_out["assignments"]
    base_outcomes = [
        {
            "task_id": item.task_id,
            "participant_id": item.participant_id,
            "input_sha256": item.input_sha256,
            "initial_judgment_sha256": item.initial_judgment_sha256,
            "initial_correct": False,
            "final_correct": True,
            "adjudication_status": "verified",
            "elapsed_seconds": 100.0,
        }
        for item in assignments
    ]

    # 1. Post-hoc input_sha256 swap in outcome
    swapped = json.loads(json.dumps(base_outcomes))
    swapped[0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="post-hoc input_sha256 swap"):
        analyze_decision_trial.analyze_decision_trial(swapped, crosswalk_path=crosswalk_path)

    # 2. Tampered initial_judgment_sha256
    tampered_init = json.loads(json.dumps(base_outcomes))
    tampered_init[0]["initial_judgment_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="tampered initial_judgment_sha256"):
        analyze_decision_trial.analyze_decision_trial(tampered_init, crosswalk_path=crosswalk_path)

    # 3. Budget cap mismatch
    bad_budget = json.loads(json.dumps(base_outcomes))
    bad_budget[0]["budget_cap_seconds"] = 999.0
    with pytest.raises(ValueError, match="budget_cap mismatch"):
        analyze_decision_trial.analyze_decision_trial(bad_budget, crosswalk_path=crosswalk_path)

    # 4. Prohibited historical first-submission timing inference
    bad_infer = json.loads(json.dumps(base_outcomes))
    bad_infer[0]["infer_historical_first_submission_timing"] = True
    with pytest.raises(ValueError, match="inferring historical first-submission timing"):
        analyze_decision_trial.analyze_decision_trial(bad_infer, crosswalk_path=crosswalk_path)

    # 5. Unlocked initial lock bundle
    unlocked_bundle = json.loads(json.dumps(sealed))
    unlocked_bundle["locked"] = False
    with pytest.raises(ValueError, match="unlocked"):
        analyze_decision_trial.analyze_decision_trial(
            base_outcomes, crosswalk_path=crosswalk_path, initial_lock=unlocked_bundle
        )

    # 6. Unlocked crosswalk
    unlocked_cw = tmp_path / "keys2" / "unlocked_cw.json"
    cw_payload = json.loads(crosswalk_path.read_text(encoding="utf-8"))
    cw_payload["blind_locked"] = False
    audit_common.write_exclusive_private_file(
        unlocked_cw, audit_common.canonical_json_bytes(cw_payload)
    )
    with pytest.raises(ValueError, match="blinding record is unlocked"):
        analyze_decision_trial.analyze_decision_trial(base_outcomes, crosswalk_path=unlocked_cw)

    # 7. Loose permissions on crosswalk rejected
    crosswalk_path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        analyze_decision_trial.analyze_decision_trial(base_outcomes, crosswalk_path=crosswalk_path)
    crosswalk_path.chmod(0o600)


def test_unmatched_records_isolated_and_clustered_comparisons_deterministic(tmp_path):
    frozen, sealed, crosswalk_path, setup_out = _setup_locked_trial(tmp_path, num_tasks=4)
    assignments = setup_out["assignments"]
    outcomes = []
    for item in assignments:
        if item.arm == "expert_plus_system":
            init_ok, final_ok = False, True
        elif item.arm == "time_matched_second_thought":
            init_ok, final_ok = False, False
        else:
            init_ok, final_ok = True, True
        outcomes.append(
            {
                "task_id": item.task_id,
                "participant_id": item.participant_id,
                "input_sha256": item.input_sha256,
                "initial_judgment_sha256": item.initial_judgment_sha256,
                "initial_correct": init_ok,
                "final_correct": final_ok,
                "adjudication_status": "verified",
                "elapsed_seconds": 100.0,
            }
        )

    # Add an extra outcome record not in crosswalk
    outcomes.append(
        {
            "task_id": "TASK-999",
            "participant_id": "PART-999",
            "initial_correct": False,
            "final_correct": True,
            "adjudication_status": "verified",
        }
    )

    res_a = analyze_decision_trial.analyze_decision_trial(
        outcomes, crosswalk_path=crosswalk_path, bootstrap_seed=20260714, bootstrap_reps=300
    )
    res_b = analyze_decision_trial.analyze_decision_trial(
        outcomes, crosswalk_path=crosswalk_path, bootstrap_seed=20260714, bootstrap_reps=300
    )

    unmatched_df = res_a["unmatched_records"]
    assert len(unmatched_df) == 1
    assert unmatched_df.iloc[0]["task_id"] == "TASK-999"
    assert unmatched_df.iloc[0]["status"] == audit_common.STATUS_UNMATCHED

    comp_a = res_a["clustered_comparisons"]
    comp_b = res_b["clustered_comparisons"]
    pd.testing.assert_frame_equal(comp_a, comp_b)

    eps_vs_base = comp_a[comp_a["arm"] == "expert_plus_system"].iloc[0]
    assert int(eps_vs_base["n_common_tasks"]) == 4
    assert int(eps_vs_base["n_common_participants"]) == 4
    assert eps_vs_base["participant_cluster_mode"] == "paired_crossover"
    assert float(eps_vs_base["task_clustered_delta"]) == pytest.approx(1.0)
    assert float(eps_vs_base["participant_clustered_delta"]) == pytest.approx(1.0)


def test_cli_end_to_end_and_provenance(tmp_path):
    frozen, sealed, crosswalk_path, setup_out = _setup_locked_trial(tmp_path, num_tasks=4)
    outcomes = [
        {
            "task_id": item.task_id,
            "participant_id": item.participant_id,
            "input_sha256": item.input_sha256,
            "initial_judgment_sha256": item.initial_judgment_sha256,
            "initial_correct": False,
            "final_correct": item.arm == "expert_plus_system",
            "adjudication_status": "verified",
            "elapsed_seconds": 110.0,
            "incremental_cost": 0.5,
        }
        for item in setup_out["assignments"]
    ]
    outcomes_path = tmp_path / "inputs" / "outcomes.json"
    outcomes_path.parent.mkdir(parents=True)
    outcomes_path.write_text(json.dumps(outcomes), encoding="utf-8")

    out_dir = tmp_path / "cli_analysis"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/analyze_decision_trial.py"),
            "--outcomes",
            str(outcomes_path),
            "--crosswalk-path",
            str(crosswalk_path),
            "--frozen-protocol",
            str(setup_out["frozen_protocol_path"]),
            "--output-dir",
            str(out_dir),
            "--bootstrap-reps",
            "100",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    for fname in (
        "item_outcomes.tsv",
        "arm_summary.tsv",
        "clustered_comparisons.tsv",
        "unmatched_records.tsv",
        "decision_trial_analysis_provenance.json",
    ):
        assert (out_dir / fname).is_file()

    prov = json.loads((out_dir / "decision_trial_analysis_provenance.json").read_text(encoding="utf-8"))
    assert prov["blind_locked"] is True
    assert prov["historical_first_submission_timing_inferred"] is False
    assert math.isfinite(prov["denominators"]["adjudicated_total"])
