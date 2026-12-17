"""Offline unit and integration tests for Milestone M4-A review policy comparison."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common, compare_review_policies


ROOT = Path(__file__).resolve().parents[1]


def _digest(label: str) -> str:
    return audit_common.canonical_json_digest({"task": label})


def test_python_dash_s_import_and_cli_help(tmp_path):
    res_help = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/compare_review_policies.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--protocol" in res_help.stdout
    assert "--records" in res_help.stdout

    res_import = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.compare_review_policies as m; assert len(m.REVIEW_POLICIES) == 3",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr


def test_one_fix_and_one_regression_cancel_out():
    protocol = {
        "protocol_id": "review-proto-1",
        "budget_cap": 10.0,
        "task_input_digests": {
            "TASK-001": _digest("TASK-001"),
            "TASK-002": _digest("TASK-002"),
            "TASK-003": _digest("TASK-003"),
        },
    }
    records = []
    # conflict_triggered_review: 1 fix + 1 regression + 1 unchanged -> net 0 with all 3 counts separate
    transitions = {
        "TASK-001": (False, True, True, "conflict_detected"),
        "TASK-002": (True, False, False, "no_conflict"),
        "TASK-003": (True, True, True, "conflict_detected"),
    }
    for task_id, (init_ok, final_ok, trig, reason) in transitions.items():
        d = _digest(task_id)
        records.append(
            {
                "task_id": task_id,
                "replicate": "1",
                "policy": "no_review",
                "input_sha256": d,
                "budget_cap": 10.0,
                "triggered": False,
                "stop_reason": "no_review_policy",
                "actual_cost": 2.0,
                "initial_correct": init_ok,
                "final_correct": init_ok,
                "adjudication_status": "verified",
            }
        )
        records.append(
            {
                "task_id": task_id,
                "replicate": "1",
                "policy": "fixed_review",
                "input_sha256": d,
                "budget_cap": 10.0,
                "triggered": True,
                "stop_reason": "fixed_schedule",
                "actual_cost": 6.0,
                "initial_correct": init_ok,
                "final_correct": True,
                "adjudication_status": "verified",
            }
        )
        records.append(
            {
                "task_id": task_id,
                "replicate": "1",
                "policy": "conflict_triggered_review",
                "input_sha256": d,
                "budget_cap": 10.0,
                "triggered": trig,
                "stop_reason": reason,
                "actual_cost": 5.0 if trig else 2.5,
                "initial_correct": init_ok,
                "final_correct": final_ok,
                "adjudication_status": "verified",
            }
        )

    res = compare_review_policies.compare_review_policies(protocol, records, bootstrap_reps=200)
    summary_df = res["policy_summary"]
    ctr_full = summary_df[
        (summary_df["policy"] == "conflict_triggered_review")
        & (summary_df["denominator_scope"] == "full_cohort")
    ].iloc[0]
    assert int(ctr_full["fixed"]) == 1
    assert int(ctr_full["regressed"]) == 1
    assert int(ctr_full["unchanged"]) == 1
    assert int(ctr_full["attributable_n"]) == 3
    assert int(ctr_full["net_improvement"]) == 0
    assert float(ctr_full["net_improvement_rate"]) == pytest.approx(0.0)


def test_excludes_digest_mismatch_over_budget_and_unadjudicated_items():
    d1 = _digest("TASK-001")
    d2 = _digest("TASK-002")
    d3 = _digest("TASK-003")
    d4 = _digest("TASK-004")
    protocol = {
        "protocol_id": "review-proto-excl",
        "budget_cap": 10.0,
        "task_input_digests": {
            "TASK-001": d1,
            "TASK-002": d2,
            "TASK-003": d3,
            "TASK-004": d4,
        },
    }
    records = [
        # TASK-001: valid attributable pair
        {
            "task_id": "TASK-001",
            "replicate": "1",
            "policy": "no_review",
            "input_sha256": d1,
            "triggered": False,
            "stop_reason": "no_review_policy",
            "actual_cost": 2.0,
            "initial_correct": False,
            "final_correct": False,
            "adjudication_status": "verified",
        },
        {
            "task_id": "TASK-001",
            "replicate": "1",
            "policy": "fixed_review",
            "input_sha256": d1,
            "triggered": True,
            "stop_reason": "fixed_schedule",
            "actual_cost": 8.0,
            "initial_correct": False,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        # TASK-002: fixed_review has input_digest_mismatch
        {
            "task_id": "TASK-002",
            "replicate": "1",
            "policy": "no_review",
            "input_sha256": d2,
            "triggered": False,
            "stop_reason": "no_review_policy",
            "actual_cost": 2.0,
            "initial_correct": True,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        {
            "task_id": "TASK-002",
            "replicate": "1",
            "policy": "fixed_review",
            "input_sha256": "0" * 64,
            "triggered": True,
            "stop_reason": "fixed_schedule",
            "actual_cost": 5.0,
            "initial_correct": False,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        # TASK-003: fixed_review is over budget
        {
            "task_id": "TASK-003",
            "replicate": "1",
            "policy": "no_review",
            "input_sha256": d3,
            "triggered": False,
            "stop_reason": "no_review_policy",
            "actual_cost": 2.0,
            "initial_correct": True,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        {
            "task_id": "TASK-003",
            "replicate": "1",
            "policy": "fixed_review",
            "input_sha256": d3,
            "triggered": True,
            "stop_reason": "budget_cap_exceeded",
            "actual_cost": 14.5,
            "initial_correct": False,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        # TASK-004: unadjudicated in fixed_review (never counted as regressed)
        {
            "task_id": "TASK-004",
            "replicate": "1",
            "policy": "no_review",
            "input_sha256": d4,
            "triggered": False,
            "stop_reason": "no_review_policy",
            "actual_cost": 2.0,
            "initial_correct": True,
            "final_correct": True,
            "adjudication_status": "verified",
        },
        {
            "task_id": "TASK-004",
            "replicate": "1",
            "policy": "fixed_review",
            "input_sha256": d4,
            "triggered": True,
            "stop_reason": "fixed_schedule",
            "actual_cost": 6.0,
            "initial_correct": True,
            "final_correct": None,
            "adjudication_status": "unadjudicated",
        },
    ]

    res = compare_review_policies.compare_review_policies(
        {"protocol_id": "p", "budget_cap": 10.0, "policies": ["no_review", "fixed_review"], "task_input_digests": protocol["task_input_digests"]},
        records,
        bootstrap_reps=100,
    )
    excl_df = res["excluded_items"]
    reasons = set(excl_df["exclusion_reason"])
    assert {"input_digest_mismatch", "over_budget", "unadjudicated"} <= reasons

    summary_df = res["policy_summary"]
    fixed_full = summary_df[
        (summary_df["policy"] == "fixed_review")
        & (summary_df["denominator_scope"] == "full_cohort")
    ].iloc[0]
    assert int(fixed_full["attributable_n"]) == 1
    assert int(fixed_full["fixed"]) == 1
    assert int(fixed_full["regressed"]) == 0
    assert int(fixed_full["excluded_digest_mismatch_n"]) == 1
    assert int(fixed_full["excluded_over_budget_n"]) == 1
    assert int(fixed_full["unadjudicated_n"]) == 1


def test_unequal_policy_budget_caps_fail_loudly():
    bad_protocol = {
        "protocol_id": "unequal-budget",
        "budget_cap": 10.0,
        "policy_budgets": {
            "no_review": 10.0,
            "fixed_review": 20.0,
            "conflict_triggered_review": 10.0,
        },
    }
    with pytest.raises(ValueError, match="Unequal policy budget cap"):
        compare_review_policies.validate_decision_review_protocol(bad_protocol)


def test_full_cohort_vs_triggered_subset_denominators_and_missing_arm():
    d1, d2, d3, d4, d5 = (_digest(f"TASK-{i:03d}") for i in range(1, 6))
    protocol = {
        "protocol_id": "denom-test",
        "budget_cap": 10.0,
    }
    records = []
    # 4 common tasks across all 3 policies, plus TASK-005 missing fixed_review
    ctr_specs = [
        ("TASK-001", d1, False, True, True, "conflict_detected", 7.0),
        ("TASK-002", d2, False, False, True, "conflict_detected", 7.0),
        ("TASK-003", d3, True, True, False, "no_conflict", 2.0),
        ("TASK-004", d4, True, False, False, "no_conflict", 2.0),
    ]
    for tid, dig, init_ok, final_ok, trig, reason, cost in ctr_specs:
        records.append(
            {
                "task_id": tid,
                "replicate": "1",
                "policy": "no_review",
                "input_sha256": dig,
                "triggered": False,
                "stop_reason": "no_review_policy",
                "actual_cost": 2.0,
                "initial_correct": init_ok,
                "final_correct": init_ok,
                "adjudication_status": "verified",
            }
        )
        records.append(
            {
                "task_id": tid,
                "replicate": "1",
                "policy": "fixed_review",
                "input_sha256": dig,
                "triggered": True,
                "stop_reason": "fixed_schedule",
                "actual_cost": 7.0,
                "initial_correct": init_ok,
                "final_correct": True,
                "adjudication_status": "verified",
            }
        )
        records.append(
            {
                "task_id": tid,
                "replicate": "1",
                "policy": "conflict_triggered_review",
                "input_sha256": dig,
                "triggered": trig,
                "stop_reason": reason,
                "actual_cost": cost,
                "initial_correct": init_ok,
                "final_correct": final_ok,
                "adjudication_status": "verified",
            }
        )

    # Extra task only in no_review and conflict_triggered_review (missing fixed_review arm)
    for pol, trig, reason in (
        ("no_review", False, "no_review_policy"),
        ("conflict_triggered_review", False, "no_conflict"),
    ):
        records.append(
            {
                "task_id": "TASK-005",
                "replicate": "1",
                "policy": pol,
                "input_sha256": d5,
                "triggered": trig,
                "stop_reason": reason,
                "actual_cost": 2.0,
                "initial_correct": True,
                "final_correct": True,
                "adjudication_status": "verified",
            }
        )

    res = compare_review_policies.compare_review_policies(protocol, records, bootstrap_reps=200)
    summary_df = res["policy_summary"]

    ctr_full = summary_df[
        (summary_df["policy"] == "conflict_triggered_review")
        & (summary_df["denominator_scope"] == "full_cohort")
    ].iloc[0]
    ctr_trig = summary_df[
        (summary_df["policy"] == "conflict_triggered_review")
        & (summary_df["denominator_scope"] == "triggered_subset")
    ].iloc[0]
    nr_trig = summary_df[
        (summary_df["policy"] == "no_review")
        & (summary_df["denominator_scope"] == "triggered_subset")
    ].iloc[0]

    assert int(ctr_full["attributable_n"]) == 5
    assert int(ctr_full["triggered_n"]) == 2
    assert int(ctr_full["net_improvement"]) == 0
    assert int(ctr_full["common_task_count"]) == 4
    assert int(ctr_full["unmatched_count"]) == 1

    # Triggered subset denominator is 2 (not 5)
    assert int(ctr_trig["attributable_n"]) == 2
    assert int(ctr_trig["fixed"]) == 1
    assert int(ctr_trig["regressed"]) == 0
    assert int(ctr_trig["unchanged"]) == 1
    assert int(ctr_trig["net_improvement"]) == 1
    assert float(ctr_trig["net_improvement_rate"]) == pytest.approx(0.5)
    assert float(ctr_trig["mean_actual_cost"]) == pytest.approx(7.0)

    # Zero-triggered no_review emits NaN rate, never 0
    assert int(nr_trig["attributable_n"]) == 0
    assert math.isnan(float(nr_trig["net_improvement_rate"]))

    comp_df = res["policy_comparisons"]
    vs_fixed = comp_df[
        (comp_df["policy_a"] == "fixed_review")
        & (comp_df["policy_b"] == "conflict_triggered_review")
    ].iloc[0]
    assert int(vs_fixed["common_pair_count"]) == 4
    assert int(vs_fixed["missing_from_policy_a_count"]) == 1
    assert int(vs_fixed["unmatched_count"]) == 1


def test_task_clustered_ci_and_cli_end_to_end(tmp_path):
    protocol = {"protocol_id": "cli-proto", "budget_cap": 10.0}
    records = []
    for task_idx in range(1, 5):
        tid = f"TASK-{task_idx:03d}"
        dig = _digest(tid)
        for rep in ("1", "2"):
            records.extend(
                [
                    {
                        "task_id": tid,
                        "replicate": rep,
                        "policy": "no_review",
                        "input_sha256": dig,
                        "triggered": False,
                        "stop_reason": "no_review_policy",
                        "actual_cost": 2.0,
                        "initial_correct": False,
                        "final_correct": False,
                        "adjudication_status": "verified",
                    },
                    {
                        "task_id": tid,
                        "replicate": rep,
                        "policy": "fixed_review",
                        "input_sha256": dig,
                        "triggered": True,
                        "stop_reason": "fixed_schedule",
                        "actual_cost": 8.0,
                        "initial_correct": False,
                        "final_correct": True,
                        "adjudication_status": "verified",
                    },
                    {
                        "task_id": tid,
                        "replicate": rep,
                        "policy": "conflict_triggered_review",
                        "input_sha256": dig,
                        "triggered": True,
                        "stop_reason": "conflict_detected",
                        "actual_cost": 5.0,
                        "initial_correct": False,
                        "final_correct": True,
                        "adjudication_status": "verified",
                    },
                ]
            )

    proto_path = tmp_path / "inputs" / "protocol.json"
    rec_path = tmp_path / "inputs" / "records.json"
    proto_path.parent.mkdir(parents=True)
    proto_path.write_text(json.dumps(protocol), encoding="utf-8")
    rec_path.write_text(json.dumps(records), encoding="utf-8")

    out_dir = tmp_path / "cli_policy_out"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_review_policies.py"),
            "--protocol",
            str(proto_path),
            "--records",
            str(rec_path),
            "--output-dir",
            str(out_dir),
            "--bootstrap-reps",
            "200",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    for fname in (
        "policy_items.tsv",
        "policy_summary.tsv",
        "policy_comparisons.tsv",
        "excluded_items.tsv",
        "review_policy_comparison_provenance.json",
    ):
        assert (out_dir / fname).is_file()

    comp_df = pd.read_csv(out_dir / "policy_comparisons.tsv", sep="\t")
    row = comp_df[
        (comp_df["policy_a"] == "no_review")
        & (comp_df["policy_b"] == "conflict_triggered_review")
    ].iloc[0]
    assert int(row["common_pair_count"]) == 8
    assert int(row["common_task_count"]) == 4
    assert float(row["task_clustered_delta"]) == pytest.approx(1.0)
    assert float(row["task_clustered_ci_low"]) == pytest.approx(1.0)
    assert float(row["task_clustered_ci_high"]) == pytest.approx(1.0)

    prov = json.loads((out_dir / "review_policy_comparison_provenance.json").read_text(encoding="utf-8"))
    assert prov["denominators"]["common_all_policy_tasks"] == 4
    assert prov["denominators"]["common_all_policy_pairs"] == 8
