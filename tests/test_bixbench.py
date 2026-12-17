"""Offline unit and CLI tests for the BixBench frozen item ledger."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common
from scripts import bixbench_ledger


ROOT = Path(__file__).resolve().parents[1]
SF22_TSV = ROOT / "Supplementary Fig. 22" / "bixbench_scores.tsv"


def _sha(text: str) -> str:
    return audit_common.sha256_bytes(text.encode("utf-8"))


def _make_five_item_cohort(
    *,
    cohort_version: str = "bixbench-v1",
    model_id: str = "Phyto-Reasoner",
    display_label: str = "Phyto-Reasoner (Knowledge Agent)",
    agent_id: str = "knowledge_agent",
) -> list[dict[str, object]]:
    return [
        {
            "cohort_version": cohort_version,
            "model_id": model_id,
            "display_label": display_label,
            "agent_id": agent_id,
            "question_id": f"q{idx}",
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
        }
        for idx in range(1, 6)
    ]


def test_python_dash_s_isolation() -> None:
    help_proc = subprocess.run(
        [sys.executable, "-S", "scripts/bixbench_ledger.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--cohort" in help_proc.stdout
    assert "--events" in help_proc.stdout
    assert "--historical-scores" in help_proc.stdout
    assert "--output-dir" in help_proc.stdout
    assert "--strict" in help_proc.stdout

    import_proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys, scripts.bixbench_ledger as m; "
                "assert m.RULE_VERSION == 'bixbench-ledger-v1'; "
                "assert 'pandas' not in sys.modules; "
                "assert 'numpy' not in sys.modules"
            ),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert import_proc.returncode == 0, import_proc.stderr


def test_ledger_includes_missing_and_retried_items(tmp_path: Path) -> None:
    cohort = _make_five_item_cohort()
    events = [
        # q1: timeout on attempt 1, then retried at attempt 2 -> correct (canonical)
        {
            "task_run_id": "run-q1-a1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "",
            "raw_answer_sha256": "",
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "timeout",
        },
        {
            "task_run_id": "run-q1-a2",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 2,
            "raw_answer_ref": "runs/q1_a2.txt",
            "raw_answer_sha256": _sha("answer-q1"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        # q2: incorrect
        {
            "task_run_id": "run-q2-a1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q2",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q2_a1.txt",
            "raw_answer_sha256": _sha("answer-q2"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
        # q3: refused
        {
            "task_run_id": "run-q3-a1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q3",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q3_a1.txt",
            "raw_answer_sha256": _sha("refused-q3"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "refused",
        },
        # q4: timeout
        {
            "task_run_id": "run-q4-a1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q4",
            "attempt_index": 1,
            "raw_answer_ref": "",
            "raw_answer_sha256": "",
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "timeout",
        },
        # q5: never returned (no event)
    ]

    result = bixbench_ledger.reconcile_bixbench_ledger(cohort_items=cohort, events=events)
    assert not result.has_conflicts
    assert not result.has_anomalies
    assert len(result.item_rows) == 5
    assert len(result.excluded_rows) == 3

    summary = result.model_summaries[0]
    assert summary.total_cohort_count == 5
    assert summary.correct_count == 1
    assert summary.incorrect_count == 1
    assert summary.scorable_count == 2
    assert summary.excluded_count == 3
    assert summary.refused_count == 1
    assert summary.timeout_count == 1
    assert summary.unexecuted_count == 1
    assert summary.never_returned_count == 1
    assert summary.invalid_format_count == 0
    assert summary.retried_item_count == 1
    assert summary.collapsed_retry_events == 1
    assert summary.all_items_accuracy == pytest.approx(1 / 5)
    assert summary.scorable_accuracy == pytest.approx(1 / 2)
    assert summary.coverage_rate == pytest.approx(2 / 5)
    assert summary.cohort_complete is False
    assert summary.status == audit_common.STATUS_MEASURED

    by_q = {row.question_id: row for row in result.item_rows}
    assert by_q["q1"].canonical_attempt_index == 2
    assert by_q["q1"].attempt_count == 2
    assert by_q["q1"].first_attempt_outcome == "timeout"
    assert by_q["q1"].task_run_id == "run-q1-a2"
    assert by_q["q1"].scorable is True
    assert by_q["q1"].status == audit_common.STATUS_MEASURED

    assert by_q["q2"].scorable is True
    assert by_q["q2"].status == audit_common.STATUS_MEASURED_ZERO

    assert by_q["q3"].exclusion_category == "refused"
    assert by_q["q4"].exclusion_category == "timeout"
    assert by_q["q5"].event_present is False
    assert by_q["q5"].execution_state == "never_returned"
    assert by_q["q5"].exclusion_category == "unexecuted"
    assert by_q["q5"].exclusion_reason == "never_returned"
    assert by_q["q5"].status == audit_common.STATUS_NOT_MEASURED

    out_dir = tmp_path / "ledger-out"
    prov = bixbench_ledger.write_bixbench_outputs(result, out_dir)
    assert prov["denominators"]["Phyto-Reasoner"]["total_cohort_count"] == 5
    assert prov["denominators"]["Phyto-Reasoner"]["scorable_count"] == 2
    assert prov["exclusions"] == {
        "refused_count": 1,
        "timeout_count": 1,
        "unexecuted_count": 1,
        "never_returned_count": 1,
        "invalid_format_count": 0,
        "total_excluded": 3,
    }

    item_df = pd.read_csv(out_dir / "item_ledger.tsv", sep="\t", dtype=str)
    excluded_df = pd.read_csv(out_dir / "excluded_items.tsv", sep="\t", dtype=str)
    summary_df = pd.read_csv(out_dir / "model_summary.tsv", sep="\t")
    scores_df = pd.read_csv(out_dir / "bixbench_scores.tsv", sep="\t")

    assert len(item_df) == 5
    assert list(excluded_df["question_id"]) == ["q3", "q4", "q5"]
    assert float(summary_df.loc[0, "all_items_accuracy"]) == pytest.approx(0.2)
    assert float(summary_df.loc[0, "scorable_accuracy"]) == pytest.approx(0.5)
    assert float(scores_df.loc[0, "accuracy"]) == pytest.approx(0.2)
    assert float(scores_df.loc[0, "scorable_accuracy"]) == pytest.approx(0.5)
    assert int(scores_df.loc[0, "total_cohort_count"]) == 5


def test_retry_order_invariance_and_no_cherry_picking() -> None:
    cohort = _make_five_item_cohort()
    events = [
        {
            "task_run_id": "run-q1-a1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q1_a1.txt",
            "raw_answer_sha256": _sha("first"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-q1-a2",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 2,
            "raw_answer_ref": "runs/q1_a2.txt",
            "raw_answer_sha256": _sha("second"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
    ]

    forward = bixbench_ledger.reconcile_bixbench_ledger(cohort_items=cohort, events=events)
    reversed_res = bixbench_ledger.reconcile_bixbench_ledger(
        cohort_items=cohort,
        events=list(reversed(events)),
    )
    assert forward.item_rows == reversed_res.item_rows
    assert forward.model_summaries == reversed_res.model_summaries
    # Final attempt (attempt_index=2, incorrect) is canonical; never cherry-picks attempt 1.
    assert forward.item_rows[0].outcome == "incorrect"
    assert forward.item_rows[0].canonical_attempt_index == 2
    assert forward.model_summaries[0].correct_count == 0
    assert forward.model_summaries[0].status == audit_common.STATUS_MEASURED_ZERO


def test_invalid_format_and_zero_scorable_denominator(tmp_path: Path) -> None:
    cohort = _make_five_item_cohort()[:2]
    events = [
        {
            "task_run_id": "run-q1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q1.txt",
            "raw_answer_sha256": _sha("bad-format"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "invalid_format",
        },
        {
            "task_run_id": "run-q2",
            "model_id": "Phyto-Reasoner",
            "question_id": "q2",
            "attempt_index": 1,
            "raw_answer_ref": "",
            "raw_answer_sha256": "",
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "unexecuted",
        },
    ]
    result = bixbench_ledger.reconcile_bixbench_ledger(cohort_items=cohort, events=events)
    summary = result.model_summaries[0]
    assert summary.scorable_count == 0
    assert summary.invalid_format_count == 1
    assert summary.unexecuted_count == 1
    assert summary.never_returned_count == 0
    assert summary.all_items_accuracy == 0.0
    assert math.isnan(summary.scorable_accuracy)
    assert summary.status == audit_common.STATUS_NOT_MEASURED

    out_dir = tmp_path / "zero-scorable"
    prov = bixbench_ledger.write_bixbench_outputs(result, out_dir)
    assert prov["denominators"]["Phyto-Reasoner"]["scorable_accuracy"] is None


def test_duplicate_conflicting_runs_and_unknown_question_flags(tmp_path: Path) -> None:
    cohort = _make_five_item_cohort()[:2]

    # 1. Duplicate conflicting runs at the same attempt_index
    conflicting_events = [
        {
            "task_run_id": "run-a",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/a.txt",
            "raw_answer_sha256": _sha("a"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-b",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/b.txt",
            "raw_answer_sha256": _sha("b"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
    ]
    with pytest.raises(bixbench_ledger.BixBenchConflictError) as exc_info:
        bixbench_ledger.reconcile_bixbench_ledger(cohort_items=cohort, events=conflicting_events)
    assert exc_info.value.result is not None
    assert exc_info.value.result.has_conflicts
    assert any(a.conflict_flag for a in exc_info.value.result.anomalies)

    conflict_dir = tmp_path / "conflict-out"
    with pytest.raises(bixbench_ledger.BixBenchConflictError):
        bixbench_ledger.write_bixbench_outputs(exc_info.value.result, conflict_dir)
    anomalies_df = pd.read_csv(conflict_dir / "ledger_anomalies.tsv", sep="\t")
    assert bool(anomalies_df.loc[0, "conflict_flag"]) is True
    assert not (conflict_dir / "bixbench_scores.tsv").exists()

    # 2. Config mismatch against cohort manifest raises conflict error
    mismatch_events = [
        {
            "task_run_id": "run-mismatch",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/m.txt",
            "raw_answer_sha256": _sha("m"),
            "tool_access": "none",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        }
    ]
    with pytest.raises(bixbench_ledger.BixBenchConflictError) as mismatch_exc:
        bixbench_ledger.reconcile_bixbench_ledger(cohort_items=cohort, events=mismatch_events)
    assert any(
        a.config_mismatch_flag and a.conflict_flag for a in mismatch_exc.value.result.anomalies
    )

    # 3. Unknown question_id does not inflate cohort N in non-strict mode, fails in --strict
    unknown_events = [
        {
            "task_run_id": "run-q1",
            "model_id": "Phyto-Reasoner",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q1.txt",
            "raw_answer_sha256": _sha("q1"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-extra",
            "model_id": "Phyto-Reasoner",
            "question_id": "q999",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q999.txt",
            "raw_answer_sha256": _sha("q999"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
    ]
    non_strict = bixbench_ledger.reconcile_bixbench_ledger(
        cohort_items=cohort,
        events=unknown_events,
        strict=False,
    )
    assert non_strict.model_summaries[0].total_cohort_count == 2
    assert non_strict.model_summaries[0].correct_count == 1
    assert any(a.unknown_question_flag for a in non_strict.anomalies)

    with pytest.raises(bixbench_ledger.BixBenchStrictError):
        bixbench_ledger.reconcile_bixbench_ledger(
            cohort_items=cohort,
            events=unknown_events,
            strict=True,
        )


def test_historical_aggregate_only_separation_and_no_backfill(tmp_path: Path) -> None:
    historical_rows = bixbench_ledger.load_historical_aggregates(SF22_TSV)
    assert len(historical_rows) == 9
    assert all(row.status == audit_common.STATUS_UNVERIFIED for row in historical_rows)

    cohort = _make_five_item_cohort(
        model_id="Phyto-Reasoner-v2",
        display_label="Phyto-Reasoner-v2",
        agent_id="analyst",
    )[:2]
    events = [
        {
            "task_run_id": "run-1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q1.txt",
            "raw_answer_sha256": _sha("ok"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-2",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q2",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q2.txt",
            "raw_answer_sha256": _sha("wrong"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
    ]

    result = bixbench_ledger.reconcile_bixbench_ledger(
        cohort_items=cohort,
        events=events,
        historical_rows=historical_rows,
    )
    out_dir = tmp_path / "combined"
    bixbench_ledger.write_bixbench_outputs(result, out_dir)

    item_df = pd.read_csv(out_dir / "item_ledger.tsv", sep="\t", dtype=str)
    summary_df = pd.read_csv(out_dir / "model_summary.tsv", sep="\t", dtype=str)
    hist_df = pd.read_csv(out_dir / "historical_aggregates.tsv", sep="\t", dtype=str)
    scores_df = pd.read_csv(out_dir / "bixbench_scores.tsv", sep="\t", dtype=str)

    # Zero back-calculated item rows for historical-only models
    assert set(item_df["model_id"]) == {"Phyto-Reasoner-v2"}
    assert set(summary_df["model_id"]) == {"Phyto-Reasoner-v2"}
    assert len(hist_df) == 9
    assert set(hist_df["status"]) == {audit_common.STATUS_UNVERIFIED}

    by_model = scores_df.set_index("model_id")
    assert by_model.loc["Phyto-Reasoner-v2", "status"] == audit_common.STATUS_MEASURED
    assert by_model.loc["Phyto-Reasoner-v2", "record_source"] == "item_recomputed"
    assert by_model.loc["Phyto-Chat", "status"] == audit_common.STATUS_UNVERIFIED
    assert by_model.loc["Phyto-Chat", "record_source"] == "historical_aggregate_only"
    assert by_model.loc["Phyto-Chat", "display_label"] == "Phyto-Chat (Knowledge Agent)"
    assert pd.isna(by_model.loc["Phyto-Chat", "correct_count"])
    assert pd.isna(by_model.loc["Phyto-Chat", "scorable_count"])
    assert pd.isna(by_model.loc["Phyto-Chat", "total_cohort_count"])
    assert pd.isna(by_model.loc["Phyto-Chat", "scorable_accuracy"])

    # Reject aggregate rows pretending to be measured/verified or attempting item backfill
    with pytest.raises(ValueError, match="status='unverified'"):
        bixbench_ledger.historical_aggregate_from_mapping(
            {
                "model_id": "Grok-3-Beta",
                "display_label": "Grok-3-Beta",
                "agent_id": "standalone",
                "accuracy": 0.471264,
                "status": "measured",
                "evidence_ref": "No logs",
            }
        )
    with pytest.raises(ValueError, match="forbidden"):
        bixbench_ledger.historical_aggregate_from_mapping(
            {
                "model_id": "Grok-3-Beta",
                "display_label": "Grok-3-Beta",
                "agent_id": "standalone",
                "accuracy": 0.5,
                "status": "unverified",
                "evidence_ref": "Aggregate only",
                "item_outcomes": ["correct", "incorrect"],
            }
        )
    with pytest.raises(ValueError, match="Analyst"):
        bixbench_ledger.historical_aggregate_from_mapping(
            {
                "model_id": "Phyto-Chat",
                "display_label": "Phyto-Chat (Analyst Agent)",
                "agent_id": "knowledge_agent",
                "accuracy": 0.7,
                "status": "unverified",
                "evidence_ref": "Aggregate only",
            }
        )


def test_bixbench_scores_schema_compatibility_with_sf22(tmp_path: Path) -> None:
    with SF22_TSV.open("r", encoding="utf-8", newline="") as handle:
        sf22_reader = csv.DictReader(handle, delimiter="\t")
        sf22_required = set(sf22_reader.fieldnames or ())

    cohort = _make_five_item_cohort(
        model_id="Phyto-Reasoner-v2",
        display_label="Phyto-Reasoner-v2",
        agent_id="analyst",
    )
    events = [
        {
            "task_run_id": "run-q1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q1.txt",
            "raw_answer_sha256": _sha("ok"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-q2",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q2",
            "attempt_index": 1,
            "raw_answer_ref": "runs/q2.txt",
            "raw_answer_sha256": _sha("wrong"),
            "tool_access": "python_bash",
            "budget": "30",
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
    ]
    historical_rows = bixbench_ledger.load_historical_aggregates(SF22_TSV)
    result = bixbench_ledger.reconcile_bixbench_ledger(
        cohort_items=cohort,
        events=events,
        historical_rows=historical_rows,
    )
    out_dir = tmp_path / "sf22-compat"
    bixbench_ledger.write_bixbench_outputs(result, out_dir)

    emitted_df = pd.read_csv(out_dir / "bixbench_scores.tsv", sep="\t", dtype=str)
    assert sf22_required <= set(emitted_df.columns)
    assert {
        "model_id",
        "display_label",
        "agent_id",
        "accuracy",
        "status",
        "evidence_ref",
        "cohort_version",
        "scorable_accuracy",
        "correct_count",
        "scorable_count",
        "total_cohort_count",
    } <= set(emitted_df.columns)

    # Mirror SF22 notebook validations
    assert not emitted_df["model_id"].duplicated().any()
    assert not emitted_df["display_label"].duplicated().any()
    assert set(emitted_df["status"]) <= audit_common.CANONICAL_STATUSES
    accuracies = pd.to_numeric(emitted_df["accuracy"], errors="raise")
    assert ((accuracies >= 0.0) & (accuracies <= 1.0)).all()


def test_cli_end_to_end_and_output_isolation(tmp_path: Path) -> None:
    cohort_path = tmp_path / "cohort.json"
    cohort_path.write_text(
        json.dumps(
            {
                "cohort_version": "bixbench-2026-frozen",
                "tool_access": "python_bash",
                "budget": 30,
                "parse_rule": "exact_v1",
                "models": [
                    {
                        "model_id": "Phyto-Reasoner-v2",
                        "display_label": "Phyto-Reasoner-v2",
                        "agent_id": "analyst",
                    }
                ],
                "questions": ["q1", "q2", "q3", "q4", "q5"],
            }
        ),
        encoding="utf-8",
    )

    events_path = tmp_path / "events.jsonl"
    event_lines = [
        {
            "task_run_id": "run-q1-1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q1",
            "attempt_index": 1,
            "raw_answer_ref": "",
            "raw_answer_sha256": "",
            "tool_access": "python_bash",
            "budget": 30,
            "parse_rule": "exact_v1",
            "outcome": "timeout",
        },
        {
            "task_run_id": "run-q1-2",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q1",
            "attempt_index": 2,
            "raw_answer_ref": "a1.txt",
            "raw_answer_sha256": _sha("a1"),
            "tool_access": "python_bash",
            "budget": 30,
            "parse_rule": "exact_v1",
            "outcome": "correct",
        },
        {
            "task_run_id": "run-q2-1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q2",
            "attempt_index": 1,
            "raw_answer_ref": "a2.txt",
            "raw_answer_sha256": _sha("a2"),
            "tool_access": "python_bash",
            "budget": 30,
            "parse_rule": "exact_v1",
            "outcome": "incorrect",
        },
        {
            "task_run_id": "run-q3-1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q3",
            "attempt_index": 1,
            "raw_answer_ref": "a3.txt",
            "raw_answer_sha256": _sha("a3"),
            "tool_access": "python_bash",
            "budget": 30,
            "parse_rule": "exact_v1",
            "outcome": "refused",
        },
        {
            "task_run_id": "run-q4-1",
            "model_id": "Phyto-Reasoner-v2",
            "question_id": "q4",
            "attempt_index": 1,
            "raw_answer_ref": "",
            "raw_answer_sha256": "",
            "tool_access": "python_bash",
            "budget": 30,
            "parse_rule": "exact_v1",
            "outcome": "timeout",
        },
    ]
    events_path.write_text(
        "\n".join(json.dumps(ev) for ev in event_lines) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "cli-out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/bixbench_ledger.py",
            "--cohort",
            str(cohort_path),
            "--events",
            str(events_path),
            "--historical-scores",
            str(SF22_TSV),
            "--output-dir",
            str(out_dir),
            "--strict",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    prov = json.loads((out_dir / "bixbench_ledger-provenance.json").read_text(encoding="utf-8"))
    assert prov["schema_version"] == 1
    assert prov["rule_version"] == "bixbench-ledger-v1"
    assert prov["mode"] == "recompute"
    assert set(prov["source_sha256"]) == {
        "cohort_manifest",
        "execution_events",
        "historical_scores",
    }

    # Output isolation blocks overwriting SF22 directory or non-empty dirs
    protected_proc = subprocess.run(
        [
            sys.executable,
            "scripts/bixbench_ledger.py",
            "--cohort",
            str(cohort_path),
            "--events",
            str(events_path),
            "--output-dir",
            str(ROOT / "Supplementary Fig. 22"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert protected_proc.returncode != 0
