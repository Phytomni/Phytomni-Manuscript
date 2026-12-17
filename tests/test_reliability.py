"""Offline unit and CLI tests for the accepted-task reliability ledger."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tokenize

import nbformat
import pandas as pd
import pytest

from scripts import audit_common
from scripts.summarize_reliability import (
    AdjudicationRecord,
    EntranceSubmission,
    RunEvent,
    main as reliability_main,
    summarize_reliability,
    validate_adjudication_record,
    validate_run_event,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "summarize_reliability.py"
ANALYST_NOTEBOOK = ROOT / "AnalystAgent Evaluation" / "evaluation_scripts.ipynb"
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def test_python_dash_s_help_and_lazy_imports(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-S", str(SCRIPT_PATH), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in ("--run-events", "--submissions", "--adjudications", "--cutoff-ts", "--output-dir"):
        assert flag in help_proc.stdout
    assert list(tmp_path.iterdir()) == []

    import_proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys, scripts.summarize_reliability as m; "
                "assert m.SCHEMA_VERSION == 1; "
                "assert 'pandas' not in sys.modules"
            ),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert import_proc.returncode == 0, import_proc.stderr


def test_five_accepted_tasks_keep_unknown_outcomes() -> None:
    cutoff = "2026-07-01T12:00:00Z"
    submissions = [
        {
            "submission_id": "sub-01",
            "web_request_id": "req-01",
            "accepted": True,
            "submit_ts": "2026-07-01T10:00:00Z",
        },
        {
            "submission_id": "sub-02",
            "web_request_id": "req-02",
            "accepted": True,
            "submit_ts": "2026-07-01T10:05:00Z",
        },
        {
            "submission_id": "sub-03",
            "web_request_id": "req-03",
            "accepted": True,
            "submit_ts": "2026-07-01T10:10:00Z",
        },
        {
            "submission_id": "sub-04",
            "web_request_id": "req-04",
            "accepted": True,
            "submit_ts": "2026-07-01T10:15:00Z",
        },
        {
            "submission_id": "sub-05",
            "web_request_id": "req-05",
            "accepted": True,
            "submit_ts": "2026-07-01T10:20:00Z",
        },
        {
            "submission_id": "sub-06",
            "web_request_id": "req-06",
            "accepted": False,
            "submit_ts": "2026-07-01T10:25:00Z",
        },
    ]

    run_events = [
        # 1. First-try success + 2 duplicate callbacks (1 exact + 1 delayed identical callback)
        {
            "submission_id": "sub-01",
            "web_request_id": "req-01",
            "bot_run_id": "run-01",
            "attempt_index": 1,
            "compute_outcome": "success",
            "delivery_outcome": "success",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:01:00Z",
        },
        {
            "submission_id": "sub-01",
            "web_request_id": "req-01",
            "bot_run_id": "run-01",
            "attempt_index": 1,
            "compute_outcome": "success",
            "delivery_outcome": "success",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:01:00Z",
        },
        {
            "submission_id": "sub-01",
            "web_request_id": "req-01",
            "bot_run_id": "run-01",
            "attempt_index": 1,
            "compute_outcome": "success",
            "delivery_outcome": "success",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:01:30Z",
        },
        # 2. Retry success with human intervention
        {
            "submission_id": "sub-02",
            "web_request_id": "req-02",
            "bot_run_id": "run-02",
            "attempt_index": 1,
            "compute_outcome": "failed",
            "delivery_outcome": "not_attempted",
            "human_intervention": True,
            "event_ts": "2026-07-01T10:06:00Z",
        },
        {
            "submission_id": "sub-02",
            "web_request_id": "req-02",
            "bot_run_id": "run-02",
            "attempt_index": 2,
            "compute_outcome": "success",
            "delivery_outcome": "success",
            "human_intervention": True,
            "event_ts": "2026-07-01T10:08:00Z",
        },
        # 3. Compute succeeded but delivery failed -> overall failed
        {
            "submission_id": "sub-03",
            "web_request_id": "req-03",
            "bot_run_id": "run-03",
            "attempt_index": 1,
            "compute_outcome": "success",
            "delivery_outcome": "failed",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:12:00Z",
        },
        # 4. Terminal unknown
        {
            "submission_id": "sub-04",
            "web_request_id": "req-04",
            "bot_run_id": "run-04",
            "attempt_index": 1,
            "compute_outcome": "unknown",
            "delivery_outcome": "unknown",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:18:00Z",
        },
        # 5. Running at cutoff (terminal completion happens after cutoff_ts)
        {
            "submission_id": "sub-05",
            "web_request_id": "req-05",
            "bot_run_id": "run-05",
            "attempt_index": 1,
            "compute_outcome": "running",
            "delivery_outcome": "running",
            "human_intervention": False,
            "event_ts": "2026-07-01T10:21:00Z",
        },
        {
            "submission_id": "sub-05",
            "web_request_id": "req-05",
            "bot_run_id": "run-05",
            "attempt_index": 1,
            "compute_outcome": "success",
            "delivery_outcome": "success",
            "human_intervention": False,
            "event_ts": "2026-07-01T12:05:00Z",
        },
    ]

    adjudications = [
        {
            "submission_id": "sub-01",
            "web_request_id": "req-01",
            "bot_run_id": "run-01",
            "decision_adjudicated": True,
            "decision_incorrect": False,
        },
        {
            "submission_id": "sub-03",
            "web_request_id": "req-03",
            "bot_run_id": "run-03",
            "decision_adjudicated": True,
            "decision_incorrect": True,
        },
        {
            "submission_id": "sub-02",
            "web_request_id": "req-02",
            "bot_run_id": "run-02",
            "decision_adjudicated": False,
            "decision_incorrect": None,
        },
    ]

    report = summarize_reliability(
        run_events,
        submissions=submissions,
        adjudications=adjudications,
        cutoff_ts=cutoff,
    )

    summary = report.summary
    assert summary.sitewide_claim_allowed is True
    assert summary.total_initiated_count == 6
    assert summary.accepted_count == 5
    assert summary.entry_rejected_count == 1
    assert summary.covered_task_count == 5
    assert summary.success_count == 2
    assert summary.first_try_success_count == 1
    assert summary.retry_success_count == 1
    assert summary.failed_count == 1
    assert summary.compute_failed_count == 0
    assert summary.delivery_failed_count == 1
    assert summary.unknown_count == 1
    assert summary.running_count == 1
    assert summary.human_intervention_count == 1
    assert summary.duplicate_callbacks_deduped == 2
    assert summary.adjudicated_count == 2
    assert summary.unadjudicated_count == 3
    assert summary.incorrect_decision_count == 1
    assert summary.adjudication_coverage == pytest.approx(2 / 5)
    assert summary.incorrect_decision_rate == pytest.approx(1 / 2)
    assert summary.accepted_failure_rate == pytest.approx(1 / 5)
    assert summary.entry_rejection_rate == pytest.approx(1 / 6)
    assert summary.sitewide_failure_rate == pytest.approx(2 / 6)
    assert summary.unmatched_count == 0

    by_id = {task.submission_id: task for task in report.tasks}
    assert by_id["sub-01"].first_try_success is True
    assert by_id["sub-01"].duplicate_callbacks_deduped == 2
    assert by_id["sub-02"].retry_success is True
    assert by_id["sub-02"].attempt_count == 2
    assert by_id["sub-03"].compute_outcome == "success"
    assert by_id["sub-03"].delivery_outcome == "failed"
    assert by_id["sub-03"].overall_outcome == "failed"
    assert by_id["sub-04"].overall_outcome == "unknown"
    assert by_id["sub-05"].overall_outcome == "running"
    assert by_id["sub-05"].post_cutoff_events_ignored == 1


def test_zero_adjudicated_emits_na_never_zero(tmp_path: Path) -> None:
    submissions = [
        EntranceSubmission("sub-01", "req-01", True, "2026-07-01T10:00:00Z"),
        EntranceSubmission("sub-02", "req-02", True, "2026-07-01T10:01:00Z"),
    ]
    run_events = [
        RunEvent("sub-01", "req-01", "run-01", 1, "success", "success", False, "2026-07-01T10:02:00Z"),
        RunEvent("sub-02", "req-02", "run-02", 1, "failed", "not_attempted", False, "2026-07-01T10:03:00Z"),
    ]
    adjudications = [
        AdjudicationRecord("sub-01", "req-01", "run-01", False, None),
    ]

    report = summarize_reliability(run_events, submissions=submissions, adjudications=adjudications)
    assert report.summary.adjudicated_count == 0
    assert report.summary.unadjudicated_count == 2
    assert report.summary.incorrect_decision_rate is None
    assert report.summary.adjudication_rate_status == audit_common.STATUS_UNADJUDICATED
    assert report.summary.adjudication_coverage == pytest.approx(0.0)

    sub_path = tmp_path / "subs.json"
    ev_path = tmp_path / "events.json"
    adj_path = tmp_path / "adjs.json"
    sub_path.write_text(json.dumps([s.__dict__ for s in submissions]), encoding="utf-8")
    ev_path.write_text(json.dumps([e.__dict__ for e in run_events]), encoding="utf-8")
    adj_path.write_text(json.dumps([a.__dict__ for a in adjudications]), encoding="utf-8")

    out_dir = tmp_path / "out"
    assert reliability_main(
        [
            "--submissions",
            str(sub_path),
            "--run-events",
            str(ev_path),
            "--adjudications",
            str(adj_path),
            "--output-dir",
            str(out_dir),
        ]
    ) == 0

    summary_tsv = pd.read_csv(out_dir / "reliability_summary.tsv", sep="\t")
    summary_csv = pd.read_csv(out_dir / "reliability_summary.csv")
    assert pd.isna(summary_tsv.loc[0, "incorrect_decision_rate"])
    assert pd.isna(summary_csv.loc[0, "incorrect_decision_rate"])
    assert summary_tsv.loc[0, "adjudication_rate_status"] == "unadjudicated"

    prov_text = (out_dir / "reliability_provenance.json").read_text(encoding="utf-8")
    prov = json.loads(
        prov_text,
        parse_constant=lambda bad: (_ for _ in ()).throw(AssertionError(f"Bad JSON constant: {bad}")),
    )
    assert prov["denominators"]["adjudicated_count"] == 0


def test_cutoff_boundary_blocks_retroactive_closure_and_post_cutoff_intake() -> None:
    cutoff = "2026-07-01T12:00:00Z"
    submissions = [
        EntranceSubmission("sub-at-cutoff", "req-01", True, "2026-07-01T12:00:00Z"),
        EntranceSubmission("sub-before-no-ev", "req-02", True, "2026-07-01T11:30:00Z"),
        EntranceSubmission("sub-after-cutoff", "req-03", True, "2026-07-01T12:00:01Z"),
    ]
    run_events = [
        # Event exactly at cutoff is included (non-terminal)
        RunEvent("sub-at-cutoff", "req-01", "run-01", 1, "running", "running", False, "2026-07-01T12:00:00Z"),
        # Event 1 second after cutoff MUST NOT close the task
        RunEvent("sub-at-cutoff", "req-01", "run-01", 1, "success", "success", False, "2026-07-01T12:00:01Z"),
        # Task accepted before cutoff whose failure arrives after cutoff remains running at cutoff
        RunEvent("sub-before-no-ev", "req-02", "run-02", 1, "failed", "not_attempted", False, "2026-07-01T12:01:00Z"),
        # Post-cutoff submission event
        RunEvent("sub-after-cutoff", "req-03", "run-03", 1, "success", "success", False, "2026-07-01T12:02:00Z"),
    ]
    adjudications = [
        AdjudicationRecord(
            "sub-at-cutoff",
            "req-01",
            "run-01",
            True,
            True,
            adjudication_ts="2026-07-01T12:05:00Z",
        )
    ]

    report = summarize_reliability(
        run_events,
        submissions=submissions,
        adjudications=adjudications,
        cutoff_ts=cutoff,
    )
    assert report.summary.accepted_count == 2
    assert report.summary.running_count == 2
    assert report.summary.success_count == 0
    assert report.summary.failed_count == 0
    assert report.summary.adjudicated_count == 0
    assert report.summary.incorrect_decision_rate is None
    assert report.exclusions["post_cutoff_submissions"] == 1
    assert report.exclusions["post_cutoff_run_events"] == 3
    assert report.exclusions["post_cutoff_adjudications"] == 1


def test_unmatched_records_retained_from_both_sides(tmp_path: Path) -> None:
    submissions = [
        EntranceSubmission("sub-matched", "req-matched", True, "2026-07-01T10:00:00Z"),
        EntranceSubmission("sub-left-only", "req-left-only", True, "2026-07-01T10:05:00Z"),
        EntranceSubmission("sub-rejected", "req-rejected", False, "2026-07-01T10:06:00Z"),
    ]
    run_events = [
        # Matched via web_request_id when submission_id is omitted
        RunEvent("", "req-matched", "run-matched", 1, "success", "success", False, "2026-07-01T10:01:00Z"),
        # Right-side unmatched run event (missing submission)
        RunEvent("sub-ghost", "req-ghost", "run-ghost", 1, "failed", "failed", False, "2026-07-01T10:02:00Z"),
        # Run event for rejected submission
        RunEvent("sub-rejected", "req-rejected", "run-rej", 1, "success", "success", False, "2026-07-01T10:07:00Z"),
        # Crossed identifiers conflict
        RunEvent("sub-matched", "req-left-only", "run-conflict", 1, "failed", "failed", False, "2026-07-01T10:08:00Z"),
    ]
    adjudications = [
        # Right-side orphan adjudication
        AdjudicationRecord("sub-unknown-adj", "req-unknown-adj", "run-adj", True, False),
    ]

    report = summarize_reliability(
        run_events,
        submissions=submissions,
        adjudications=adjudications,
    )

    assert report.summary.accepted_count == 2
    assert report.summary.entry_rejected_count == 1
    assert report.summary.success_count == 1
    assert report.summary.running_count == 1
    assert report.summary.unmatched_left_count == 1
    assert report.summary.unmatched_right_count == 4
    assert report.summary.unmatched_count == 5

    reasons = {(u.side, u.source_table, u.unmatched_reason) for u in report.unmatched}
    assert ("left", "entrance_submissions", "no_matching_run_event") in reasons
    assert ("right", "run_events", "missing_entrance_submission") in reasons
    assert ("right", "run_events", "run_event_for_rejected_submission") in reasons
    assert ("right", "run_events", "identifier_conflict") in reasons
    assert ("right", "adjudications", "missing_entrance_submission") in reasons

    ev_path = tmp_path / "events.tsv"
    sub_path = tmp_path / "subs.tsv"
    adj_path = tmp_path / "adjs.tsv"
    pd.DataFrame([s.__dict__ for s in submissions]).to_csv(sub_path, sep="\t", index=False)
    pd.DataFrame([e.__dict__ for e in run_events]).to_csv(ev_path, sep="\t", index=False)
    pd.DataFrame([a.__dict__ for a in adjudications]).to_csv(adj_path, sep="\t", index=False)

    out_dir = tmp_path / "out"
    assert reliability_main(
        [
            "--submissions",
            str(sub_path),
            "--run-events",
            str(ev_path),
            "--adjudications",
            str(adj_path),
            "--output-dir",
            str(out_dir),
        ]
    ) == 0

    unmatched_tsv = pd.read_csv(out_dir / "unmatched.tsv", sep="\t")
    unmatched_csv = pd.read_csv(out_dir / "unmatched.csv")
    assert len(unmatched_tsv) == 5
    assert len(unmatched_csv) == 5


def test_missing_entrance_log_restricts_to_covered_scope(tmp_path: Path) -> None:
    run_events = [
        RunEvent("sub-01", "req-01", "run-01", 1, "success", "success", False, "2026-07-01T10:01:00Z"),
        RunEvent("sub-02", "req-02", "run-02", 1, "success", "failed", False, "2026-07-01T10:02:00Z"),
    ]
    adjudications = [
        AdjudicationRecord("sub-02", "req-02", "run-02", True, True),
    ]

    report = summarize_reliability(run_events, submissions=None, adjudications=adjudications)
    assert report.summary.entrance_log_present is False
    assert report.summary.sitewide_claim_allowed is False
    assert report.summary.scope == "covered_runs_only"
    assert report.summary.accepted_count is None
    assert report.summary.entry_rejected_count is None
    assert report.summary.total_initiated_count is None
    assert report.summary.sitewide_failure_rate is None
    assert report.summary.accepted_failure_rate is None
    assert report.summary.covered_task_count == 2
    assert report.summary.covered_failure_rate == pytest.approx(0.5)
    assert report.summary.incorrect_decision_rate == pytest.approx(1.0)
    assert "sitewide_claim_allowed=False" in report.summary.scope_note

    with pytest.raises(ValueError, match="entrance submissions log"):
        summarize_reliability(run_events, submissions=None, require_sitewide=True)

    ev_path = tmp_path / "events.json"
    ev_path.write_text(json.dumps([e.__dict__ for e in run_events]), encoding="utf-8")
    out_dir = tmp_path / "out"
    cli_fail = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--run-events",
            str(ev_path),
            "--output-dir",
            str(out_dir),
            "--require-sitewide",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cli_fail.returncode != 0


def test_output_isolation_and_schema_validators(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="decision_incorrect cannot be True"):
        validate_adjudication_record(
            {
                "submission_id": "sub-01",
                "decision_adjudicated": False,
                "decision_incorrect": True,
            }
        )
    with pytest.raises(ValueError, match="Unsupported compute_outcome"):
        validate_run_event(
            {
                "submission_id": "sub-01",
                "bot_run_id": "run-01",
                "attempt_index": 1,
                "compute_outcome": "maybe",
                "delivery_outcome": "success",
                "event_ts": "2026-07-01T10:00:00Z",
            }
        )
    with pytest.raises(ValueError, match=">= 1"):
        validate_run_event(
            {
                "submission_id": "sub-01",
                "bot_run_id": "run-01",
                "attempt_index": 0,
                "compute_outcome": "success",
                "delivery_outcome": "success",
                "event_ts": "2026-07-01T10:00:00Z",
            }
        )

    ev_path = tmp_path / "events.csv"
    ev_path.write_text(
        "submission_id,web_request_id,bot_run_id,attempt_index,compute_outcome,delivery_outcome,human_intervention,event_ts\n"
        "sub-01,req-01,run-01,1,success,success,false,2026-07-01T10:00:00Z\n",
        encoding="utf-8",
    )

    nonempty = tmp_path / "nonempty_out"
    nonempty.mkdir()
    (nonempty / "stale.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        reliability_main(["--run-events", str(ev_path), "--output-dir", str(nonempty)])

    with pytest.raises(ValueError, match="local_exports/reliability"):
        reliability_main(["--run-events", str(ev_path), "--output-dir", str(ROOT / "Fig. 2" / "bad")])

    out_dir = tmp_path / "clean_out"
    assert reliability_main(["--run-events", str(ev_path), "--output-dir", str(out_dir)]) == 0
    prov = json.loads((out_dir / "reliability_provenance.json").read_text(encoding="utf-8"))
    assert prov["source_sha256"]["run_events"] == audit_common.sha256_file(ev_path)
    assert prov["outputs"]["tasks_tsv"] == audit_common.sha256_file(out_dir / "reliability_tasks.tsv")
    assert prov["outputs"]["unmatched_csv"] == audit_common.sha256_file(out_dir / "unmatched.csv")


def test_analyst_evaluation_notebook_scope_note_and_validity() -> None:
    notebook = nbformat.read(ANALYST_NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    assert notebook.metadata.kernelspec.name == "python3"
    assert all(cell.source.strip() for cell in notebook.cells)

    submit_cells = [cell for cell in notebook.cells if "submit_log" in cell.source and "retrieve_plan_submit(" in cell.source]
    status_cells = [cell for cell in notebook.cells if "task_status(" in cell.source and "task_log(" in cell.source]
    assert len(submit_cells) == 1
    assert len(status_cells) == 1
    assert "not site-wide entry intake" in submit_cells[0].source.lower()
    assert "only locally logged runs" in status_cells[0].source.lower()

    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            assert CJK_RE.search(cell.source) is None
        elif cell.cell_type == "code":
            assert cell.execution_count is None
            assert cell.outputs == []
            comments = [
                token.string
                for token in tokenize.generate_tokens(io.StringIO(cell.source).readline)
                if token.type == tokenize.COMMENT
            ]
            assert CJK_RE.search("\n".join(comments)) is None
