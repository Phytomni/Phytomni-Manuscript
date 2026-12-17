"""Offline tests for SeedBench answer audit gate and audited recomputation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from openpyxl import Workbook

from scripts import audit_common
from scripts import freeze_seedbench_metrics
from scripts import seedbench_answer_audit


ROOT = Path(__file__).resolve().parents[1]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_workbook(path: Path, *, qa1_response: str = "OsD18") -> Path:
    workbook = Workbook()
    summary = workbook.active
    summary.title = "summary"
    summary.append(["task_id", "metric", *freeze_seedbench_metrics.SUMMARY_HEADERS])

    counts = {"QA-1": 2, "QA-2": 2, "QA-3": 2, "QA-4": 2}
    for task, count in counts.items():
        metric = freeze_seedbench_metrics.METRICS[task]
        summary.append([task, metric, *([0.5] * 8)])
        sheet = workbook.create_sheet(task)
        sheet.cell(1, 1, "ID")
        for i, header in enumerate(freeze_seedbench_metrics.DETAIL_HEADERS):
            col = 10 + 2 * i
            sheet.cell(1, col, header)
            sheet.cell(2, col, "Response")
            sheet.cell(2, col + 1, "Final judgment result")
        for row_idx in range(count):
            row_num = row_idx + 3
            sheet.cell(row_num, 1, f"q-{task}-{row_idx + 1}")
            for model_idx in range(8):
                col = 10 + 2 * model_idx
                response_val = qa1_response if (task == "QA-1" and row_idx == 0 and model_idx == 0) else "OsD18"
                sheet.cell(row_num, col, response_val)
                if task in ("QA-3", "QA-4"):
                    sheet.cell(row_num, col + 1, "ROUGE-L F1 score=0.500000")
                elif task == "QA-1":
                    sheet.cell(row_num, col + 1, 1 if row_idx == 0 else 0)
                else:
                    sheet.cell(row_num, col + 1, "macro-f1-sample")
    workbook.save(path)
    workbook.close()
    return path


def test_python_dash_s_help_and_import(tmp_path):
    for script in ("scripts/seedbench_answer_audit.py", "scripts/freeze_seedbench_metrics.py"):
        res = subprocess.run(
            [sys.executable, "-S", str(ROOT / script), "--help"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert res.returncode == 0, res.stderr
        assert "--output-dir" in res.stdout

    imp = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.seedbench_answer_audit as a, scripts.freeze_seedbench_metrics as f; "
            "assert a.RULE_VERSION and f.METRICS['QA-2'] == 'Macro-F1'",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert imp.returncode == 0, imp.stderr


def test_align_seedbench_artifacts_joins_streams_and_rejects_duplicates():
    ans = "OsFTL2"
    aligned = seedbench_answer_audit.align_seedbench_artifacts(
        raw_answers=[
            {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "raw_full_answer": ans}
        ],
        final_answers=[
            {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "final_answer": ans, "item_score": 1.0}
        ],
        tool_logs=[
            {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "tool_log": "search(OsFTL2) -> hit"}
        ],
        display_previews=[
            {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "display_preview": ans}
        ],
        digests=[
            {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "raw_answer_sha256": _sha(ans)}
        ],
    )
    assert len(aligned) == 1
    results, summary = seedbench_answer_audit.audit_answer_records(aligned)
    assert results[0].status == audit_common.STATUS_MEASURED
    assert results[0].scorable is True
    assert summary["scorable_records"] == 1

    with pytest.raises(ValueError, match="Duplicate alignment key"):
        seedbench_answer_audit.align_seedbench_artifacts(
            raw_answers=[
                {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "raw_full_answer": "A"},
                {"task": "QA-1", "question_id": "q1", "model": "Phyto-Reasoner", "run_id": "r1", "raw_full_answer": "B"},
            ]
        )


def test_truncated_preview_not_scored_as_full_answer(tmp_path):
    full_good = "OsD18 promotes gibberellin biosynthesis."
    full_trunc_ellipsis = "OsFTL2 promotes flowering under short days."
    full_trunc_marker = "Heading date is controlled by Hd1."
    full_len_mismatch = "Ghd7 represses heading under long days."

    records = [
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-3",
            question_id="q1",
            model="Phyto-Reasoner",
            run_id="run-1",
            raw_full_answer=full_good,
            final_answer=full_good,
            display_preview=full_good,
            raw_answer_sha256=_sha(full_good),
            item_score=1.0,
        ),
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-3",
            question_id="q2",
            model="Phyto-Reasoner",
            run_id="run-1",
            raw_full_answer=full_trunc_ellipsis,
            final_answer=full_trunc_ellipsis,
            display_preview="OsFTL2 promotes...",
            raw_answer_sha256=_sha(full_trunc_ellipsis),
            item_score=0.0,
        ),
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-3",
            question_id="q3",
            model="Phyto-Reasoner",
            run_id="run-1",
            raw_full_answer=full_trunc_marker,
            final_answer="Heading date is controlled [truncated]",
            display_preview=full_trunc_marker,
            raw_answer_sha256=_sha(full_trunc_marker),
            item_score=0.2,
        ),
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-3",
            question_id="q4",
            model="Phyto-Reasoner",
            run_id="run-1",
            raw_full_answer=full_len_mismatch,
            final_answer=full_len_mismatch,
            display_preview="Ghd7 represses heading",
            raw_answer_sha256=_sha(full_len_mismatch),
            item_score=0.4,
        ),
    ]

    jsonl_path = tmp_path / "records.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "task": r.task,
                    "question_id": r.question_id,
                    "model": r.model,
                    "run_id": r.run_id,
                    "raw_full_answer": r.raw_full_answer,
                    "final_answer": r.final_answer,
                    "display_preview": r.display_preview,
                    "raw_answer_sha256": r.raw_answer_sha256,
                    "item_score": r.item_score,
                }
            )
            for r in records
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "audit-out"
    summary_df, audit_df, excluded_df, prov_meta = freeze_seedbench_metrics.recompute_metrics(
        audit_records_path=jsonl_path
    )
    prov = freeze_seedbench_metrics.write_recomputed_outputs(
        summary_df,
        audit_df,
        excluded_df,
        prov_meta,
        out_dir,
        input_paths=(jsonl_path,),
    )

    assert len(excluded_df) == 3
    assert set(excluded_df["question_id"]) == {"q2", "q3", "q4"}
    assert set(excluded_df["status"]) == {audit_common.STATUS_TRUNCATED}
    assert all(val in audit_common.NON_SCORABLE_STATUSES for val in excluded_df["status"])

    row = summary_df.loc[(summary_df["Task"] == "QA-3") & (summary_df["Model"] == "Phyto-Reasoner")].iloc[0]
    assert row["CohortN"] == 4
    assert row["ScorableN"] == 1
    assert row["ExcludedN"] == 3
    assert bool(row["CohortComplete"]) is False
    assert row["Score"] == pytest.approx(1.0)
    assert prov["exclusions"] == {"truncated": 3}

    # Workbook Response cell truncation must also block scoring even if audit record preview omitted.
    wb_path = _make_workbook(tmp_path / "wb.xlsx", qa1_response="OsD18 truncated...")
    wb_records = [
        {
            "task": "QA-1",
            "question_id": "q-QA-1-1",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": "OsD18 full verified answer",
            "final_answer": "OsD18 full verified answer",
            "raw_answer_sha256": _sha("OsD18 full verified answer"),
            "item_score": 1.0,
        }
    ]
    wb_summary, _, wb_excluded, _ = freeze_seedbench_metrics.recompute_metrics(
        source_path=wb_path,
        audit_records=wb_records,
    )
    q1_excl = wb_excluded.loc[
        (wb_excluded["task"] == "QA-1")
        & (wb_excluded["question_id"] == "q-QA-1-1")
        & (wb_excluded["model"] == "Phyto-Reasoner")
    ].iloc[0]
    assert q1_excl["status"] == audit_common.STATUS_TRUNCATED
    qa1_row = wb_summary.loc[(wb_summary["Task"] == "QA-1") & (wb_summary["Model"] == "Phyto-Reasoner")].iloc[0]
    assert qa1_row["ScorableN"] == 0
    assert math.isnan(qa1_row["Score"])


def test_log_contaminated_detection_vs_clean_short_answer(tmp_path):
    clean = "OsD18"
    contaminated_marker = "Search Query: OsD18\nRetrieved Documents: LOC_Os01g06600\nOsD18"
    contaminated_tag = "<tool_call>{\"name\": \"search\", \"query\": \"Hd1\"}</tool_call>Hd1"
    tool_snippet = "query=MOC1 -> hit:LOC_Os06g40780 locus match"
    contaminated_from_log = f"{tool_snippet}\nMOC1"

    records = [
        {
            "task": "QA-1",
            "question_id": "q-clean",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": clean,
            "final_answer": clean,
            "display_preview": clean,
            "tool_log": "query=OsD18 -> hit:LOC_Os01g06600",
            "raw_answer_sha256": _sha(clean),
        },
        {
            "task": "QA-1",
            "question_id": "q-marker",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": contaminated_marker,
            "final_answer": contaminated_marker,
            "display_preview": contaminated_marker,
            "raw_answer_sha256": _sha(contaminated_marker),
        },
        {
            "task": "QA-1",
            "question_id": "q-tag",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": contaminated_tag,
            "final_answer": contaminated_tag,
            "display_preview": contaminated_tag,
            "raw_answer_sha256": _sha(contaminated_tag),
        },
        {
            "task": "QA-1",
            "question_id": "q-log-overlap",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": contaminated_from_log,
            "final_answer": contaminated_from_log,
            "display_preview": contaminated_from_log,
            "tool_log": tool_snippet,
            "raw_answer_sha256": _sha(contaminated_from_log),
        },
    ]

    audit_df, excluded_df, prov = seedbench_answer_audit.run_answer_audit(
        records=records,
        output_dir=tmp_path / "log-audit",
    )
    by_qid = audit_df.set_index("question_id")
    assert by_qid.loc["q-clean", "status"] == audit_common.STATUS_MEASURED
    assert bool(by_qid.loc["q-clean", "scorable"]) is True
    for qid in ("q-marker", "q-tag", "q-log-overlap"):
        assert by_qid.loc[qid, "status"] == audit_common.STATUS_LOG_CONTAMINATED
        assert bool(by_qid.loc[qid, "scorable"]) is False
    assert set(excluded_df["question_id"]) == {"q-marker", "q-tag", "q-log-overlap"}
    assert prov["exclusions"] == {"log_contaminated": 3}


def test_explicit_empty_answer_vs_missing_full_answer(tmp_path):
    empty_sha = _sha("")
    tsv_path = tmp_path / "records.tsv"
    tsv_path.write_text(
        "\n".join(
            [
                "task\tquestion_id\tmodel\trun_id\traw_full_answer\tfinal_answer\tdisplay_preview\traw_answer_sha256\texplicit_empty\titem_score",
                f"QA-4\tq-empty\tPhyto-Reasoner\trun-1\t\t\t\t{empty_sha}\ttrue\t0.0",
                "QA-4\tq-missing\tPhyto-Reasoner\trun-1\t\t\t\t\tfalse\t0.0",
                "QA-4\tq-preview-only\tPhyto-Reasoner\trun-1\t\t\tOsD18\t\tfalse\t1.0",
                f"QA-4\tq-clean\tPhyto-Reasoner\trun-1\tOsD18\tOsD18\tOsD18\t{_sha('OsD18')}\tfalse\t1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary_df, audit_df, excluded_df, prov_meta = freeze_seedbench_metrics.recompute_metrics(
        audit_records_path=tsv_path
    )
    by_qid = audit_df.set_index("question_id")
    assert by_qid.loc["q-empty", "status"] == audit_common.STATUS_MEASURED_ZERO
    assert bool(by_qid.loc["q-empty", "scorable"]) is True
    assert by_qid.loc["q-missing", "status"] == audit_common.STATUS_NOT_MEASURED
    assert bool(by_qid.loc["q-missing", "scorable"]) is False
    assert by_qid.loc["q-preview-only", "status"] == audit_common.STATUS_UNVERIFIED
    assert bool(by_qid.loc["q-preview-only", "scorable"]) is False
    assert by_qid.loc["q-clean", "status"] == audit_common.STATUS_MEASURED
    assert bool(by_qid.loc["q-clean", "scorable"]) is True

    # q-empty (0.0) + q-clean (1.0) -> scorable_n=2, score=0.5; missing/preview-only excluded.
    row = summary_df.iloc[0]
    assert row["CohortN"] == 4
    assert row["ScorableN"] == 2
    assert row["ExcludedN"] == 2
    assert row["Score"] == pytest.approx(0.5)
    assert set(excluded_df["question_id"]) == {"q-missing", "q-preview-only"}
    assert prov_meta["denominators"] == {"total_records": 4, "scorable_records": 2, "excluded_records": 2}


def test_digest_mismatch_and_missing_digest_are_unverified():
    records = [
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-1",
            question_id="q-bad-digest",
            model="GPT-5",
            run_id="run-1",
            raw_full_answer="OsD18",
            final_answer="OsD18",
            display_preview="OsD18",
            raw_answer_sha256="0" * 64,
        ),
        seedbench_answer_audit.AnswerAuditRecord(
            task="QA-1",
            question_id="q-no-digest",
            model="GPT-5",
            run_id="run-1",
            raw_full_answer="OsD18",
            final_answer="OsD18",
            display_preview="OsD18",
            raw_answer_sha256=None,
        ),
    ]
    results, summary = seedbench_answer_audit.audit_answer_records(records)
    assert [r.status for r in results] == [audit_common.STATUS_UNVERIFIED, audit_common.STATUS_UNVERIFIED]
    assert all(not r.scorable for r in results)
    assert summary["exclusions"] == {"unverified": 2}


def test_qa2_uses_harmonic_mean_of_sample_averaged_precision_and_recall():
    a1, a2, a3 = "GeneA", "", "GeneB..."
    records = [
        {
            "task": "QA-2",
            "question_id": "q1",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": a1,
            "final_answer": a1,
            "display_preview": a1,
            "raw_answer_sha256": _sha(a1),
            "precision": 1.0,
            "recall": 0.5,
        },
        {
            "task": "QA-2",
            "question_id": "q2",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": a2,
            "final_answer": a2,
            "display_preview": a2,
            "raw_answer_sha256": _sha(a2),
            "explicit_empty": True,
            "precision": 0.0,
            "recall": 0.5,
        },
        {
            "task": "QA-2",
            "question_id": "q3-excluded",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": a3,
            "final_answer": a3,
            "display_preview": a3,
            "raw_answer_sha256": _sha(a3),
            "precision": 1.0,
            "recall": 1.0,
        },
    ]
    # Scorable items: q1 (P=1.0, R=0.5, F1=2/3) and q2 (P=0.0, R=0.5, F1=0.0).
    # Mean P = 0.5, Mean R = 0.5 -> Harmonic mean = 0.5 (whereas mean of per-item F1 = 1/3 = 0.3333).
    summary_df, _, excluded_df, _ = freeze_seedbench_metrics.recompute_metrics(audit_records=records)
    assert len(excluded_df) == 1
    row = summary_df.iloc[0]
    assert row["Metric"] == "Macro-F1"
    assert row["ScorableN"] == 2
    assert row["CohortN"] == 3
    assert row["Score"] == pytest.approx(0.5)

    # Without sample P/R, QA-2 must not fall back to item_score.
    no_pr = [
        {
            "task": "QA-2",
            "question_id": "q1",
            "model": "Phyto-Reasoner",
            "run_id": "run-1",
            "raw_full_answer": a1,
            "final_answer": a1,
            "display_preview": a1,
            "raw_answer_sha256": _sha(a1),
            "item_score": 0.9,
        }
    ]
    no_pr_df, _, _, _ = freeze_seedbench_metrics.recompute_metrics(audit_records=no_pr)
    assert math.isnan(no_pr_df.iloc[0]["Score"])
    assert no_pr_df.iloc[0]["Status"] == audit_common.STATUS_UNVERIFIED


def test_recompute_enforces_isolated_output_dir_and_sanitized_provenance(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "Supplementary Fig. 20").mkdir(parents=True)
    ans = "OsD18"
    records_file = tmp_path / "1-3_0001_private_records.jsonl"
    records_file.write_text(
        json.dumps(
            {
                "task": "QA-1",
                "question_id": "q1",
                "model": "Phyto-Reasoner",
                "run_id": "run-1",
                "raw_full_answer": ans,
                "final_answer": ans,
                "display_preview": ans,
                "raw_answer_sha256": _sha(ans),
                "item_score": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary_df, audit_df, excluded_df, prov_meta = freeze_seedbench_metrics.recompute_metrics(
        audit_records_path=records_file
    )

    for bad_dir in (
        fake_repo / "Supplementary Fig. 20",
        fake_repo / "local_exports" / "other-topic" / "run-01",
    ):
        with pytest.raises(ValueError):
            freeze_seedbench_metrics.write_recomputed_outputs(
                summary_df,
                audit_df,
                excluded_df,
                prov_meta,
                bad_dir,
                input_paths=(records_file,),
                repo_root=fake_repo,
            )

    good_dir = fake_repo / "local_exports" / "seedbench-audit" / "run-01"
    prov = freeze_seedbench_metrics.write_recomputed_outputs(
        summary_df,
        audit_df,
        excluded_df,
        prov_meta,
        good_dir,
        input_paths=(records_file,),
        repo_root=fake_repo,
    )
    assert sorted(p.name for p in good_dir.iterdir()) == [
        "SeedBench-for_plot-provenance.json",
        "SeedBench-for_plot.tsv",
        "answer_audit.tsv",
        "excluded_items.tsv",
    ]
    prov_text = (good_dir / "SeedBench-for_plot-provenance.json").read_text(encoding="utf-8")
    assert "1-3_0001" not in prov_text
    assert str(tmp_path) not in prov_text
    assert prov["source_sha256"]["audit_records"] == hashlib.sha256(records_file.read_bytes()).hexdigest()
    assert prov["mode"] == "recompute"

    # Non-empty directory must be rejected on second write.
    with pytest.raises(ValueError, match="new or empty"):
        freeze_seedbench_metrics.write_recomputed_outputs(
            summary_df,
            audit_df,
            excluded_df,
            prov_meta,
            good_dir,
            input_paths=(records_file,),
            repo_root=fake_repo,
        )


def test_recompute_on_workbook_without_raw_answers_blocks_scoring(tmp_path):
    wb_path = _make_workbook(tmp_path / "wb.xlsx")
    summary_df, audit_df, excluded_df, prov_meta = freeze_seedbench_metrics.recompute_metrics(
        source_path=wb_path
    )
    assert len(excluded_df) == len(audit_df) == 64
    assert summary_df["ScorableN"].eq(0).all()
    assert summary_df["Score"].isna().all()
    assert prov_meta["denominators"] == {
        "total_records": 64,
        "scorable_records": 0,
        "excluded_records": 64,
    }


def test_legacy_mode_regression_parity_and_idempotent_overwrite(tmp_path):
    # Build a full-count workbook matching legacy schema to verify --mode legacy parity.
    wb_path = tmp_path / "legacy-source.xlsx"
    workbook = Workbook()
    summary = workbook.active
    summary.title = "summary"
    summary.append(["task_id", "metric", *freeze_seedbench_metrics.SUMMARY_HEADERS])
    for task, count in freeze_seedbench_metrics.EXPECTED_COUNTS.items():
        if task in ("QA-1", "QA-2"):
            scores = [0.5 + i / 100 for i in range(8)]
        else:
            scores = [round((i + 1) / 10, 4) for i in range(8)]
        summary.append([task, freeze_seedbench_metrics.METRICS[task], *scores])
        sheet = workbook.create_sheet(task)
        sheet.cell(1, 1, "ID")
        for i, model in enumerate(freeze_seedbench_metrics.DETAIL_HEADERS):
            col = 10 + 2 * i
            sheet.cell(1, col, model)
            sheet.cell(2, col, "Response")
            sheet.cell(2, col + 1, "Final judgment result")
        for row_idx in range(count):
            row_num = row_idx + 3
            sheet.cell(row_num, 1, f"id-{task}-{row_idx}")
            for model_idx in range(8):
                col = 10 + 2 * model_idx
                sheet.cell(row_num, col, "resp")
                judgment = (
                    f"ROUGE-L F1 score={(model_idx + 1) / 10:.6f}"
                    if task in ("QA-3", "QA-4")
                    else "legacy-summary"
                )
                sheet.cell(row_num, col + 1, judgment)
    workbook.save(wb_path)
    workbook.close()

    out_default = tmp_path / "out-default"
    out_legacy = tmp_path / "out-legacy"
    assert freeze_seedbench_metrics.main(["--source", str(wb_path), "--output-dir", str(out_default)]) == 0
    assert (
        freeze_seedbench_metrics.main(
            ["--mode", "legacy", "--source", str(wb_path), "--output-dir", str(out_legacy)]
        )
        == 0
    )
    assert (out_default / "SeedBench-for_plot.tsv").read_bytes() == (
        out_legacy / "SeedBench-for_plot.tsv"
    ).read_bytes()
    assert (out_default / "SeedBench-for_plot-provenance.json").read_bytes() == (
        out_legacy / "SeedBench-for_plot-provenance.json"
    ).read_bytes()
    # Idempotent overwrite in legacy mode remains supported.
    assert (
        freeze_seedbench_metrics.main(
            ["--mode", "legacy", "--source", str(wb_path), "--output-dir", str(out_legacy)]
        )
        == 0
    )


def test_cli_entrypoints_for_answer_audit_and_recompute(tmp_path):
    ans = "OsD18"
    records_path = tmp_path / "cli_records.json"
    records_path.write_text(
        json.dumps(
            [
                {
                    "task": "QA-1",
                    "question_id": "q1",
                    "model": "Phyto-Reasoner",
                    "run_id": "run-1",
                    "raw_full_answer": ans,
                    "final_answer": ans,
                    "display_preview": ans,
                    "raw_answer_sha256": _sha(ans),
                    "item_score": 1.0,
                },
                {
                    "task": "QA-1",
                    "question_id": "q2",
                    "model": "Phyto-Reasoner",
                    "run_id": "run-1",
                    "raw_full_answer": "Full text answer",
                    "final_answer": "Full text answer",
                    "display_preview": "Full text...",
                    "raw_answer_sha256": _sha("Full text answer"),
                    "item_score": 0.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    audit_out = tmp_path / "cli-audit-out"
    assert (
        seedbench_answer_audit.main(
            ["--records", str(records_path), "--output-dir", str(audit_out)]
        )
        == 0
    )
    assert sorted(p.name for p in audit_out.iterdir()) == [
        "answer_audit-provenance.json",
        "answer_audit.tsv",
        "excluded_items.tsv",
    ]

    recompute_out = tmp_path / "cli-recompute-out"
    assert (
        freeze_seedbench_metrics.main(
            [
                "--mode",
                "recompute",
                "--audit-records",
                str(records_path),
                "--output-dir",
                str(recompute_out),
            ]
        )
        == 0
    )
    assert sorted(p.name for p in recompute_out.iterdir()) == [
        "SeedBench-for_plot-provenance.json",
        "SeedBench-for_plot.tsv",
        "answer_audit.tsv",
        "excluded_items.tsv",
    ]
    recomputed = pd.read_csv(recompute_out / "SeedBench-for_plot.tsv", sep="\t")
    assert recomputed.loc[0, "Score"] == pytest.approx(1.0)
    assert int(recomputed.loc[0, "ScorableN"]) == 1
    assert int(recomputed.loc[0, "ExcludedN"]) == 1
