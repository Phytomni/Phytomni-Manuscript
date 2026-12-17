"""Offline unit and CLI tests for stage-stratified benchmark overlap auditing."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import audit_benchmark_overlap as abo
from scripts import audit_common


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_python_dash_s_help_and_stdlib_top_level_import(tmp_path):
    script_path = audit_common.REPO_ROOT / "scripts" / "audit_benchmark_overlap.py"
    help_result = subprocess.run(
        [sys.executable, "-S", str(script_path), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--benchmark-items" in help_result.stdout
    assert "--stage-manifests" in help_result.stdout
    assert "--output-dir" in help_result.stdout
    assert "--similarity-threshold" in help_result.stdout
    assert list(tmp_path.iterdir()) == []

    import_result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys; import scripts.audit_benchmark_overlap as m; "
                "assert 'pandas' not in sys.modules; "
                "assert 'numpy' not in sys.modules; "
                "assert m.STAGES == ('pretraining', 'sft', 'retrieval')"
            ),
        ],
        cwd=audit_common.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert import_result.returncode == 0, import_result.stderr


def test_missing_corpus_is_not_zero_overlap(tmp_path):
    items = (
        abo.BenchmarkItem(
            item_id="item_1",
            benchmark_version="v1",
            question="Which gene regulates flowering time in Oryza sativa?",
            answer="Hd1",
            source_document="Rice heading date regulation involves Hd1.",
            score=1.0,
        ),
    )
    # pretraining: accessible_flag=False; sft: omitted; retrieval: accessible=True with missing snapshot_sha256
    manifests = (
        abo.StageCorpusManifest(
            stage="pretraining",
            snapshot_id="pretrain-2025",
            snapshot_sha256="",
            cutoff_date="2025-01-01",
            accessible_flag=False,
            exclusion_reason="licensed_corpus_unavailable",
        ),
        abo.StageCorpusManifest(
            stage="retrieval",
            snapshot_id="ret-2025",
            snapshot_sha256="",
            cutoff_date="2025-02-01",
            accessible_flag=True,
            corpus_records=(),
        ),
    )

    report = abo.audit_benchmark_overlap(items, manifests)
    assert set(report.unverified_stages) == {"pretraining", "sft", "retrieval"}

    for summary in report.stage_summaries:
        assert summary.status == audit_common.STATUS_UNVERIFIED
        assert summary.missing_scope != ""
        assert summary.confirmed_overlap_count is None
        assert summary.confirmed_overlap_rate is None
        assert summary.exact_raw_match_count is None
        assert summary.normalized_match_count is None
        assert summary.unadjudicated_count is None

    for sens in report.sensitivity_summaries:
        assert sens.status == audit_common.STATUS_UNVERIFIED
        assert sens.clean_items_count is None
        assert sens.confirmed_overlap_items_count is None
        assert sens.clean_mean_score is None

    out_dir = tmp_path / "out_unverified"
    paths = abo.write_audit_outputs(
        report,
        out_dir,
        source_sha256={"items": SHA_A, "manifests": SHA_B},
    )
    stage_rows = _read_tsv(paths["stage_overlap_summary"])
    assert len(stage_rows) == 9
    for row in stage_rows:
        assert row["status"] == "unverified"
        assert row["missing_scope"] != ""
        assert row["confirmed_overlap_count"] == ""
        assert row["confirmed_overlap_rate"] == ""


def test_exact_raw_vs_normalized_match_across_fields():
    items = (
        abo.BenchmarkItem(
            item_id="q_exact",
            benchmark_version="v1",
            question="What is the role of OsD18 in gibberellin biosynthesis?",
            answer="GA 3-oxidase",
            source_document="OsD18 encodes GA3ox2 in rice.",
        ),
        abo.BenchmarkItem(
            item_id="q_norm",
            benchmark_version="v1",
            question="How does OsSPL14—affect panicle branching?",
            answer="Promotes branching",
            source_document="",  # missing source_document -> not_measured for source_document
        ),
        abo.BenchmarkItem(
            item_id="q_clean",
            benchmark_version="v1",
            question="Which Arabidopsis locus regulates trichome spacing?",
            answer="GL1",
            source_document="GL1 encodes a MYB transcription factor.",
        ),
    )
    manifests = (
        abo.StageCorpusManifest(
            stage="pretraining",
            snapshot_id="pt-1",
            snapshot_sha256=SHA_A,
            cutoff_date="2025-01-01",
            accessible_flag=True,
            corpus_records=(
                abo.CorpusRecord(
                    record_id="rec_exact",
                    question="What is the role of OsD18 in gibberellin biosynthesis?",
                    answer="GA 3-oxidase",
                    source_document="OsD18 encodes GA3ox2 in rice.",
                ),
                abo.CorpusRecord(
                    record_id="rec_norm",
                    question="  how does osspl14 affect panicle branching  ",
                    answer="promotes branching!",
                ),
            ),
        ),
        abo.StageCorpusManifest(
            stage="sft",
            snapshot_id="sft-1",
            snapshot_sha256=SHA_B,
            cutoff_date="2025-01-15",
            accessible_flag=True,
            corpus_records=(),
        ),
        abo.StageCorpusManifest(
            stage="retrieval",
            snapshot_id="ret-1",
            snapshot_sha256=SHA_C,
            cutoff_date="2025-02-01",
            accessible_flag=True,
            corpus_records=(),
        ),
    )

    report = abo.audit_benchmark_overlap(items, manifests)
    pt_details = {
        (row.item_id, row.field): row
        for row in report.item_details
        if row.stage == "pretraining"
    }

    # Exact raw match
    assert pt_details[("q_exact", "question")].exact_raw_match is True
    assert pt_details[("q_exact", "question")].normalized_match is True
    assert pt_details[("q_exact", "question")].match_type == "exact_raw"
    assert pt_details[("q_exact", "question")].confirmed_overlap is True
    assert pt_details[("q_exact", "question_plus_answer")].exact_raw_match is True
    assert pt_details[("q_exact", "question_plus_answer")].answer_leakage is True
    assert pt_details[("q_exact", "source_document")].exact_raw_match is True

    # Punctuation / case / whitespace normalized match
    assert pt_details[("q_norm", "question")].exact_raw_match is False
    assert pt_details[("q_norm", "question")].normalized_match is True
    assert pt_details[("q_norm", "question")].match_type == "normalized"
    assert pt_details[("q_norm", "question")].confirmed_overlap is True
    assert pt_details[("q_norm", "question_plus_answer")].exact_raw_match is False
    assert pt_details[("q_norm", "question_plus_answer")].normalized_match is True
    assert pt_details[("q_norm", "source_document")].status == audit_common.STATUS_NOT_MEASURED

    # Clean item
    assert pt_details[("q_clean", "question")].confirmed_overlap is False
    assert pt_details[("q_clean", "question")].status == audit_common.STATUS_MEASURED_ZERO

    pt_summaries = {row.field: row for row in report.stage_summaries if row.stage == "pretraining"}
    assert pt_summaries["question"].scorable_items == 3
    assert pt_summaries["question"].exact_raw_match_count == 1
    assert pt_summaries["question"].normalized_match_count == 2
    assert pt_summaries["question"].confirmed_overlap_count == 2
    assert pt_summaries["question"].confirmed_overlap_rate == pytest.approx(2 / 3)

    assert pt_summaries["source_document"].scorable_items == 2
    assert pt_summaries["source_document"].confirmed_overlap_count == 1
    assert pt_summaries["source_document"].confirmed_overlap_rate == pytest.approx(0.5)


def test_approximate_paraphrase_held_as_unadjudicated_until_verified():
    items = (
        abo.BenchmarkItem(
            item_id="para_1",
            benchmark_version="v1",
            question="Which rice transcription factor controls grain width and weight?",
            answer="GW2",
        ),
        abo.BenchmarkItem(
            item_id="para_2",
            benchmark_version="v1",
            question="Which Arabidopsis kinase regulates stomatal closure under drought stress?",
            answer="OST1",
        ),
    )
    manifests = (
        abo.StageCorpusManifest(
            stage="sft",
            snapshot_id="sft-1",
            snapshot_sha256=SHA_B,
            cutoff_date="2025-01-10",
            accessible_flag=True,
            corpus_records=(
                abo.CorpusRecord(
                    record_id="sft_rec_1",
                    question="Which rice transcription factor regulates grain width and seed weight?",
                    answer="GW2",
                ),
                abo.CorpusRecord(
                    record_id="sft_rec_2",
                    question="Which Arabidopsis protein kinase mediates stomatal closure during drought stress?",
                    answer="OST1",
                ),
            ),
        ),
    )

    # Without adjudication: approximate matches MUST remain unadjudicated and never auto-confirmed
    unadj_report = abo.audit_benchmark_overlap(
        items, manifests, similarity_threshold=0.55, similarity_metric="token_jaccard"
    )
    sft_q = next(
        s for s in unadj_report.stage_summaries if s.stage == "sft" and s.field == "question"
    )
    assert sft_q.confirmed_overlap_count == 0
    assert sft_q.confirmed_overlap_rate == 0.0
    assert sft_q.unadjudicated_count == 2

    for d in unadj_report.item_details:
        if d.stage == "sft" and d.field in ("question", "question_plus_answer"):
            assert d.approximate_match is True
            assert d.adjudication_status == audit_common.STATUS_UNADJUDICATED
            assert d.confirmed_overlap is False
            assert d.flagged_suspect is True

    # Non-independent adjudication must be rejected
    with pytest.raises(ValueError):
        abo.AdjudicationRecord(
            stage="sft",
            item_id="para_1",
            field="question",
            record_id="sft_rec_1",
            verdict="confirmed_overlap",
            adjudicator_id="auto_llm",
            adjudication_source="automated",
        )

    # Independent adjudication resolves para_1 -> confirmed_overlap, para_2 -> not_overlap
    adjudications = (
        abo.AdjudicationRecord(
            stage="sft",
            item_id="para_1",
            field="question",
            record_id="sft_rec_1",
            verdict="confirmed_overlap",
            adjudicator_id="curator_01",
        ),
        abo.AdjudicationRecord(
            stage="sft",
            item_id="para_2",
            field="question",
            record_id="sft_rec_2",
            verdict="not_overlap",
            adjudicator_id="curator_01",
        ),
    )
    adj_report = abo.audit_benchmark_overlap(
        items,
        manifests,
        adjudications=adjudications,
        similarity_threshold=0.55,
        similarity_metric="token_jaccard",
    )
    adj_q = next(s for s in adj_report.stage_summaries if s.stage == "sft" and s.field == "question")
    assert adj_q.confirmed_overlap_count == 1
    assert adj_q.unadjudicated_count == 0


def test_same_topic_different_answer_is_not_answer_leakage():
    items = (
        abo.BenchmarkItem(
            item_id="topic_1",
            benchmark_version="v1",
            question="Which rice gene regulates heading date under photoperiod?",
            answer="Hd1",
            topic="rice_heading_date",
        ),
    )
    manifests = (
        abo.StageCorpusManifest(
            stage="retrieval",
            snapshot_id="ret-1",
            snapshot_sha256=SHA_C,
            cutoff_date="2025-03-01",
            accessible_flag=True,
            corpus_records=(
                abo.CorpusRecord(
                    record_id="ret_diff_ans",
                    question="Which rice gene regulates heading date under photoperiod?",
                    answer="Ghd7",
                    topic="rice_heading_date",
                ),
            ),
        ),
    )

    report = abo.audit_benchmark_overlap(items, manifests, similarity_threshold=0.5)
    ret_qa = next(
        d for d in report.item_details if d.stage == "retrieval" and d.field == "question_plus_answer"
    )
    assert ret_qa.match_type == "same_topic_different_answer"
    assert ret_qa.confirmed_overlap is False
    assert ret_qa.answer_leakage is False
    assert ret_qa.flagged_suspect is False
    assert ret_qa.adjudication_status == audit_common.STATUS_MEASURED_ZERO

    ret_qa_summary = next(
        s for s in report.stage_summaries if s.stage == "retrieval" and s.field == "question_plus_answer"
    )
    assert ret_qa_summary.confirmed_overlap_count == 0
    assert ret_qa_summary.same_topic_different_answer_count == 1
    assert ret_qa_summary.unadjudicated_count == 0


def test_stage_stratification_coverage_and_sensitivity_analysis():
    items = (
        abo.BenchmarkItem(
            item_id="i1",
            benchmark_version="v2",
            question="What is the primary function of ZmCCT in maize?",
            answer="Photoperiod sensitivity",
            score=1.0,
        ),
        abo.BenchmarkItem(
            item_id="i2",
            benchmark_version="v2",
            question="Which soybean locus controls determinate stem growth habit?",
            answer="Dt1",
            score=1.0,
        ),
        abo.BenchmarkItem(
            item_id="i3",
            benchmark_version="v2",
            question="Which wheat gene confers vernalization requirement?",
            answer="VRN1",
            score=0.0,
        ),
        abo.BenchmarkItem(
            item_id="i4",
            benchmark_version="v2",
            question="Which barley gene regulates row type in spike architecture?",
            answer="Vrs1",
            score=0.0,
        ),
    )
    manifests = (
        abo.StageCorpusManifest(
            stage="pretraining",
            snapshot_id="pt-2025",
            snapshot_sha256=SHA_A,
            cutoff_date="2025-01-01",
            accessible_flag=True,
            expected_record_count=10,
            accessible_record_count=8,
            exclusion_reason="2_of_10_shards_restricted",
            corpus_records=(
                abo.CorpusRecord(
                    record_id="pt_1",
                    question="What is the primary function of ZmCCT in maize?",
                    answer="Photoperiod sensitivity",
                ),
            ),
        ),
        abo.StageCorpusManifest(
            stage="sft",
            snapshot_id="sft-2025",
            snapshot_sha256=SHA_B,
            cutoff_date="2025-01-15",
            accessible_flag=True,
            corpus_records=(
                abo.CorpusRecord(
                    record_id="sft_para",
                    question="Which soybean gene controls determinate stem growth habit in soy?",
                    answer="Dt1",
                ),
            ),
        ),
        abo.StageCorpusManifest(
            stage="retrieval",
            snapshot_id="ret-2025",
            snapshot_sha256=SHA_C,
            cutoff_date="2025-02-01",
            accessible_flag=True,
            corpus_records=(),
        ),
    )

    report = abo.audit_benchmark_overlap(items, manifests, similarity_threshold=0.65)
    sens = {row.scope: row for row in report.sensitivity_summaries}

    # Pretraining: i1 confirmed overlap (score=1.0); clean = {i2, i3, i4} (mean 1/3)
    assert sens["pretraining"].accessible_coverage_rate == pytest.approx(0.8)
    assert sens["pretraining"].missing_scope == "2_of_10_shards_restricted"
    assert sens["pretraining"].confirmed_overlap_items_count == 1
    assert sens["pretraining"].clean_items_count == 3
    assert sens["pretraining"].full_mean_score == pytest.approx(0.5)
    assert sens["pretraining"].clean_mean_score == pytest.approx(1 / 3)
    assert sens["pretraining"].score_delta_clean_minus_full == pytest.approx((1 / 3) - 0.5)

    # SFT: i2 unadjudicated suspect (score=1.0); clean = {i1, i3, i4} (mean 1/3)
    assert sens["sft"].confirmed_overlap_items_count == 0
    assert sens["sft"].unadjudicated_suspect_items_count == 1
    assert sens["sft"].flagged_suspect_items_count == 1
    assert sens["sft"].clean_items_count == 3

    # Retrieval: 0 overlap, 0 suspect -> all 4 clean
    assert sens["retrieval"].confirmed_overlap_items_count == 0
    assert sens["retrieval"].clean_items_count == 4
    assert sens["retrieval"].clean_mean_score == pytest.approx(0.5)

    # Overall accessible: excludes both i1 (pretraining confirmed) and i2 (sft unadjudicated) -> {i3, i4}
    assert sens["overall_accessible"].confirmed_overlap_items_count == 1
    assert sens["overall_accessible"].unadjudicated_suspect_items_count == 1
    assert sens["overall_accessible"].clean_items_count == 2
    assert sens["overall_accessible"].clean_retention_rate == pytest.approx(0.5)
    assert sens["overall_accessible"].clean_mean_score == pytest.approx(0.0)


def test_raw_corpus_text_never_published_and_cli_deterministic(tmp_path):
    sentinel_corpus = "SECRET_RAW_CORPUS_SENTINEL_99421"
    sentinel_question = "Which rice gene controls drought tolerance via SECRET_RAW_CORPUS_SENTINEL_99421?"
    items_path = tmp_path / "benchmark_items.json"
    items_path.write_text(
        json.dumps(
            [
                {
                    "item_id": "item_b",
                    "benchmark_version": "v3",
                    "question": sentinel_question,
                    "answer": "SNAC1",
                    "source_document": f"Doc containing {sentinel_corpus}",
                    "score": 1.0,
                },
                {
                    "item_id": "item_a",
                    "benchmark_version": "v3",
                    "question": "Which maize locus regulates tassel branching?",
                    "answer": "ra1",
                    "score": 0.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    pretrain_corpus_path = tmp_path / "pretrain_corpus.jsonl"
    pretrain_corpus_path.write_text(
        json.dumps(
            {
                "record_id": "pt_rec_1",
                "question": sentinel_question,
                "answer": "SNAC1",
                "source_document": f"Doc containing {sentinel_corpus}",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Retrieval stage uses precomputed SHA-256 hashes without raw corpus text
    maize_norm = abo.normalize_text("Which maize locus regulates tassel branching?")
    maize_norm_sha = hashlib.sha256(maize_norm.encode("utf-8")).hexdigest()
    retrieval_corpus_path = tmp_path / "retrieval_hashes.json"
    retrieval_corpus_path.write_text(
        json.dumps(
            [
                {
                    "record_id": "ret_hash_1",
                    "question_norm_sha256": maize_norm_sha,
                }
            ]
        ),
        encoding="utf-8",
    )

    manifests_path = tmp_path / "stage_manifests.json"
    manifests_path.write_text(
        json.dumps(
            [
                {
                    "stage": "pretraining",
                    "snapshot_id": "pt-snap",
                    "snapshot_sha256": SHA_A,
                    "cutoff_date": "2025-01-01",
                    "accessible_flag": True,
                    "corpus_path": "pretrain_corpus.jsonl",
                },
                {
                    "stage": "sft",
                    "snapshot_id": "sft-snap",
                    "snapshot_sha256": "",
                    "cutoff_date": "2025-01-15",
                    "accessible_flag": False,
                    "exclusion_reason": "sft_snapshot_not_released",
                },
                {
                    "stage": "retrieval",
                    "snapshot_id": "ret-snap",
                    "snapshot_sha256": SHA_C,
                    "cutoff_date": "2025-02-01",
                    "accessible_flag": True,
                    "corpus_path": "retrieval_hashes.json",
                },
            ]
        ),
        encoding="utf-8",
    )

    out_1 = tmp_path / "run_1"
    out_2 = tmp_path / "run_2"
    script_path = audit_common.REPO_ROOT / "scripts" / "audit_benchmark_overlap.py"
    for out_dir in (out_1, out_2):
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--benchmark-items",
                str(items_path),
                "--stage-manifests",
                str(manifests_path),
                "--output-dir",
                str(out_dir),
            ],
            cwd=audit_common.REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr

    for name in (
        "stage_overlap_summary.tsv",
        "item_overlap_detail.tsv",
        "sensitivity_summary.tsv",
        "benchmark-overlap-provenance.json",
    ):
        bytes_1 = (out_1 / name).read_bytes()
        bytes_2 = (out_2 / name).read_bytes()
        assert bytes_1 == bytes_2
        text_1 = bytes_1.decode("utf-8")
        assert sentinel_corpus not in text_1
        assert "tassel branching" not in text_1
        assert str(tmp_path) not in text_1

    # Verify hash-only match worked for retrieval item_a
    details = _read_tsv(out_1 / "item_overlap_detail.tsv")
    ret_item_a = next(
        r for r in details if r["stage"] == "retrieval" and r["item_id"] == "item_a" and r["field"] == "question"
    )
    assert ret_item_a["normalized_match"] == "True"
    assert ret_item_a["confirmed_overlap"] == "True"
    assert ret_item_a["matched_record_id"] == "ret_hash_1"

    # Order invariance: shuffle item order and verify byte-identical outputs
    items_shuffled_path = tmp_path / "benchmark_items_shuffled.json"
    items_payload = json.loads(items_path.read_text(encoding="utf-8"))
    items_shuffled_path.write_text(json.dumps(list(reversed(items_payload))), encoding="utf-8")
    out_3 = tmp_path / "run_3"
    proc_3 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--benchmark-items",
            str(items_shuffled_path),
            "--stage-manifests",
            str(manifests_path),
            "--output-dir",
            str(out_3),
        ],
        cwd=audit_common.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_3.returncode == 0, proc_3.stderr
    for name in ("stage_overlap_summary.tsv", "item_overlap_detail.tsv", "sensitivity_summary.tsv"):
        assert (out_1 / name).read_bytes() == (out_3 / name).read_bytes()


def test_validation_and_output_isolation_guards(tmp_path):
    items = (
        abo.BenchmarkItem(item_id="1", benchmark_version="v1", question="Q1?", answer="A1"),
    )
    with pytest.raises(ValueError):
        abo.audit_benchmark_overlap(
            (
                abo.BenchmarkItem(item_id="1", benchmark_version="v1", question="Q1?"),
                abo.BenchmarkItem(item_id="1", benchmark_version="v1", question="Q2?"),
            ),
            (),
        )
    with pytest.raises(ValueError):
        abo.StageCorpusManifest(stage="invalid_stage")
    with pytest.raises(ValueError):
        abo.audit_benchmark_overlap(items, (), similarity_threshold=1.5)
    with pytest.raises(ValueError):
        abo.audit_benchmark_overlap(items, (), similarity_threshold=0.0)

    report = abo.audit_benchmark_overlap(items, ())
    # Rejects in-repo path outside local_exports/benchmark-overlap/<run>
    with pytest.raises(ValueError):
        abo.write_audit_outputs(
            report,
            audit_common.REPO_ROOT / "Supplementary Fig. 1" / "bad_out",
            source_sha256={"items": SHA_A},
        )
    # Rejects non-empty existing directory
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        abo.write_audit_outputs(report, nonempty, source_sha256={"items": SHA_A})
