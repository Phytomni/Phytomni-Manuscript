"""Offline unit and CLI tests for snapshot-based candidate selection replay."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common
from scripts import replay_candidate_selection as rcs


REPO_ROOT = audit_common.REPO_ROOT


def _make_full_rows(
    specs: list[tuple[int, str, int, float, str]],
    *,
    scope_flag: str = rcs.SCOPE_FULL_SNAPSHOT,
    digest: str | None = None,
) -> tuple[rcs.CandidateSnapshotRow, ...]:
    draft = [
        rcs.CandidateSnapshotRow(
            source_row_index=idx,
            entity_id=entity_id,
            initial_rank=rank,
            score=score,
            network_evidence=evidence,
            snapshot_sha256="",
            scope_flag=scope_flag,
        )
        for idx, entity_id, rank, score, evidence in specs
    ]
    resolved_digest = digest if digest is not None else rcs.compute_candidate_table_sha256(draft)
    return tuple(
        rcs.CandidateSnapshotRow(
            source_row_index=row.source_row_index,
            entity_id=row.entity_id,
            initial_rank=row.initial_rank,
            score=row.score,
            network_evidence=row.network_evidence,
            snapshot_sha256=resolved_digest,
            scope_flag=row.scope_flag,
        )
        for row in draft
    )


def test_python_dash_s_help_and_stdlib_only_schema(tmp_path):
    help_proc = subprocess.run(
        [sys.executable, "-S", str(REPO_ROOT / "scripts" / "replay_candidate_selection.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--snapshot" in help_proc.stdout
    assert "--events" in help_proc.stdout
    assert "--manual-additions" in help_proc.stdout
    assert "--output-dir" in help_proc.stdout

    stdlib_check = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys; "
                "import scripts.replay_candidate_selection as m; "
                "assert 'pandas' not in sys.modules; "
                "row = m.CandidateSnapshotRow(0, 'Os01g0100100', 1, 0.9, 'coexp', 'a'*64, 'full_snapshot'); "
                "snap = m.CandidateSnapshot('s1', 'full_snapshot', (row,), snapshot_sha256='a'*64); "
                "res = m.replay_candidate_selection(snap); "
                "assert res.replay_status == 'verified'; "
                "assert 'pandas' not in sys.modules"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert stdlib_check.returncode == 0, stdlib_check.stderr


def test_full_deterministic_replay_and_cli_outputs(tmp_path):
    rows = _make_full_rows(
        [
            (0, "Os01g0100100", 1, 0.95, "coexpression+ppi"),
            (1, "Os02g0200200", 2, 0.88, "weak_coexpression"),
            (2, "Os03g0300300", 3, 0.81, "literature+ppi"),
            (3, "Os04g0400400", 4, 0.76, "ortholog_support"),
            (4, "Os05g0500500", 5, 0.65, "pathway_link"),
        ]
    )
    table_digest = rows[0].snapshot_sha256

    snapshot_path = tmp_path / "snapshot.tsv"
    pd.DataFrame(
        [
            {
                "source_row_index": r.source_row_index,
                "entity_id": r.entity_id,
                "initial_rank": r.initial_rank,
                "score": r.score,
                "network_evidence": r.network_evidence,
                "snapshot_sha256": r.snapshot_sha256,
                "scope_flag": r.scope_flag,
            }
            for r in rows
        ]
    ).to_csv(snapshot_path, sep="\t", index=False)

    events_path = tmp_path / "events.tsv"
    pd.DataFrame(
        [
            {
                "step_seq": 1,
                "entity_id": "Os02g0200200",
                "action": "exclude",
                "reason": "below_expression_threshold",
                "stage": "filter",
                "new_rank": "",
                "new_score": "",
                "expected_remaining_count": 4,
            },
            {
                "step_seq": 1,
                "entity_id": "Os05g0500500",
                "action": "keep",
                "reason": "passes_expression_threshold",
                "stage": "filter",
                "new_rank": "",
                "new_score": "",
                "expected_remaining_count": 4,
            },
            {
                "step_seq": 2,
                "entity_id": "Os04g0400400",
                "action": "rerank",
                "reason": "strong_network_hub",
                "stage": "rerank",
                "new_rank": 1,
                "new_score": 0.99,
                "expected_remaining_count": 4,
            },
            {
                "step_seq": 2,
                "entity_id": "Os99g9999999",
                "action": "exclude",
                "reason": "absent_from_snapshot",
                "stage": "rerank",
                "new_rank": "",
                "new_score": "",
                "expected_remaining_count": 4,
            },
        ]
    ).to_csv(events_path, sep="\t", index=False)

    manual_path = tmp_path / "manual_additions.tsv"
    pd.DataFrame(
        [
            {
                "entity_id": "Os06g0600600",
                "reason": "domain_curator_addition",
                "step_seq": "",
                "target_rank": "",
                "score": 0.70,
                "network_evidence": "curated_pathway",
                "source_ref": "curation_log_1",
            },
            {
                "entity_id": "Os02g0200200",
                "reason": "manual_reinstatement_after_review",
                "step_seq": "",
                "target_rank": "",
                "score": 0.72,
                "network_evidence": "updated_evidence",
                "source_ref": "curation_log_2",
            },
        ]
    ).to_csv(manual_path, sep="\t", index=False)

    gene_cat_path = tmp_path / "gene_categories.tsv"
    pd.DataFrame(
        [
            {"Species": "Oryza sativa", "Gene": "Os01g0100100", "StudyStatus": "well_studied"},
            {"Species": "Oryza sativa", "Gene": "Os04g0400400", "StudyStatus": "uncharacterized"},
        ]
    ).to_csv(gene_cat_path, sep="\t", index=False)

    output_dir = tmp_path / "isolated_out" / "run_01"
    exit_code = rcs.main(
        [
            "--snapshot",
            str(snapshot_path),
            "--events",
            str(events_path),
            "--manual-additions",
            str(manual_path),
            "--output-dir",
            str(output_dir),
            "--mode",
            "fresh_reproduction",
            "--snapshot-id",
            "rice-pilot",
            "--expected-snapshot-sha256",
            table_digest,
            "--expected-pre-truncation-total",
            "5",
            "--expected-stage",
            "filter",
            "--expected-stage",
            "rerank",
            "--gene-categories",
            str(gene_cat_path),
        ]
    )
    assert exit_code == 0

    summary_df = pd.read_csv(output_dir / "selection_summary.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert len(summary_df) == 1
    srow = summary_df.iloc[0]
    assert srow["mode"] == "fresh_reproduction"
    assert srow["replay_status"] == "verified"
    assert srow["pre_truncation_denominator"] == "5"
    assert srow["snapshot_retained_count"] == "5"
    assert srow["manual_additions_count"] == "2"
    assert srow["final_selected_count"] == "6"
    assert float(srow["full_selection_rate"]) == pytest.approx(1.0)
    assert srow["unmatched_count"] == "1"
    assert srow["anomaly_count"] == "0"

    transitions_df = pd.read_csv(
        output_dir / "rank_transitions.tsv", sep="\t", dtype=str, keep_default_na=False
    ).set_index("entity_id")
    assert transitions_df.loc["Os04g0400400", "initial_rank"] == "4"
    assert transitions_df.loc["Os04g0400400", "final_rank"] == "1"
    assert transitions_df.loc["Os04g0400400", "rank_delta"] == "-3"
    assert transitions_df.loc["Os04g0400400", "species"] == "Oryza sativa"
    assert transitions_df.loc["Os04g0400400", "study_status"] == "uncharacterized"
    assert transitions_df.loc["Os01g0100100", "final_rank"] == "2"
    assert transitions_df.loc["Os01g0100100", "rank_delta"] == "1"
    assert transitions_df.loc["Os06g0600600", "origin"] == "manual_addition"
    assert transitions_df.loc["Os06g0600600", "initial_rank"] == ""
    assert transitions_df.loc["Os06g0600600", "final_rank"] == "6"
    assert transitions_df.loc["Os02g0200200", "origin"] == "snapshot_manually_reinstated"
    assert "manual_reinstate" in transitions_df.loc["Os02g0200200", "decision_rationale"]

    unmatched_df = pd.read_csv(output_dir / "unmatched_records.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert list(unmatched_df["entity_id"]) == ["Os99g9999999"]
    assert list(unmatched_df["status"]) == ["unmatched"]

    prov = json.loads((output_dir / "candidate_selection-provenance.json").read_text(encoding="utf-8"))
    assert prov["mode"] == "fresh_reproduction"
    assert prov["replay_status"] == "verified"
    assert prov["denominators"]["pre_truncation_denominator"] == 5
    assert prov["denominators"]["full_selection_rate_computable"] is True
    assert str(tmp_path) not in json.dumps(prov)


def test_shuffled_step_seq_invariance(tmp_path):
    rows = _make_full_rows(
        [
            (0, "G1", 1, 0.90, "ev1"),
            (1, "G2", 2, 0.85, "ev2"),
            (2, "G3", 3, 0.80, "ev3"),
            (3, "G4", 4, 0.75, "ev4"),
            (4, "G5", 5, 0.70, "ev5"),
        ]
    )
    events = [
        rcs.FilterEvent(1, "G2", "exclude", "filter_1", stage="filter", expected_remaining_count=4),
        rcs.FilterEvent(1, "G3", "keep", "pass_1", stage="filter", expected_remaining_count=4),
        rcs.FilterEvent(2, "G5", "rerank", "boost_network", stage="rerank", new_rank=1, expected_remaining_count=3),
        rcs.FilterEvent(2, "G4", "exclude", "filter_2", stage="rerank", expected_remaining_count=3),
        rcs.FilterEvent(3, "G1", "keep", "final_pass", stage="final", expected_remaining_count=3),
    ]
    additions = [
        rcs.ManualAddition("G_EXT_1", "curator_a", target_rank=2, score=0.88),
        rcs.ManualAddition("G_EXT_2", "curator_b", score=0.60),
    ]

    baseline_snap = rcs.CandidateSnapshot(
        snapshot_id="invariance",
        scope_flag="full_snapshot",
        candidates=rows,
        filter_events=tuple(events),
        manual_additions=tuple(additions),
        snapshot_sha256=rows[0].snapshot_sha256,
        pre_truncation_total=5,
        expected_stages=("filter", "rerank", "final"),
    )
    baseline_res = rcs.replay_candidate_selection(baseline_snap)
    baseline_dir = tmp_path / "out_base"
    rcs.write_replay_outputs(baseline_res, output_dir=baseline_dir)

    rng = random.Random(20261217)
    for trial in range(5):
        shuffled_rows = list(rows)
        shuffled_events = list(events)
        shuffled_adds = list(additions)
        rng.shuffle(shuffled_rows)
        rng.shuffle(shuffled_events)
        rng.shuffle(shuffled_adds)

        perm_snap = rcs.CandidateSnapshot(
            snapshot_id="invariance",
            scope_flag="full_snapshot",
            candidates=tuple(shuffled_rows),
            filter_events=tuple(shuffled_events),
            manual_additions=tuple(shuffled_adds),
            snapshot_sha256=rows[0].snapshot_sha256,
            pre_truncation_total=5,
            expected_stages=("filter", "rerank", "final"),
        )
        perm_res = rcs.replay_candidate_selection(perm_snap)
        assert perm_res.summary == baseline_res.summary
        assert perm_res.rank_transitions == baseline_res.rank_transitions
        assert perm_res.added_items == baseline_res.added_items
        assert perm_res.eliminated_items == baseline_res.eliminated_items
        assert perm_res.step_counts == baseline_res.step_counts

        perm_dir = tmp_path / f"out_perm_{trial}"
        rcs.write_replay_outputs(perm_res, output_dir=perm_dir)
        for name in (
            "selection_summary.tsv",
            "rank_transitions.tsv",
            "added_items.tsv",
            "eliminated_items.tsv",
            "step_counts.tsv",
            "candidate_selection-provenance.json",
        ):
            assert (perm_dir / name).read_bytes() == (baseline_dir / name).read_bytes()


def test_manual_additions_visibility():
    rows = _make_full_rows(
        [
            (0, "G1", 1, 0.90, "ev1"),
            (1, "G2", 2, 0.80, "ev2"),
            (2, "G3", 3, 0.70, "ev3"),
        ]
    )
    snap = rcs.CandidateSnapshot(
        snapshot_id="manual-vis",
        scope_flag="full_snapshot",
        candidates=rows,
        filter_events=(
            rcs.FilterEvent(1, "G2", "exclude", "low_expression", stage="filter"),
        ),
        manual_additions=(
            rcs.ManualAddition("G_NEW", "expert_override", score=0.95, network_evidence="curated"),
            rcs.ManualAddition("G2", "rescued_by_evidence", score=0.82),
        ),
        snapshot_sha256=rows[0].snapshot_sha256,
        pre_truncation_total=3,
    )
    res = rcs.replay_candidate_selection(snap)
    assert res.replay_status == "verified"
    assert res.summary["pre_truncation_denominator"] == 3
    assert res.summary["snapshot_retained_count"] == 3
    assert res.summary["manual_additions_count"] == 2
    assert res.summary["final_selected_count"] == 4

    added_by_id = {row["entity_id"]: row for row in res.added_items}
    assert set(added_by_id) == {"G_NEW", "G2"}
    assert added_by_id["G_NEW"]["addition_type"] == "new_manual_addition"
    assert added_by_id["G2"]["addition_type"] == "reinstated_excluded"

    elim_by_id = {row["entity_id"]: row for row in res.eliminated_items}
    assert elim_by_id["G2"]["reinstated_by_manual_addition"] is True

    trans_by_id = {row["entity_id"]: row for row in res.rank_transitions}
    assert trans_by_id["G_NEW"]["initial_rank"] is None
    assert trans_by_id["G_NEW"]["rank_delta"] is None
    assert trans_by_id["G_NEW"]["final_state"] == "manually_added"
    assert "expert_override" in trans_by_id["G_NEW"]["decision_rationale"]


def test_partial_snapshot_cannot_infer_full_rank(tmp_path):
    # Case 1: truncated_only with missing initial_rank must never back-fill 1..k or compute full rate
    trunc_rows = (
        rcs.CandidateSnapshotRow(0, "G10", None, 0.91, "ev", "a" * 64, "truncated_only"),
        rcs.CandidateSnapshotRow(1, "G25", None, 0.84, "ev", "a" * 64, "truncated_only"),
    )
    trunc_snap = rcs.CandidateSnapshot(
        snapshot_id="trunc-none",
        scope_flag="truncated_only",
        candidates=trunc_rows,
        filter_events=(rcs.FilterEvent(1, "G10", "keep", "retained"),),
        manual_additions=(rcs.ManualAddition("G_MAN", "manual_note"),),
        snapshot_sha256="a" * 64,
    )
    res_none = rcs.replay_candidate_selection(trunc_snap, mode="fresh_reproduction")
    assert res_none.replay_status == "unverified"
    assert res_none.mode == "unverified_historical"
    assert res_none.summary["pre_truncation_denominator"] is None
    assert res_none.summary["full_selection_rate"] is None
    for row in res_none.rank_transitions:
        assert row["initial_rank"] is None
        assert row["final_rank"] is None
        assert row["rank_delta"] is None
    anomaly_types = {a["anomaly_type"] for a in res_none.anomalies}
    assert {"truncated_snapshot", "missing_pre_truncation_denominator", "mode_downgraded_unverified"} <= anomaly_types

    out_dir = tmp_path / "trunc_out"
    rcs.write_replay_outputs(res_none, output_dir=out_dir)
    sum_df = pd.read_csv(out_dir / "selection_summary.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert sum_df.loc[0, "pre_truncation_denominator"] == ""
    assert sum_df.loc[0, "full_selection_rate"] == ""
    trans_df = pd.read_csv(out_dir / "rank_transitions.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert (trans_df["initial_rank"] == "").all()
    assert (trans_df["final_rank"] == "").all()

    # Case 2: truncated_only with sparse initial ranks preserves sparse ranks and refuses final_rank
    sparse_rows = (
        rcs.CandidateSnapshotRow(0, "G2", 2, 0.89, "ev", "b" * 64, "truncated_only"),
        rcs.CandidateSnapshotRow(1, "G7", 7, 0.61, "ev", "b" * 64, "truncated_only"),
    )
    sparse_snap = rcs.CandidateSnapshot(
        snapshot_id="trunc-sparse",
        scope_flag="truncated_only",
        candidates=sparse_rows,
        filter_events=(rcs.FilterEvent(1, "G2", "keep", "retained"),),
        snapshot_sha256="b" * 64,
    )
    res_sparse = rcs.replay_candidate_selection(sparse_snap)
    assert res_sparse.replay_status == "unverified"
    assert res_sparse.summary["full_selection_rate"] is None
    by_id = {r["entity_id"]: r for r in res_sparse.rank_transitions}
    assert by_id["G2"]["initial_rank"] == 2
    assert by_id["G7"]["initial_rank"] == 7
    assert by_id["G2"]["final_rank"] is None
    assert by_id["G2"]["rank_delta"] is None

    # Case 3: mislabeled full_snapshot with non-contiguous initial ranks [1, 3] is rejected
    mislabeled_rows = _make_full_rows(
        [(0, "G1", 1, 0.9, "ev"), (1, "G3", 3, 0.7, "ev")]
    )
    mislabeled_snap = rcs.CandidateSnapshot(
        snapshot_id="mislabeled-partial",
        scope_flag="full_snapshot",
        candidates=mislabeled_rows,
        filter_events=(rcs.FilterEvent(1, "G1", "keep", "ok"),),
        snapshot_sha256=mislabeled_rows[0].snapshot_sha256,
    )
    res_mis = rcs.replay_candidate_selection(mislabeled_snap)
    assert res_mis.replay_status == "unverified"
    assert res_mis.summary["full_selection_rate"] is None
    assert "non_contiguous_initial_ranks" in {a["anomaly_type"] for a in res_mis.anomalies}


def test_digest_conflict_and_missing_stage_anomalies():
    # 1. Row-level snapshot_sha256 conflict
    conflict_rows = (
        rcs.CandidateSnapshotRow(0, "G1", 1, 0.9, "ev", "a" * 64, "full_snapshot"),
        rcs.CandidateSnapshotRow(1, "G2", 2, 0.8, "ev", "b" * 64, "full_snapshot"),
    )
    res_conflict = rcs.replay_candidate_selection(
        rcs.CandidateSnapshot(
            snapshot_id="conflict",
            scope_flag="full_snapshot",
            candidates=conflict_rows,
            filter_events=(rcs.FilterEvent(1, "G1", "keep", "ok", stage="filter"),),
        )
    )
    assert res_conflict.replay_status == "unverified"
    assert res_conflict.summary["full_selection_rate"] is None
    assert "snapshot_digest_conflict" in {a["anomaly_type"] for a in res_conflict.anomalies}

    # 2. Expected snapshot digest mismatch & content digest mismatch
    clean_rows = _make_full_rows(
        [(0, "G1", 1, 0.9, "ev"), (1, "G2", 2, 0.8, "ev")]
    )
    res_mismatch = rcs.replay_candidate_selection(
        rcs.CandidateSnapshot(
            snapshot_id="mismatch",
            scope_flag="full_snapshot",
            candidates=clean_rows,
            filter_events=(rcs.FilterEvent(1, "G1", "keep", "ok", stage="filter"),),
            snapshot_sha256="f" * 64,
        ),
        expected_content_sha256="e" * 64,
    )
    assert res_mismatch.replay_status == "unverified"
    mismatch_types = {a["anomaly_type"] for a in res_mismatch.anomalies}
    assert {"snapshot_digest_mismatch", "content_digest_mismatch"} <= mismatch_types

    # 3. Missing stage, step_seq gap, and step-to-step count mismatch
    res_missing_stage = rcs.replay_candidate_selection(
        rcs.CandidateSnapshot(
            snapshot_id="missing-stage",
            scope_flag="full_snapshot",
            candidates=clean_rows,
            filter_events=(
                rcs.FilterEvent(1, "G2", "exclude", "drop", stage="filter", expected_remaining_count=2),
                rcs.FilterEvent(3, "G1", "keep", "stay", stage="final"),
            ),
            snapshot_sha256=clean_rows[0].snapshot_sha256,
            expected_stages=("filter", "rerank", "final"),
        )
    )
    assert res_missing_stage.replay_status == "unverified"
    stage_anomalies = {a["anomaly_type"] for a in res_missing_stage.anomalies}
    assert {"missing_stage", "step_count_mismatch"} <= stage_anomalies


def test_validation_rejects_duplicates_and_non_isolated_outputs(tmp_path):
    dup_row_1 = rcs.CandidateSnapshotRow(0, "G1", 1, 0.9, "ev", "a" * 64, "full_snapshot")
    dup_row_2 = rcs.CandidateSnapshotRow(0, "G2", 2, 0.8, "ev", "a" * 64, "full_snapshot")
    with pytest.raises(ValueError, match="Duplicate source_row_index"):
        rcs.validate_candidate_snapshot(
            rcs.CandidateSnapshot("dup-idx", "full_snapshot", (dup_row_1, dup_row_2))
        )

    with pytest.raises(ValueError, match="scope_flag"):
        rcs.CandidateSnapshotRow(0, "G1", 1, 0.9, "ev", "a" * 64, "bad_scope")
    with pytest.raises(ValueError, match="action"):
        rcs.FilterEvent(1, "G1", "delete", "bad_action")
    with pytest.raises(ValueError, match="finite"):
        rcs.CandidateSnapshotRow(0, "G1", 1, float("nan"), "ev", "a" * 64, "full_snapshot")

    valid_rows = _make_full_rows([(0, "G1", 1, 0.9, "ev")])
    res = rcs.replay_candidate_selection(
        rcs.CandidateSnapshot(
            "iso", "full_snapshot", valid_rows, snapshot_sha256=valid_rows[0].snapshot_sha256
        )
    )
    non_empty_dir = tmp_path / "already_used"
    non_empty_dir.mkdir()
    (non_empty_dir / "existing.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        rcs.write_replay_outputs(res, output_dir=non_empty_dir)

    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    with pytest.raises(ValueError, match="local_exports/candidate-selection"):
        rcs.write_replay_outputs(
            res, output_dir=fake_repo / "bad_out", repo_root=fake_repo
        )
    valid_in_repo = fake_repo / "local_exports" / "candidate-selection" / "run-01"
    written = rcs.write_replay_outputs(res, output_dir=valid_in_repo, repo_root=fake_repo)
    assert written["selection_summary.tsv"].is_file()
