"""Offline tests for contract-based candidate selection replay."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest

from scripts import audit_common
from scripts import candidate_snapshot_contract as csc
from scripts import candidate_snapshot_tsv as cst
from scripts import replay_candidate_selection as rcs

REPO_ROOT = audit_common.REPO_ROOT
SCRIPT = REPO_ROOT / "scripts" / "replay_candidate_selection.py"
PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "candidate-snapshot"
    / "v1"
)
OUTPUT_TABLES = (
    "selection_summary.tsv",
    "rank_transitions.tsv",
    "added_items.tsv",
    "eliminated_items.tsv",
    "step_counts.tsv",
)


def _fixture(name: str) -> dict[str, Any]:
    path = PACK / "fixtures" / "valid" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_path(name: str) -> Path:
    return PACK / "fixtures" / "valid" / f"{name}.json"


def _seal(doc: dict[str, Any]) -> dict[str, Any]:
    digest = csc.compute_candidate_snapshot_sha256(doc)
    doc["snapshot_sha256"] = digest
    doc["snapshot_id"] = digest[:16]
    return doc


def _row(
    idx: int,
    entity: str,
    rank: int | None,
    *,
    raw_id: str | None = None,
    tie_group: str | None = None,
) -> dict[str, Any]:
    return {
        "source_row_index": idx,
        "entity_id": entity,
        "raw_id": raw_id or entity,
        "initial_rank": rank,
        "score": 0.5,
        "network_evidence": None,
        "tie_group": tie_group,
    }


def _event(
    step: int,
    action: str,
    entity: str,
    idx: int | None,
    *,
    stage: str = "review",
    new_rank: int | None = None,
) -> dict[str, Any]:
    return {
        "step_seq": step,
        "stage": stage,
        "source_row_index": idx,
        "entity_id": entity,
        "action": action,
        "reason": None,
        "new_rank": new_rank,
        "new_score": None,
    }


def _s26_doc() -> dict[str, Any]:
    """Alias duplicate in a tie, manual insert, then that insert excluded."""
    doc = {
        "schema_version": 1,
        "snapshot_id": "0" * 16,
        "scope_flag": "full_snapshot",
        "pre_truncation_total": 4,
        "data_version": "synthetic",
        "source_file_sha256": None,
        "source_ref": "synthetic-s26",
        "missing_scope_note": None,
        "alias_dedup_map": {"G2-syn": "G2"},
        "candidates": [
            _row(0, "G1", 1),
            _row(1, "G2", 2, tie_group="t1"),
            _row(2, "G2", 2, raw_id="G2-syn", tie_group="t1"),
            _row(3, "G3", 3),
        ],
        "filter_events": [
            _event(1, "deduplicate_alias", "G2", 2, stage="alias_dedup"),
            _event(3, "exclude", "GM", None),
            _event(4, "rerank", "G3", 3, new_rank=1),
        ],
        "manual_additions": [
            {
                "entity_id": "GM",
                "reason": "curator proposal",
                "source_ref": "curator-note-2",
                "added_ts": "2026-12-18T00:00:00.000Z",
                "step_seq": 2,
                "target_rank": 1,
                "score": None,
                "network_evidence": None,
            }
        ],
        "top20_gene_ids": ["G3", "G1", "G2"],
        "snapshot_sha256": "0" * 64,
    }
    return _seal(doc)


def _by_key(rows: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    return {(r["origin"], r["source_row_index"], r["entity_id"]): r for r in rows}


def test_s26_alias_tie_manual_insert_then_exclude() -> None:
    result = rcs.replay_candidate_selection(_s26_doc())
    rows = _by_key(result.rank_transitions)

    alias = rows[("snapshot", 2, "G2")]
    assert alias["final_state"] == "alias_deduplicated"
    assert (alias["removal_step"], alias["dispatch_position"]) == (1, None)
    assert alias["raw_id"] == "G2-syn"
    assert alias["tie_group"] == "t1"

    survivor = rows[("snapshot", 1, "G2")]
    assert survivor["final_state"] == "selected"
    assert survivor["tie_group"] == "t1"
    assert (survivor["dispatch_position"], survivor["position_delta"]) == (3, 1)

    manual = rows[("manual_addition", None, "GM")]
    assert manual["final_state"] == "excluded"
    assert manual["initial_rank"] is None
    assert manual["initial_order"] is None
    assert (manual["removal_step"], manual["dispatch_position"]) == (3, None)

    moved = rows[("snapshot", 3, "G3")]
    assert (moved["dispatch_position"], moved["position_delta"]) == (1, -3)
    assert (moved["initial_rank"], moved["initial_order"]) == (3, 4)
    assert rows[("snapshot", 0, "G1")]["position_delta"] == 1

    summary = result.summary
    assert summary["replay_status"] == "matched"
    assert summary["evidence_status"] == "unverified"
    assert summary["history_eligible"] is False
    assert summary["pre_truncation_denominator"] == 4
    assert summary["distinct_candidate_entities"] == 3
    assert summary["alias_deduplicated_count"] == 1
    assert summary["excluded_count"] == 1
    assert summary["manual_additions_count"] == 1
    assert summary["snapshot_rows_dispatched"] == 3
    assert summary["manual_items_dispatched"] == 0
    assert summary["final_selected_count"] == 3
    assert summary["full_selection_rate"] == pytest.approx(0.75)

    assert [r["step_seq"] for r in result.step_counts] == [1, 2, 3, 4]
    assert [r["active_after"] for r in result.step_counts] == [3, 4, 3, 3]
    assert [r["removal_step"] for r in result.eliminated_items] == [1, 3]
    assert result.added_items[0]["final_state"] == "excluded"


def test_full_fixture_projection() -> None:
    result = rcs.replay_candidate_selection(_fixture("full_snapshot"))
    rows = _by_key(result.rank_transitions)
    assert len(result.rank_transitions) == 23
    assert rows[("manual_addition", None, "Os09g0999999")]["dispatch_position"] == 3
    third = rows[("snapshot", 2, "Os01g0000003")]
    assert (third["dispatch_position"], third["position_delta"]) == (4, 1)
    assert rows[("snapshot", 4, "Os01g0000002")]["final_state"] == (
        "alias_deduplicated"
    )
    assert rows[("snapshot", 20, "Os01g0000021")]["final_state"] == "excluded"
    summary = result.summary
    assert summary["snapshot_rows_dispatched"] == 19
    assert summary["manual_items_dispatched"] == 1
    assert summary["final_selected_count"] == 20
    assert summary["full_selection_rate"] == pytest.approx(19 / 22)


def test_s7_truncated_snapshot_blocks_rate_and_position_delta() -> None:
    doc = _fixture("truncated_only")
    doc["filter_events"].append(
        _event(21, "keep", "Os02g0000001", 0, stage="review")
    )
    doc["manual_additions"].append(
        {
            "entity_id": "Os09g0888888",
            "reason": "curator proposal",
            "source_ref": "curator-note-3",
            "added_ts": "2026-12-18T00:00:00.000Z",
            "step_seq": 22,
            "target_rank": None,
            "score": None,
            "network_evidence": None,
        }
    )
    doc["filter_events"].append(
        _event(23, "exclude", "Os02g0000020", 19, stage="top20_cutoff")
    )
    doc["top20_gene_ids"] = doc["top20_gene_ids"][:19] + ["Os09g0888888"]
    _seal(doc)

    result = rcs.replay_candidate_selection(doc)
    summary = result.summary
    assert summary["replay_status"] == "matched"
    assert summary["scope_flag"] == "truncated_only"
    assert summary["history_eligible"] is False
    assert summary["pre_truncation_denominator"] is None
    assert summary["full_selection_rate"] is None
    for row in result.rank_transitions:
        assert row["position_delta"] is None
        assert row["evidence_status"] == "unverified"
    manual = _by_key(result.rank_transitions)[
        ("manual_addition", None, "Os09g0888888")
    ]
    assert manual["initial_rank"] is None
    assert manual["dispatch_position"] == 20


def test_empty_full_snapshot_has_no_rate() -> None:
    doc = _s26_doc()
    doc.update(
        candidates=[],
        filter_events=[],
        manual_additions=[],
        alias_dedup_map={},
        pre_truncation_total=0,
        top20_gene_ids=[],
    )
    _seal(doc)
    summary = rcs.replay_candidate_selection(doc).summary
    assert summary["final_selected_count"] == 0
    assert summary["full_selection_rate"] is None


def test_reinstating_existing_entity_is_rejected() -> None:
    doc = _s26_doc()
    doc["manual_additions"][0]["entity_id"] = "G1"
    doc["filter_events"][1]["entity_id"] = "G1"
    _seal(doc)
    with pytest.raises(csc.ContractError) as excinfo:
        rcs.replay_candidate_selection(doc)
    assert excinfo.value.code == "manual_entity_exists"


def test_array_order_does_not_change_outputs(tmp_path: Path) -> None:
    doc = _fixture("full_snapshot")
    base = rcs.replay_candidate_selection(copy.deepcopy(doc))
    shuffled = copy.deepcopy(doc)
    shuffled["candidates"].reverse()
    shuffled["filter_events"].reverse()
    other = rcs.replay_candidate_selection(shuffled)
    assert other.summary == base.summary
    assert other.rank_transitions == base.rank_transitions
    assert other.step_counts == base.step_counts

    rcs.write_replay_outputs(base, output_dir=tmp_path / "a")
    rcs.write_replay_outputs(other, output_dir=tmp_path / "b")
    for name in (*OUTPUT_TABLES, "snapshot_tables/candidates.tsv"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cli_json_input_writes_tables_and_provenance(tmp_path: Path) -> None:
    categories = tmp_path / "gene_categories.tsv"
    categories.write_text(
        "Species\tGene\tStudyStatus\n"
        "Oryza sativa\tOs01g0000003\tuncharacterized\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    proc = _run_cli(
        "--snapshot-json",
        str(_fixture_path("full_snapshot")),
        "--output-dir",
        str(out),
        "--gene-categories",
        str(categories),
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr

    summary = pd.read_csv(
        out / "selection_summary.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    assert summary.loc[0, "replay_status"] == "matched"
    assert summary.loc[0, "evidence_status"] == "unverified"
    assert summary.loc[0, "history_eligible"] == "False"
    assert summary.loc[0, "final_selected_count"] == "20"
    transitions = pd.read_csv(
        out / "rank_transitions.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    third = transitions[transitions["entity_id"] == "Os01g0000003"].iloc[0]
    assert (third["species"], third["study_status"]) == (
        "Oryza sativa",
        "uncharacterized",
    )

    back = cst.read_candidate_snapshot_tables(out / "snapshot_tables")
    assert back["snapshot_sha256"] == _fixture("full_snapshot")["snapshot_sha256"]

    prov = json.loads(
        (out / "candidate_selection-provenance.json").read_text("utf-8")
    )
    assert prov["mode"] == "unknown"
    assert prov["evidence_status"] == "unverified"
    assert prov["history_eligible"] is False
    assert prov["source_sha256"]["gene_categories"] == audit_common.sha256_file(
        categories
    )
    assert prov["snapshot_sha256"] == back["snapshot_sha256"]
    assert prov["denominators"]["full_selection_rate_computable"] is True
    assert "snapshot_tables.candidate_snapshot-manifest.json" in prov["outputs"]
    assert str(tmp_path) not in json.dumps(prov)


def test_cli_tsv_input_reproduces_identical_tables(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    digest = _fixture("full_snapshot")["snapshot_sha256"]
    proc = _run_cli(
        "--snapshot-json",
        str(_fixture_path("full_snapshot")),
        "--output-dir",
        str(first),
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    proc = _run_cli(
        "--tsv-dir",
        str(first / "snapshot_tables"),
        "--expected-snapshot-sha256",
        digest,
        "--output-dir",
        str(second),
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    for name in (
        *OUTPUT_TABLES,
        "snapshot_tables/candidates.tsv",
        "snapshot_tables/filter_events.tsv",
        "snapshot_tables/manual_additions.tsv",
        f"snapshot_tables/{cst.MANIFEST_NAME}",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_contract_violation_stops_cli_without_outputs(tmp_path: Path) -> None:
    invalid = PACK / "fixtures" / "invalid" / "digest_mismatch.json"
    out = tmp_path / "out"
    proc = _run_cli(
        "--snapshot-json", str(invalid), "--output-dir", str(out), cwd=tmp_path
    )
    assert proc.returncode == 2
    assert "contract error: snapshot_sha256_mismatch" in proc.stderr
    assert not out.exists()

    proc = _run_cli(
        "--snapshot-json",
        str(_fixture_path("full_snapshot")),
        "--expected-snapshot-sha256",
        "0" * 64,
        "--output-dir",
        str(out),
        cwd=tmp_path,
    )
    assert proc.returncode == 2
    assert "contract error: expected_snapshot_mismatch" in proc.stderr
    assert not out.exists()


def test_help_and_stdlib_only_import(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-S", str(SCRIPT), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--snapshot-json",
        "--tsv-dir",
        "--output-dir",
        "--expected-snapshot-sha256",
        "--audit-manifest",
        "--expected-audit-sha256",
    ):
        assert flag in proc.stdout
    assert "--events" not in proc.stdout

    check = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import json, sys; "
                "import scripts.replay_candidate_selection as m; "
                f"doc = json.load(open({str(_fixture_path('full_snapshot'))!r}, "
                "encoding='utf-8')); "
                "res = m.replay_candidate_selection(doc); "
                "assert res.summary['replay_status'] == 'matched'; "
                "assert res.summary['evidence_status'] == 'unverified'; "
                "assert 'pandas' not in sys.modules"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert check.returncode == 0, check.stderr


def test_outputs_require_isolated_directory(tmp_path: Path) -> None:
    result = rcs.replay_candidate_selection(_fixture("full_snapshot"))
    used = tmp_path / "used"
    used.mkdir()
    (used / "existing.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        rcs.write_replay_outputs(result, output_dir=used)
    assert (used / "existing.txt").read_text(encoding="utf-8") == "keep\n"

    empty_existing = tmp_path / "empty_existing"
    empty_existing.mkdir()
    with pytest.raises(FileExistsError):
        rcs.write_replay_outputs(result, output_dir=empty_existing)
    assert list(empty_existing.iterdir()) == []

    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    with pytest.raises(ValueError, match="local_exports/candidate-selection"):
        rcs.write_replay_outputs(
            result, output_dir=fake_repo / "bad", repo_root=fake_repo
        )
    good = fake_repo / "local_exports" / "candidate-selection" / "run-01"
    written = rcs.write_replay_outputs(
        result, output_dir=good, repo_root=fake_repo
    )
    assert written["selection_summary.tsv"].is_file()
    assert (good / "snapshot_tables" / cst.MANIFEST_NAME).is_file()


def test_s7_positive_total_sparse_ranks() -> None:
    doc = _fixture("truncated_only")
    doc["pre_truncation_total"] = 80
    doc["candidates"][0]["initial_rank"] = 2
    doc["candidates"][1]["initial_rank"] = 7
    result = rcs.replay_candidate_selection(_seal(doc))
    assert [r["initial_rank"] for r in result.rank_transitions[:2]] == [2, 7]
    assert [r["dispatch_position"] for r in result.rank_transitions[:2]] == [1, 2]
    assert all(r["position_delta"] is None for r in result.rank_transitions)
    assert result.summary["full_selection_rate"] is None
    assert result.summary["pre_truncation_denominator"] is None


def test_readding_excluded_entity_is_rejected() -> None:
    doc = _s26_doc()
    doc["filter_events"] = [
        doc["filter_events"][0],
        _event(2, "exclude", "G1", 0),
    ]
    doc["manual_additions"][0].update(step_seq=3, entity_id="G1")
    doc["top20_gene_ids"] = ["G1", "G2", "G3"]
    with pytest.raises(csc.ContractError) as err:
        rcs.replay_candidate_selection(_seal(doc))
    assert err.value.code == "manual_entity_exists"


def _tied_pair() -> dict[str, Any]:
    doc = _s26_doc()
    doc.update(
        pre_truncation_total=2,
        candidates=[
            _row(0, "G1", 1, tie_group="t"),
            _row(1, "G2", 1, tie_group="t"),
        ],
        alias_dedup_map={},
        manual_additions=[],
        filter_events=[
            _event(1, "keep", "G1", 0),
            _event(2, "keep", "G2", 1),
        ],
        top20_gene_ids=["G1", "G2"],
    )
    return _seal(doc)


def test_equal_ranks_do_not_create_motion() -> None:
    rows = rcs.replay_candidate_selection(_tied_pair()).rank_transitions
    assert [r["initial_rank"] for r in rows] == [1, 1]
    assert [r["initial_order"] for r in rows] == [1, 2]
    assert [r["position_delta"] for r in rows] == [0, 0]


def _audit_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    doc = _tied_pair()
    doc.update(
        data_version="demo-v1",
        source_ref="batch-A",
        source_file_sha256="a" * 64,
    )
    _seal(doc)
    record = {
        "audit_version": 1,
        "analysis_origin": "historical",
        "evidence_ref": "archive-01",
        "ownership_ref": "binding-01",
        "source_ref": "batch-A",
        "data_version": "demo-v1",
        "source_file_sha256": "a" * 64,
        "scope_flag": "full_snapshot",
        "snapshot_sha256": doc["snapshot_sha256"],
        "expected_steps": [
            {
                "step_seq": i + 1,
                "kind": "event",
                "stage": "review",
                "action": "keep",
                "source_row_index": i,
                "entity_id": name,
                "active_before": 2,
                "active_after": 2,
            }
            for i, name in enumerate(("G1", "G2"))
        ],
    }
    return doc, record


def _assess(doc: dict[str, Any], record: dict[str, Any]) -> Any:
    raw = audit_common.canonical_json_bytes(record)
    return rcs.replay_candidate_selection(
        doc,
        audit_bytes=raw,
        expected_audit_sha256=audit_common.sha256_bytes(raw),
    )


@pytest.mark.parametrize("origin", ["historical", "fresh_reproduction", "synthetic"])
def test_independent_audit_controls_admission(origin: str) -> None:
    doc, record = _audit_pair()
    record["analysis_origin"] = origin
    result = _assess(doc, record)
    assert result.summary["analysis_origin"] == origin
    eligible = origin == "historical"
    assert result.summary["history_eligible"] is eligible
    expected = "verified" if eligible else "unverified"
    assert result.summary["evidence_status"] == expected
    assert all(row["evidence_status"] == expected for row in result.rank_transitions)
    assert result.audit["evidence_ref"] == "archive-01"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("ownership_ref", None, "missing_ownership"),
        ("evidence_ref", None, "missing_evidence"),
        ("expected_steps", None, "missing_steps"),
        ("source_file_sha256", "e" * 64, "binding_mismatch"),
        ("data_version", "other", "binding_mismatch"),
    ],
)
def test_evidence_binding_cannot_be_skipped(
    field: str, value: Any, reason: str
) -> None:
    doc, record = _audit_pair()
    record[field] = value
    result = _assess(doc, record)
    assert result.summary["history_eligible"] is False
    assert result.summary["evidence_status"] == "unverified"
    assert reason in {a["code"] for a in result.audit["anomalies"]}


def test_audit_discrepancies_are_retained(tmp_path: Path) -> None:
    doc, record = _audit_pair()
    record["expected_steps"][0].update(stage="screening", active_after=1)
    record["expected_steps"][1]["active_before"] = 1
    record["snapshot_sha256"] = "b" * 64
    result = _assess(doc, record)
    assert result.summary["replay_status"] == "matched"
    assert result.summary["evidence_status"] == "unverified"
    assert result.summary["history_eligible"] is False
    out = tmp_path / "out"
    rcs.write_replay_outputs(result, output_dir=out)
    prov = json.loads((out / "candidate_selection-provenance.json").read_bytes())
    codes = [a["code"] for a in prov["anomalies"]]
    assert {"binding_mismatch", "missing_stage", "step_mismatch"} <= set(codes)
    assert codes.count("count_mismatch") == 2
    unmatched = prov["unmatched_records"]
    assert {(r["side"], r["step_seq"]) for r in unmatched} == {
        ("expected_only", 1),
        ("observed_only", 1),
    }
    assert prov["exclusions"]["unmatched_records"] == len(unmatched)
    assert prov["exclusions"]["anomalies"] == len(codes)


def test_missing_keeps_do_not_prove_history() -> None:
    doc = _fixture("full_snapshot")
    events = [e for e in doc["filter_events"] if e["action"] != "keep"]
    assert len(doc["filter_events"]) == 23 and len(events) == 3
    for step, event in zip((1, 3, 4), events, strict=True):
        event["step_seq"] = step
    doc["filter_events"] = events  # manual addition is still step 2
    result = rcs.replay_candidate_selection(_seal(doc))
    assert result.summary["full_selection_rate"] == pytest.approx(19 / 22)
    assert result.summary["replay_status"] == "matched"
    assert result.summary["evidence_status"] == "unverified"
    assert not result.summary["history_eligible"]
    assert "missing_audit" in {a["code"] for a in result.audit["anomalies"]}

    pair, record = _audit_pair()
    pair["filter_events"].pop()
    audited = _assess(_seal(pair), record)
    assert not audited.summary["history_eligible"]
    assert any(
        r["side"] == "expected_only" and r["step_seq"] == 2
        for r in audited.audit["unmatched_records"]
    )


def test_cli_requires_bound_audit(tmp_path: Path) -> None:
    doc, record = _audit_pair()
    src, audit = tmp_path / "pair.json", tmp_path / "record.json"
    src.write_bytes(audit_common.canonical_json_bytes(doc))
    audit.write_bytes(audit_common.canonical_json_bytes(record))
    pin = audit_common.sha256_file(audit)
    args = ["--snapshot-json", str(src), "--audit-manifest", str(audit)]
    for flag, code in [
        ([], "audit_pair_required"),
        (["--expected-audit-sha256", "0" * 64], "audit_digest_mismatch"),
    ]:
        out = tmp_path / code
        proc = _run_cli(*args, *flag, "--output-dir", str(out), cwd=tmp_path)
        assert proc.returncode == 2 and code in proc.stderr
        assert not out.exists()
    out = tmp_path / "ok"
    proc = _run_cli(
        *args,
        "--expected-audit-sha256",
        pin,
        "--output-dir",
        str(out),
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    prov = json.loads((out / "candidate_selection-provenance.json").read_bytes())
    assert prov["source_sha256"]["audit_manifest"] == pin
    assert prov["evidence_status"] == "verified"
    assert prov["evidence_ref"] == "archive-01"


def test_invalid_audit_manifests_and_standalone_digest_are_rejected(
    tmp_path: Path,
) -> None:
    doc, record = _audit_pair()
    src = tmp_path / "pair.json"
    src.write_bytes(audit_common.canonical_json_bytes(doc))

    # 1. Duplicate keys in audit manifest
    raw_valid = audit_common.canonical_json_bytes(record).decode("utf-8")
    dup_bytes = raw_valid.replace("{", '{"audit_version":1,', 1).encode("utf-8")
    with pytest.raises(csc.ContractError) as err:
        rcs.replay_candidate_selection(
            doc,
            audit_bytes=dup_bytes,
            expected_audit_sha256=audit_common.sha256_bytes(dup_bytes),
        )
    assert err.value.code == "audit_manifest_invalid"

    # 2. Boolean audit_version
    bool_ver = copy.deepcopy(record)
    bool_ver["audit_version"] = True
    with pytest.raises(csc.ContractError) as err:
        _assess(doc, bool_ver)
    assert err.value.code == "audit_manifest_invalid"

    # 3. Duplicate step_seq in expected_steps
    dup_step = copy.deepcopy(record)
    dup_step["expected_steps"][1]["step_seq"] = 1
    with pytest.raises(csc.ContractError) as err:
        _assess(doc, dup_step)
    assert err.value.code == "audit_manifest_invalid"

    # 4. Invalid digest format in manifest and in expected_audit_sha256
    bad_snap_digest = copy.deepcopy(record)
    bad_snap_digest["snapshot_sha256"] = "A" * 64
    with pytest.raises(csc.ContractError) as err:
        _assess(doc, bad_snap_digest)
    assert err.value.code == "audit_manifest_invalid"

    with pytest.raises(csc.ContractError) as err:
        rcs.replay_candidate_selection(
            doc,
            audit_bytes=audit_common.canonical_json_bytes(record),
            expected_audit_sha256="not-a-sha256",
        )
    assert err.value.code == "audit_manifest_invalid"

    # 5. Standalone --expected-audit-sha256 without --audit-manifest
    out_fresh = tmp_path / "fresh_out"
    proc = _run_cli(
        "--snapshot-json",
        str(src),
        "--expected-audit-sha256",
        "0" * 64,
        "--output-dir",
        str(out_fresh),
        cwd=tmp_path,
    )
    assert proc.returncode == 2
    assert "contract error: audit_pair_required" in proc.stderr
    assert not out_fresh.exists()

    # 6. Existing output directory keeps old content untouched on rejection
    existing = tmp_path / "existing_out"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("old-content\n", encoding="utf-8")
    proc_existing = _run_cli(
        "--snapshot-json",
        str(src),
        "--expected-audit-sha256",
        "0" * 64,
        "--output-dir",
        str(existing),
        cwd=tmp_path,
    )
    assert proc_existing.returncode == 2
    assert sentinel.read_text(encoding="utf-8") == "old-content\n"
    assert [p.name for p in existing.iterdir()] == ["keep.txt"]


def _table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@pytest.mark.parametrize("reseal", [False, True])
def test_one_snapshot_per_output_batch(tmp_path: Path, reseal: bool) -> None:
    doc = _fixture("full_snapshot")
    digest = doc["snapshot_sha256"]
    result = rcs.replay_candidate_selection(doc)
    doc["candidates"][0]["score"] = 123
    if reseal:
        _seal(doc)
    exposed = result.document
    exposed["candidates"][0]["score"] = 456
    _seal(exposed)
    result.summary["snapshot_sha256"] = "0" * 64
    result.rank_transitions[0]["score"] = 789
    result.audit["anomalies"].clear()
    out = tmp_path / "out"
    written = rcs.write_replay_outputs(result, output_dir=out)
    assert len(written) == 10 and all(p.is_file() for p in written.values())
    back = cst.read_candidate_snapshot_tables(out / "snapshot_tables")
    assert back["snapshot_sha256"] == digest
    assert back["candidates"][0]["score"] == 0.99
    assert _table(out / "selection_summary.tsv")[0]["snapshot_sha256"] == digest
    assert _table(out / "rank_transitions.tsv")[0]["score"] == "0.99"
    prov = json.loads((out / "candidate_selection-provenance.json").read_bytes())
    assert prov["snapshot_sha256"] == digest and prov["anomalies"]
    assert len(prov["outputs"]) == 9
    for name, sha in prov["outputs"].items():
        assert audit_common.sha256_file(written[name]) == sha


@pytest.mark.parametrize("hook", ["write_tsv", "write_provenance"])
def test_failed_batch_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    result = rcs.replay_candidate_selection(_s26_doc())
    out = tmp_path / "out"

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("injected")

    monkeypatch.setattr(audit_common, hook, fail)
    with pytest.raises(OSError, match="injected"):
        rcs.write_replay_outputs(result, output_dir=out)
    assert not out.exists()
    assert not list(tmp_path.iterdir())


def test_prepublish_verification_failures_abort_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "snap.json"
    src.write_bytes(_fixture_path("full_snapshot").read_bytes())
    target_root = tmp_path / "runs"
    target_root.mkdir()

    # 1. Inject TSV read-back mismatch
    orig_read = cst.read_candidate_snapshot_tables

    def tampered_read(directory: Path) -> dict[str, Any]:
        doc = orig_read(directory)
        doc["candidates"][0]["score"] = 999.0
        return doc

    monkeypatch.setattr(cst, "read_candidate_snapshot_tables", tampered_read)
    out1 = target_root / "out1"
    rc1 = rcs.main(["--snapshot-json", str(src), "--output-dir", str(out1)])
    assert rc1 == 2
    assert not out1.exists()
    assert list(target_root.iterdir()) == []

    # 2. Inject provenance tamper before publish verification
    monkeypatch.setattr(cst, "read_candidate_snapshot_tables", orig_read)
    orig_prov = audit_common.write_provenance

    def tampered_prov(path: Path, **kwargs: Any) -> Path:
        written_path = orig_prov(path, **kwargs)
        payload = json.loads(written_path.read_bytes())
        payload["snapshot_sha256"] = "0" * 64
        written_path.write_bytes(
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        return written_path

    monkeypatch.setattr(audit_common, "write_provenance", tampered_prov)
    out2 = target_root / "out2"
    rc2 = rcs.main(["--snapshot-json", str(src), "--output-dir", str(out2)])
    assert rc2 == 2
    assert not out2.exists()
    assert list(target_root.iterdir()) == []


def test_cli_sources_bound_at_read_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, out = tmp_path / "input.json", tmp_path / "out"
    src.write_bytes(_fixture_path("full_snapshot").read_bytes())
    initial = audit_common.sha256_file(src)
    write = rcs.write_replay_outputs

    def replace_input(*args: Any, **kwargs: Any) -> Any:
        src.write_bytes(_fixture_path("truncated_only").read_bytes())
        return write(*args, **kwargs)

    monkeypatch.setattr(rcs, "write_replay_outputs", replace_input)
    assert rcs.main(["--snapshot-json", str(src), "--output-dir", str(out)]) == 0
    prov = json.loads((out / "candidate_selection-provenance.json").read_bytes())
    assert prov["source_sha256"]["snapshot_json"] == initial
    assert prov["scope_flag"] == "full_snapshot"


def test_cli_tsv_and_categories_sources_bound_at_read_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tsv_dir = tmp_path / "tables"
    cst.write_candidate_snapshot_tables(_fixture("full_snapshot"), tsv_dir)
    categories = tmp_path / "gene_categories.tsv"
    categories.write_text(
        "Species\tGene\tStudyStatus\n"
        "Oryza sativa\tOs01g0000003\tuncharacterized\n",
        encoding="utf-8",
    )
    initial_cand = audit_common.sha256_file(tsv_dir / "candidates.tsv")
    initial_cat = audit_common.sha256_file(categories)
    orig_write = rcs.write_replay_outputs

    def replace_inputs(*args: Any, **kwargs: Any) -> Any:
        (tsv_dir / "candidates.tsv").write_text("tampered\n", encoding="utf-8")
        categories.write_text(
            "Species\tGene\tStudyStatus\n"
            "Oryza sativa\tOs01g0000003\tcharacterized\n",
            encoding="utf-8",
        )
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(rcs, "write_replay_outputs", replace_inputs)
    out = tmp_path / "out_tsv"
    rc = rcs.main(
        [
            "--tsv-dir",
            str(tsv_dir),
            "--gene-categories",
            str(categories),
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0
    prov = json.loads((out / "candidate_selection-provenance.json").read_bytes())
    assert prov["source_sha256"]["snapshot_tables.candidates.tsv"] == initial_cand
    assert prov["source_sha256"]["gene_categories"] == initial_cat
    rows = _table(out / "rank_transitions.tsv")
    third = [r for r in rows if r["entity_id"] == "Os01g0000003"][0]
    assert third["study_status"] == "uncharacterized"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.30000000000000004, "0.30000000000000004"),
        (600, "600"),
        (600.0, "600.0"),
        (-0.0, "-0.0"),
        (10**400, "1" + "0" * 400),
    ],
)
def test_score_text_is_lossless(
    tmp_path: Path, value: int | float, text: str
) -> None:
    doc = _s26_doc()
    doc["candidates"][0]["score"] = value
    doc["manual_additions"][0]["score"] = value
    doc["filter_events"][-1]["new_score"] = value
    result = rcs.replay_candidate_selection(_seal(doc))
    out = tmp_path / "out"
    rcs.write_replay_outputs(result, output_dir=out)
    rows = _table(out / "rank_transitions.tsv")
    assert rows[0]["score"] == rows[-1]["score"] == text
    assert _table(out / "added_items.tsv")[0]["score"] == text
    back = cst.read_candidate_snapshot_tables(out / "snapshot_tables")
    assert cst.encode_cell(back["filter_events"][-1]["new_score"]) == text


def test_large_text_field_over_csv_limit_publishes_cleanly(
    tmp_path: Path,
) -> None:
    doc = _s26_doc()
    large_text = "E" * 140_000
    doc["candidates"][0]["network_evidence"] = large_text
    result = rcs.replay_candidate_selection(_seal(doc))
    out = tmp_path / "out_large"
    written = rcs.write_replay_outputs(result, output_dir=out)
    assert len(written) == 10
    back = cst.read_candidate_snapshot_tables(out / "snapshot_tables")
    assert back["candidates"][0]["network_evidence"] == large_text


def test_cli_missing_or_non_dir_tsv_dir_exits_io_error(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "does_not_exist"
    out1 = tmp_path / "out1"
    proc1 = _run_cli(
        "--tsv-dir", str(missing), "--output-dir", str(out1), cwd=tmp_path
    )
    assert proc1.returncode == 1
    assert "io error:" in proc1.stderr
    assert not out1.exists()

    not_a_dir = tmp_path / "snapshot.json"
    not_a_dir.write_bytes(_fixture_path("full_snapshot").read_bytes())
    out2 = tmp_path / "out2"
    proc2 = _run_cli(
        "--tsv-dir", str(not_a_dir), "--output-dir", str(out2), cwd=tmp_path
    )
    assert proc2.returncode == 1
    assert "io error:" in proc2.stderr
    assert not out2.exists()


@pytest.mark.parametrize(
    "bad_categories",
    [
        "not-a-mapping",
        {"G1": "AB"},
        {"G1": (None, "uncharacterized")},
        {"G1": ("Oryza sativa", 123)},
        {"G1": ("only-one",)},
        {123: ("Oryza sativa", "uncharacterized")},
        {"": ("Oryza sativa", "uncharacterized")},
    ],
)
def test_freeze_gene_categories_rejects_malformed_inputs(
    bad_categories: Any,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        rcs.replay_candidate_selection(_s26_doc(), gene_categories=bad_categories)
