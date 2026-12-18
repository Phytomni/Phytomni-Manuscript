"""Expand candidate-snapshot v1 documents into TSV tables and read back."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import audit_common
from scripts import candidate_snapshot_contract as csc
from scripts import candidate_snapshot_tsv as cst

PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "candidate-snapshot"
    / "v1"
)


def _fixture(name: str) -> dict[str, Any]:
    path = PACK / "fixtures" / "valid" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    digest = csc.compute_candidate_snapshot_sha256(doc)
    doc["snapshot_sha256"] = digest
    doc["snapshot_id"] = digest[:16]
    return doc


def _lines(path: Path) -> list[str]:
    text = path.read_bytes().decode("utf-8")
    assert text.endswith("\n")
    return text[:-1].split("\n")


def test_tables_follow_canonical_order_and_carry_metadata(
    tmp_path: Path,
) -> None:
    doc = _fixture("full_snapshot")
    doc["candidates"].reverse()
    doc["filter_events"].reverse()
    written = cst.write_candidate_snapshot_tables(doc, tmp_path / "tables")

    assert set(written) == {
        "candidates.tsv",
        "filter_events.tsv",
        "manual_additions.tsv",
        cst.MANIFEST_NAME,
    }
    lines = _lines(written["candidates.tsv"])
    assert lines[0].split("\t") == [
        "source_row_index",
        "entity_id",
        "raw_id",
        "initial_rank",
        "score",
        "network_evidence",
        "tie_group",
        "snapshot_id",
        "snapshot_sha256",
        "scope_flag",
    ]
    assert len(lines) == 23
    first = lines[1].split("\t")
    assert first[:7] == [
        "0",
        '"Os01g0000001"',
        '"Os01g0000001"',
        "1",
        "0.99",
        '"曲线证据"',
        "null",
    ]
    meta = [
        cst.encode_cell(doc["snapshot_id"]),
        cst.encode_cell(doc["snapshot_sha256"]),
        cst.encode_cell(doc["scope_flag"]),
    ]
    for line in lines[1:]:
        assert line.split("\t")[-3:] == meta
    indexes = [int(line.split("\t")[0]) for line in lines[1:]]
    assert indexes == list(range(22))

    events = _lines(written["filter_events.tsv"])
    steps = [int(line.split("\t")[0]) for line in events[1:]]
    assert steps == sorted(steps) and len(steps) == 23

    manifest = json.loads(written[cst.MANIFEST_NAME].read_text("utf-8"))
    assert manifest["manifest_version"] == 1
    assert manifest["contract"] == "candidate-snapshot/v1"
    assert manifest["snapshot"]["snapshot_sha256"] == doc["snapshot_sha256"]
    assert manifest["snapshot"]["top20_gene_ids"] == doc["top20_gene_ids"]
    assert "candidates" not in manifest["snapshot"]
    rows = {name: info["rows"] for name, info in manifest["tables"].items()}
    assert rows == {
        "candidates.tsv": 22,
        "filter_events.tsv": 23,
        "manual_additions.tsv": 1,
    }
    for name, info in manifest["tables"].items():
        assert info["sha256"] == audit_common.sha256_file(written[name])


def test_empty_table_keeps_header(tmp_path: Path) -> None:
    written = cst.write_candidate_snapshot_tables(
        _fixture("truncated_only"), tmp_path / "tables"
    )
    text = written["manual_additions.tsv"].read_text(encoding="utf-8")
    assert text == (
        "entity_id\treason\tsource_ref\tadded_ts\tstep_seq\ttarget_rank"
        "\tscore\tnetwork_evidence\tsnapshot_id\tsnapshot_sha256"
        "\tscope_flag\n"
    )
    manifest = json.loads(written[cst.MANIFEST_NAME].read_text("utf-8"))
    assert manifest["tables"]["manual_additions.tsv"]["rows"] == 0


def test_invalid_document_writes_nothing(tmp_path: Path) -> None:
    doc = _fixture("full_snapshot")
    doc["snapshot_sha256"] = "0" * 64
    target = tmp_path / "tables"
    with pytest.raises(csc.ContractError) as excinfo:
        cst.write_candidate_snapshot_tables(doc, target)
    assert excinfo.value.code == "snapshot_sha256_mismatch"
    assert not target.exists()


def test_existing_directory_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "tables"
    target.mkdir()
    with pytest.raises(FileExistsError):
        cst.write_candidate_snapshot_tables(_fixture("full_snapshot"), target)


def test_encode_cell_rejects_containers() -> None:
    with pytest.raises(TypeError):
        cst.encode_cell(["a"])
    assert cst.encode_cell(None) == "null"
    assert cst.encode_cell("") == '""'
    assert cst.encode_cell(600) == "600"
    assert cst.encode_cell(600.0) == "600.0"
    assert cst.encode_cell("a\tb\nc") == '"a\\tb\\nc"'
