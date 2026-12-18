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


def _canonical(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["candidates"].sort(key=lambda row: row["source_row_index"])
    out["filter_events"].sort(key=lambda row: row["step_seq"])
    out["manual_additions"].sort(key=lambda row: row["step_seq"])
    return out


@pytest.mark.parametrize("name", ["full_snapshot", "truncated_only"])
def test_round_trip_restores_the_document(tmp_path: Path, name: str) -> None:
    doc = _fixture(name)
    cst.write_candidate_snapshot_tables(doc, tmp_path / "tables")
    back = cst.read_candidate_snapshot_tables(tmp_path / "tables")
    assert audit_common.canonical_json_bytes(back) == (
        audit_common.canonical_json_bytes(_canonical(doc))
    )
    assert back["top20_gene_ids"] == doc["top20_gene_ids"]


def test_round_trip_keeps_precision_types_nulls_and_text(
    tmp_path: Path,
) -> None:
    doc = _fixture("full_snapshot")
    rows = doc["candidates"]
    rows[0]["score"] = 0.30000000000000004
    rows[1]["score"] = 600
    rows[2]["score"] = 600.0
    rows[3]["network_evidence"] = 'a\tb\nc\u2028d\\e"f'
    rows[5]["tie_group"] = ""
    doc["filter_events"][1]["reason"] = ""
    _reseal(doc)

    cst.write_candidate_snapshot_tables(doc, tmp_path / "tables")
    back = cst.read_candidate_snapshot_tables(tmp_path / "tables")

    by_index = {row["source_row_index"]: row for row in back["candidates"]}
    assert by_index[0]["score"] == 0.30000000000000004
    assert type(by_index[1]["score"]) is int
    assert type(by_index[2]["score"]) is float
    assert by_index[3]["network_evidence"] == 'a\tb\nc\u2028d\\e"f'
    assert by_index[5]["tie_group"] == ""
    assert by_index[6]["tie_group"] is None
    reasons = {e["step_seq"]: e["reason"] for e in back["filter_events"]}
    assert reasons[3] == ""
    assert reasons[4] is None
    assert back["snapshot_sha256"] == doc["snapshot_sha256"]


def _rewrite(
    directory: Path, name: str, edit: Any, *, reseal: bool = True
) -> None:
    path = directory / name
    path.write_bytes(edit(path.read_bytes().decode("utf-8")).encode("utf-8"))
    if not reseal:
        return
    manifest_path = directory / cst.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tables"][name]["sha256"] = audit_common.sha256_file(path)
    manifest_path.write_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )


def _swap_first_two_rows(text: str) -> str:
    lines = text.split("\n")
    lines[1], lines[2] = lines[2], lines[1]
    return "\n".join(lines)


def _drop_last_row(text: str) -> str:
    lines = text[:-1].split("\n")
    return "\n".join(lines[:-1]) + "\n"


_TAMPERS = {
    "byte_edit_without_manifest": (
        "candidates.tsv",
        lambda t: t.replace("0.99", "0.98", 1),
        False,
        "tsv_digest_mismatch",
    ),
    "value_edit_with_resealed_file_digest": (
        "candidates.tsv",
        lambda t: t.replace("0.99", "0.98", 1),
        True,
        "snapshot_sha256_mismatch",
    ),
    "rows_out_of_order": (
        "candidates.tsv",
        _swap_first_two_rows,
        True,
        "tsv_order_mismatch",
    ),
    "row_dropped": (
        "filter_events.tsv",
        _drop_last_row,
        True,
        "tsv_row_count_mismatch",
    ),
    "metadata_cell_changed": (
        "candidates.tsv",
        lambda t: t.replace('"full_snapshot"', '"truncated_only"', 1),
        True,
        "tsv_metadata_mismatch",
    ),
    "non_canonical_number": (
        "candidates.tsv",
        lambda t: t.replace("\t0.99\t", "\t0.990\t", 1),
        True,
        "tsv_cell_invalid",
    ),
    "empty_cell_for_null": (
        "candidates.tsv",
        lambda t: t.replace("\tnull\t", "\t\t", 1),
        True,
        "tsv_cell_invalid",
    ),
    "header_renamed": (
        "manual_additions.tsv",
        lambda t: t.replace("target_rank", "target", 1),
        True,
        "tsv_header_mismatch",
    ),
}


@pytest.mark.parametrize("case", sorted(_TAMPERS))
def test_tampering_is_detected(tmp_path: Path, case: str) -> None:
    name, edit, reseal, code = _TAMPERS[case]
    directory = tmp_path / "tables"
    cst.write_candidate_snapshot_tables(_fixture("full_snapshot"), directory)
    _rewrite(directory, name, edit, reseal=reseal)
    with pytest.raises(csc.ContractError) as excinfo:
        cst.read_candidate_snapshot_tables(directory)
    assert excinfo.value.code == code


def test_missing_manifest_and_table_are_reported(tmp_path: Path) -> None:
    directory = tmp_path / "tables"
    cst.write_candidate_snapshot_tables(_fixture("full_snapshot"), directory)
    (directory / "filter_events.tsv").unlink()
    with pytest.raises(csc.ContractError) as excinfo:
        cst.read_candidate_snapshot_tables(directory)
    assert excinfo.value.code == "tsv_missing_table"

    (directory / cst.MANIFEST_NAME).unlink()
    with pytest.raises(csc.ContractError) as excinfo:
        cst.read_candidate_snapshot_tables(directory)
    assert excinfo.value.code == "tsv_manifest_invalid"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("manifest_version", True), ("manifest_version", 1.0),
        ("manifest_version", "1"), ("rows", False), ("rows", 0.0),
        ("rows", -1), ("rows", "0"), ("sha256", "A" * 64),
        ("sha256", "0" * 63), ("sha256", "z" * 64), ("sha256", None),
    ],
)
def test_manifest_types_are_strict(tmp_path: Path, key: str, value: Any) -> None:
    path = tmp_path / "tables"
    cst.write_candidate_snapshot_tables(_fixture("truncated_only"), path)
    file = path / cst.MANIFEST_NAME
    manifest = json.loads(file.read_bytes())
    table = manifest["tables"]["manual_additions.tsv"]
    assert table["rows"] == 0
    target = manifest if key == "manifest_version" else table
    target[key] = value
    file.write_bytes(audit_common.canonical_json_bytes(manifest) + b"\n")
    with pytest.raises(csc.ContractError) as err:
        cst.read_candidate_snapshot_tables(path)
    assert err.value.code == "tsv_manifest_invalid"


@pytest.mark.parametrize(
    ("key", "value", "code"),
    [
        ("rows", 1, "tsv_row_count_mismatch"),
        ("sha256", "0" * 64, "tsv_digest_mismatch"),
    ],
)
def test_valid_metadata_with_wrong_value(
    tmp_path: Path, key: str, value: Any, code: str
) -> None:
    path = tmp_path / "tables"
    cst.write_candidate_snapshot_tables(_fixture("truncated_only"), path)
    file = path / cst.MANIFEST_NAME
    manifest = json.loads(file.read_bytes())
    manifest["tables"]["manual_additions.tsv"][key] = value
    file.write_bytes(audit_common.canonical_json_bytes(manifest) + b"\n")
    with pytest.raises(csc.ContractError) as err:
        cst.read_candidate_snapshot_tables(path)
    assert err.value.code == code
