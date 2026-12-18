"""Consume Bot's candidate-snapshot v1 output with independent code."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from scripts import candidate_snapshot_contract as csc

PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "candidate-snapshot"
    / "v1"
)
FIXTURES = sorted((PACK / "fixtures").glob("*/*.json"))


def _expected(name: str) -> dict[str, Any]:
    return json.loads((PACK / "expected" / f"{name}.json").read_text("utf-8"))


def _valid_full_doc() -> dict[str, Any]:
    return json.loads(
        (PACK / "fixtures" / "valid" / "full_snapshot.json").read_text("utf-8")
    )


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    digest = csc.compute_candidate_snapshot_sha256(doc)
    doc["snapshot_sha256"] = digest
    doc["snapshot_id"] = digest[:16]
    return doc


def _write_json(tmp_path: Path, name: str, payload: Any) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    return path


@pytest.mark.parametrize(
    "path", FIXTURES, ids=[f"{p.parent.name}/{p.stem}" for p in FIXTURES]
)
def test_fixture_outcome_matches_producer_expectation(path: Path) -> None:
    expected = _expected(path.stem)
    try:
        doc = csc.load_candidate_snapshot_document(path)
    except csc.ContractError as exc:
        assert exc.code == expected["error_code"]
        assert expected["top20_gene_ids"] is None
        return
    assert expected["error_code"] is None
    assert doc["top20_gene_ids"] == expected["top20_gene_ids"]


def test_valid_fixtures_were_checked() -> None:
    valid = [p for p in FIXTURES if p.parent.name == "valid"]
    assert len(valid) >= 2


def test_duplicate_keys_are_rejected(tmp_path: Path) -> None:
    source = (PACK / "fixtures" / "valid" / "truncated_only.json").read_text(
        "utf-8"
    )
    bad = tmp_path / "dup.json"
    bad.write_text(
        source.replace("{", '{"scope_flag": "full_snapshot",', 1),
        "utf-8",
    )
    with pytest.raises(csc.ContractError) as info:
        csc.load_candidate_snapshot_document(bad)
    assert info.value.code == "duplicate_key"


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda d: d["candidates"][0].update(raw_rank=1), "schema"),
        (lambda d: d["candidates"][0].update(score=True), "schema"),
        (lambda d: d["filter_events"][0].update(action="select"), "schema"),
        (lambda d: d.update(snapshot_id="0" * 16), "snapshot_id_mismatch"),
    ],
    ids=["raw_rank", "bool_score", "action_select", "snapshot_id_mismatch"],
)
def test_isolated_mutations_are_detected(
    tmp_path: Path, mutate: Any, code: str
) -> None:
    mutated = copy.deepcopy(_valid_full_doc())
    mutate(mutated)
    path = _write_json(tmp_path, "m.json", mutated)
    with pytest.raises(csc.ContractError) as info:
        csc.load_candidate_snapshot_document(path)
    assert info.value.code == code


@pytest.mark.parametrize(
    "raw",
    [
        b"\xef\xbb\xbf{}",
        b"{not-json",
        b'{"a": NaN}',
        b'{"a": Infinity}',
        b'{"a": 1e400}',
        b'{"a": "\\uD800"}',
        b"\xff\xfe",
    ],
    ids=[
        "bom",
        "malformed",
        "nan",
        "infinity",
        "overflow_float",
        "lone_surrogate",
        "invalid_utf8",
    ],
)
def test_invalid_json_bytes_emit_invalid_json(
    tmp_path: Path, raw: bytes
) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(raw)
    with pytest.raises(csc.ContractError) as info:
        csc.load_candidate_snapshot_document(path)
    assert info.value.code == "invalid_json"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(snapshot_id=d["snapshot_id"] + "\n"),
        lambda d: d.update(snapshot_sha256=d["snapshot_sha256"] + "\n"),
        lambda d: d.update(source_file_sha256=d["source_file_sha256"] + "\n"),
        lambda d: d["manual_additions"][0].update(
            added_ts="2026-12-18T00:00:00.000Z\n"
        ),
        lambda d: d["manual_additions"][0].update(
            added_ts="\u0662026-12-18T00:00:00.000Z"
        ),
    ],
    ids=[
        "snapshot_id_newline",
        "snapshot_sha256_newline",
        "source_file_sha256_newline",
        "added_ts_newline",
        "added_ts_non_ascii_digit",
    ],
)
def test_regex_patterns_reject_trailing_newline_and_unicode_digits(
    tmp_path: Path, mutate: Any
) -> None:
    mutated = copy.deepcopy(_valid_full_doc())
    mutate(mutated)
    path = _write_json(tmp_path, "regex.json", mutated)
    with pytest.raises(csc.ContractError) as info:
        csc.load_candidate_snapshot_document(path)
    assert info.value.code == "schema"


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (
            lambda d: d.update(source_ref=None),
            "full_snapshot_requires_source_ref",
        ),
        (
            lambda d: d.update(source_ref=""),
            "full_snapshot_requires_source_ref",
        ),
        (
            lambda d: d.update(missing_scope_note="note"),
            "full_snapshot_has_missing_note",
        ),
        (
            lambda d: d.update(
                scope_flag="truncated_only", missing_scope_note=None
            ),
            "truncated_requires_missing_note",
        ),
        (
            lambda d: d.update(
                scope_flag="truncated_only", missing_scope_note=""
            ),
            "truncated_requires_missing_note",
        ),
        (
            lambda d: d["alias_dedup_map"].update({"A": "Os99g9999999"}),
            "alias_target_unknown",
        ),
        (
            lambda d: d["alias_dedup_map"].update(
                {"Os01g0000001": "Os01g0000001"}
            ),
            "alias_target_unknown",
        ),
    ],
    ids=[
        "full_null_source_ref",
        "full_empty_source_ref",
        "full_has_missing_note",
        "truncated_null_note",
        "truncated_empty_note",
        "alias_missing_target",
        "alias_self_target",
    ],
)
def test_scope_and_alias_errors_precede_digest(
    tmp_path: Path, mutate: Any, expected_code: str
) -> None:
    doc = copy.deepcopy(_valid_full_doc())
    mutate(doc)
    # Intentionally leave snapshot_sha256 stale to verify Scope/Aliases
    # run before Digest in the fixed validation sequence.
    path = _write_json(tmp_path, "scope_alias.json", doc)
    with pytest.raises(csc.ContractError) as info:
        csc.load_candidate_snapshot_document(path)
    assert info.value.code == expected_code


def test_validation_order_digest_before_short_id_before_replay(
    tmp_path: Path,
) -> None:
    doc = copy.deepcopy(_valid_full_doc())
    doc["snapshot_sha256"] = "0" * 64
    doc["snapshot_id"] = "1" * 16
    doc["top20_gene_ids"] = []
    path1 = _write_json(tmp_path, "digest_first.json", doc)
    with pytest.raises(csc.ContractError) as info1:
        csc.load_candidate_snapshot_document(path1)
    assert info1.value.code == "snapshot_sha256_mismatch"

    doc2 = copy.deepcopy(_valid_full_doc())
    doc2["top20_gene_ids"] = []
    _reseal(doc2)
    doc2["snapshot_id"] = "0" * 16
    path2 = _write_json(tmp_path, "short_id_second.json", doc2)
    with pytest.raises(csc.ContractError) as info2:
        csc.load_candidate_snapshot_document(path2)
    assert info2.value.code == "snapshot_id_mismatch"


def _minimal_doc(
    candidates: list[dict[str, Any]],
    filter_events: list[dict[str, Any]],
    manual_additions: list[dict[str, Any]],
    top20_gene_ids: list[str],
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": 1,
        "snapshot_id": "0" * 16,
        "scope_flag": "full_snapshot",
        "pre_truncation_total": len(candidates),
        "data_version": "v1",
        "source_file_sha256": None,
        "source_ref": "unit-test",
        "missing_scope_note": None,
        "alias_dedup_map": {},
        "candidates": candidates,
        "filter_events": filter_events,
        "manual_additions": manual_additions,
        "top20_gene_ids": top20_gene_ids,
        "snapshot_sha256": "0" * 64,
    }
    return _reseal(doc)


def _cand(idx: int, entity: str, rank: int | None = None) -> dict[str, Any]:
    return {
        "source_row_index": idx,
        "entity_id": entity,
        "raw_id": entity,
        "initial_rank": rank,
        "score": 1.0,
        "network_evidence": None,
        "tie_group": None,
    }


def _event(
    seq: int,
    row_idx: int | None,
    entity: str,
    action: str,
    *,
    new_rank: int | None = None,
) -> dict[str, Any]:
    return {
        "step_seq": seq,
        "stage": "test",
        "source_row_index": row_idx,
        "entity_id": entity,
        "action": action,
        "reason": None,
        "new_rank": new_rank,
        "new_score": None,
    }


def _manual(
    seq: int, entity: str, *, target_rank: int | None = None
) -> dict[str, Any]:
    return {
        "entity_id": entity,
        "reason": "curated",
        "source_ref": "note-1",
        "added_ts": "2026-12-18T00:00:00.000Z",
        "step_seq": seq,
        "target_rank": target_rank,
        "score": None,
        "network_evidence": None,
    }


def test_replay_error_codes_complete_coverage(tmp_path: Path) -> None:
    cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "dup_row",
            _minimal_doc(
                [_cand(0, "G1", 1), _cand(0, "G2", 2)],
                [],
                [],
                ["G1", "G2"],
            ),
            "duplicate_source_row_index",
        ),
        (
            "target_rank_oob",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [],
                [_manual(1, "G2", target_rank=3)],
                ["G1", "G2"],
            ),
            "target_rank_out_of_range",
        ),
        (
            "row_entity_mismatch",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(1, 0, "G2", "keep")],
                [],
                ["G1"],
            ),
            "row_entity_mismatch",
        ),
        (
            "item_not_in_list",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(1, 0, "G1", "exclude"), _event(2, 0, "G1", "keep")],
                [],
                [],
            ),
            "item_not_in_list",
        ),
        (
            "new_rank_none",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(1, 0, "G1", "rerank", new_rank=None)],
                [],
                ["G1"],
            ),
            "new_rank_out_of_range",
        ),
        (
            "new_rank_oob",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(1, 0, "G1", "rerank", new_rank=2)],
                [],
                ["G1"],
            ),
            "new_rank_out_of_range",
        ),
        (
            "dedup_requires_row",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(2, None, "G2", "deduplicate_alias")],
                [_manual(1, "G2", target_rank=None)],
                ["G1"],
            ),
            "dedup_requires_row",
        ),
        (
            "dedup_without_survivor",
            _minimal_doc(
                [_cand(0, "G1", 1)],
                [_event(1, 0, "G1", "deduplicate_alias")],
                [],
                [],
            ),
            "dedup_without_survivor",
        ),
        (
            "duplicate_after_replay",
            _minimal_doc(
                [_cand(0, "G1", 1), _cand(1, "G1", 2)],
                [],
                [],
                ["G1", "G1"],
            ),
            "duplicate_after_replay",
        ),
        (
            "dispatch_over_limit",
            _minimal_doc(
                [_cand(i, f"G{i}", i + 1) for i in range(21)],
                [],
                [],
                [f"G{i}" for i in range(20)],
            ),
            "dispatch_over_limit",
        ),
    ]
    for label, doc, expected_code in cases:
        path = _write_json(tmp_path, f"{label}.json", doc)
        with pytest.raises(csc.ContractError) as info:
            csc.load_candidate_snapshot_document(path)
        assert info.value.code == expected_code, label


def test_replay_ordering_rerank_manual_append_and_digest_invariance(
    tmp_path: Path,
) -> None:
    doc = _minimal_doc(
        [
            _cand(2, "G_null", None),
            _cand(1, "G_tie_b", 1),
            _cand(0, "G_tie_a", 1),
        ],
        [
            _event(1, 2, "G_null", "rerank", new_rank=1),
        ],
        [
            _manual(2, "G_tail", target_rank=None),
        ],
        ["G_null", "G_tie_a", "G_tie_b", "G_tail"],
    )
    path = _write_json(tmp_path, "valid_custom.json", doc)
    loaded = csc.load_candidate_snapshot_document(path)
    assert loaded["top20_gene_ids"] == [
        "G_null",
        "G_tie_a",
        "G_tie_b",
        "G_tail",
    ]

    snapshot_before = copy.deepcopy(doc)
    reordered = copy.deepcopy(doc)
    reordered["candidates"] = list(reversed(reordered["candidates"]))
    assert csc.compute_candidate_snapshot_sha256(doc) == (
        csc.compute_candidate_snapshot_sha256(reordered)
    )
    assert doc == snapshot_before


def test_standalone_execution_succeeds(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "candidate_snapshot_contract.py"
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_large_integer_score_does_not_overflow(tmp_path: Path) -> None:
    doc = _minimal_doc(
        [_cand(0, "G1", 1)],
        [],
        [],
        ["G1"],
    )
    doc["candidates"][0]["score"] = 10**400
    _reseal(doc)
    path = _write_json(tmp_path, "huge_int.json", doc)
    loaded = csc.load_candidate_snapshot_document(path)
    assert loaded["candidates"][0]["score"] == 10**400


def test_trace_records_every_step_in_order() -> None:
    doc = _valid_full_doc()
    trace = csc.trace_candidate_replay(doc)

    assert [step.step_seq for step in trace.steps] == list(range(1, 25))
    first, second = trace.steps[0], trace.steps[1]
    assert (first.kind, first.action, first.stage) == (
        "event",
        "deduplicate_alias",
        "alias_dedup",
    )
    assert (first.source_row_index, first.entity_id) == (4, "Os01g0000002")
    assert (first.active_before, first.active_after) == (22, 21)
    assert (second.kind, second.action, second.stage) == (
        "manual",
        "manual_add",
        None,
    )
    assert (second.entity_id, second.reason) == (
        "Os09g0999999",
        "known regulator",
    )
    assert (second.active_before, second.active_after) == (21, 22)
    removed = [s.source_row_index for s in trace.steps if s.action == "exclude"]
    assert removed == [20, 21]
    assert trace.steps[-1].active_after == 20

    assert len(trace.initial) == 22
    assert trace.initial[4] == (4, "Os01g0000002")
    assert trace.final[:3] == (
        (0, "Os01g0000001"),
        (1, "Os01g0000002"),
        (None, "Os09g0999999"),
    )
    assert [entity for _, entity in trace.final] == doc["top20_gene_ids"]
    assert csc.replay_candidate_snapshot(doc) == doc["top20_gene_ids"]


def test_validate_document_returns_the_checked_object() -> None:
    doc = _valid_full_doc()
    assert csc.validate_candidate_snapshot_document(doc) is doc

    broken = copy.deepcopy(doc)
    broken["snapshot_sha256"] = "0" * 64
    with pytest.raises(csc.ContractError) as excinfo:
        csc.validate_candidate_snapshot_document(broken)
    assert excinfo.value.code == "snapshot_sha256_mismatch"

    with pytest.raises(csc.ContractError) as excinfo:
        csc.validate_candidate_snapshot_document([doc])
    assert excinfo.value.code == "schema"
