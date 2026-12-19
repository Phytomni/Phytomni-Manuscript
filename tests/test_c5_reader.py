"""Independent tests for the vendored C5 bot-run-config v1 reader & digests."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_digests
from scripts import c5_reader
from scripts import vendor_contract

PACK_DIR = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
)
VALID_CASES = sorted((PACK_DIR / "fixtures" / "valid").iterdir())
INVALID_CASES = sorted((PACK_DIR / "fixtures" / "invalid").iterdir())


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_case(case_dir: Path, dest: Path) -> Path:
    shutil.copytree(case_dir, dest)
    return dest


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    return b"".join(
        audit_common.canonical_json_bytes(row) + b"\n" for row in rows
    )


def _reseal_pack(
    pack_dir: Path,
    *,
    update_registration: dict[str, Any] | None = None,
) -> bytes:
    """Recompute manifest file entries and rewrite manifest.json on disk."""
    manifest = _load_json(pack_dir / "manifest.json")
    new_files: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw = (pack_dir / fname).read_bytes()
        rows = [ln for ln in raw.splitlines() if ln]
        new_files.append(
            {
                "path": fname,
                "row_count": len(rows),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    manifest["files"] = new_files
    manifest["assigned_cell_count"] = new_files[0]["row_count"]
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (pack_dir / "manifest.json").write_bytes(manifest_bytes)
    if update_registration is not None:
        update_registration["manifest_sha256"] = audit_common.sha256_bytes(
            manifest_bytes
        )
    return manifest_bytes


def _write_jsonl_and_reseal(
    pack_dir: Path,
    table_file: str,
    rows: list[dict[str, Any]],
    registration: dict[str, Any],
) -> None:
    (pack_dir / table_file).write_bytes(_canonical_jsonl(rows))
    _reseal_pack(pack_dir, update_registration=registration)


def _git_run(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_git_contract_repo(tmp_path: Path) -> tuple[Path, str, str, str]:
    """Create a synthetic git repo with two commits of a contract pack."""
    repo = tmp_path / "upstream_repo"
    pack_rel = "docs/contracts/bot-run-config/v1"
    pack_dir = repo / pack_rel
    (pack_dir / "fixtures").mkdir(parents=True)
    (pack_dir / "README.md").write_bytes(b"contract v1\n")
    (pack_dir / "fixtures" / "sample.json").write_bytes(b'{"ok":true}\n')

    def write_manifest() -> None:
        rels = sorted(
            p.relative_to(pack_dir).as_posix()
            for p in pack_dir.rglob("*")
            if p.is_file() and p.name != vendor_contract.MANIFEST_NAME
        )
        lines = "".join(
            f"{hashlib.sha256((pack_dir / r).read_bytes()).hexdigest()}"
            f"  {r}\n"
            for r in rels
        )
        (pack_dir / vendor_contract.MANIFEST_NAME).write_text(
            lines, encoding="utf-8"
        )

    write_manifest()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    _git_run(repo, "add", ".")
    _git_run(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "initial pack",
    )
    commit1 = _git_run(repo, "rev-parse", "HEAD")

    (pack_dir / "README.md").write_bytes(b"contract v1 updated\n")
    write_manifest()
    _git_run(repo, "add", ".")
    _git_run(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "second pack revision",
    )
    commit2 = _git_run(repo, "rev-parse", "HEAD")
    return repo, pack_rel, commit1, commit2


def test_check_origin_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core Task 05 test: origin 3-way check, TOCTOU swap, schema, evidence."""
    # 1. Vendored pack local verification
    source_meta = c5_reader.verify_vendored_pack(PACK_DIR)
    assert source_meta["repo"] == "Phytomni-Bot"
    assert source_meta["path"] == "docs/contracts/bot-run-config/v1"
    assert source_meta["schema_version"] == 1
    assert len(source_meta["commit"]) == 40

    # 2. 3-way origin verification against synthetic git repo
    repo, pack_rel, commit1, commit2 = _make_git_contract_repo(tmp_path)
    vendored = tmp_path / "vendored" / "v1"
    vendor_contract.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=vendored,
    )
    verified_src = c5_reader.verify_vendored_pack(vendored, source_repo=repo)
    assert verified_src["commit"] == commit1

    # Wrong commit SHA in SOURCE.json fails 3-way check even if local intact
    wrong_commit_dir = _copy_case(vendored, tmp_path / "wrong_commit")
    src_obj = _load_json(wrong_commit_dir / "SOURCE.json")
    src_obj["commit"] = commit2
    (wrong_commit_dir / "SOURCE.json").write_text(
        json.dumps(src_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(c5_reader.ReaderError) as exc_origin:
        c5_reader.verify_vendored_pack(wrong_commit_dir, source_repo=repo)
    assert exc_origin.value.code == "origin_mismatch"
    assert exc_origin.value.__cause__ is None

    # Resealed vendored pack with tampered content fails 3-way check
    resealed_v = _copy_case(vendored, tmp_path / "resealed_vendored")
    (resealed_v / "README.md").write_bytes(b"tampered readme\n")
    rels = sorted(
        p.relative_to(resealed_v).as_posix()
        for p in resealed_v.rglob("*")
        if p.is_file() and p.name not in {"MANIFEST.sha256", "SOURCE.json"}
    )
    manifest_text = "".join(
        f"{hashlib.sha256((resealed_v / r).read_bytes()).hexdigest()}  {r}\n"
        for r in rels
    )
    (resealed_v / "MANIFEST.sha256").write_text(
        manifest_text, encoding="utf-8"
    )
    src_resealed = _load_json(resealed_v / "SOURCE.json")
    src_resealed["manifest_sha256"] = audit_common.sha256_bytes(
        (resealed_v / "MANIFEST.sha256").read_bytes()
    )
    (resealed_v / "SOURCE.json").write_text(
        json.dumps(src_resealed, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(c5_reader.ReaderError) as exc_resealed_v:
        c5_reader.verify_vendored_pack(resealed_v, source_repo=repo)
    assert exc_resealed_v.value.code == "origin_mismatch"

    # 3. Valid batch read & independently reviewed rows check
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))
    expected = _load_json(exp_dir / "expected.json")

    pack = c5_reader.read_batch(case_src, reg, assigned)
    got = tuple(
        {
            "run_id": r["run_id"],
            "effective_config_digest": r["effective_config_digest"],
            "run_receipt_digest": r["run_receipt_digest"],
        }
        for r in c5_reader.verify_receipts(pack)
    )
    independently_reviewed_rows = tuple(
        {
            "run_id": run_id,
            "effective_config_digest": digests["effective_config_digest"],
            "run_receipt_digest": digests["run_receipt_digest"],
        }
        for run_id, digests in sorted(expected["run_digests"].items())
    )
    assert got == independently_reviewed_rows

    # 4. Bad runs[0].run_id -> exact (code, path) == invalid_format
    bad_run_dir = _copy_case(case_src, tmp_path / "bad_run_id")
    bad_reg = copy.deepcopy(reg)
    run_rows = [
        json.loads(ln)
        for ln in (bad_run_dir / "runs.jsonl").read_text("utf-8").splitlines()
    ]
    canary_val = "CANARY_SECRET_BAD_ID_!@#"
    run_rows[0]["run_id"] = canary_val
    _write_jsonl_and_reseal(bad_run_dir, "runs.jsonl", run_rows, bad_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_bad_run:
        c5_reader.read_batch(bad_run_dir, bad_reg, assigned)
    err = exc_bad_run.value
    assert (err.code, err.path) == ("invalid_format", "runs[0].run_id")
    assert canary_val not in str(err)
    assert err.__cause__ is None

    # 5. Mid-read TOCTOU file swap: single bounded read never re-opens disk
    toctou_dir = _copy_case(case_src, tmp_path / "toctou_swap")
    swapped_marker = b'{"SWAPPED_CANARY_DISK_BYTES":true}\n'
    did_swap = False
    orig_load = audit_common.load_strict_json_bytes

    def swapping_loader(data: bytes) -> Any:
        nonlocal did_swap
        if not did_swap:
            did_swap = True
            # Swap files on disk right after single bounded read finishes
            (toctou_dir / "runs.jsonl").write_bytes(swapped_marker)
            (toctou_dir / "scenarios.jsonl").write_bytes(swapped_marker)
            (toctou_dir / "manifest.json").write_bytes(swapped_marker)
        return orig_load(data)

    monkeypatch.setattr(
        audit_common, "load_strict_json_bytes", swapping_loader
    )
    pack_after_swap = c5_reader.read_batch(toctou_dir, reg, assigned)
    assert did_swap is True
    serialized_pack = (
        c5_digests.canonical_jsonl_bytes(pack_after_swap.runs)
        + c5_digests.canonical_jsonl_bytes(pack_after_swap.scenarios)
    )
    swapped_bytes_consumed = (
        len(swapped_marker)
        if b"SWAPPED_CANARY_DISK_BYTES" in serialized_pack
        else 0
    )
    assert swapped_bytes_consumed == 0
    assert pack_after_swap == pack
    assert len(pack_after_swap.runs) == 5

    # 6. Resealed entire pack rejected by out-of-band registration
    monkeypatch.undo()
    resealed_dir = _copy_case(case_src, tmp_path / "resealed_pack")
    scen_rows = [
        json.loads(ln)
        for ln in (resealed_dir / "scenarios.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    scen_rows[0]["question_id"] = "q-tampered"
    (resealed_dir / "scenarios.jsonl").write_bytes(_canonical_jsonl(scen_rows))
    _reseal_pack(resealed_dir)  # Intentionally do NOT update external reg
    with pytest.raises(c5_reader.ReaderError) as exc_reseal:
        c5_reader.read_batch(resealed_dir, reg, assigned)
    assert exc_reseal.value.code == "digest_mismatch"
    assert exc_reseal.value.path == "registration.manifest_sha256"

    # 7. Legacy spellings & missing key & valid missing_evidence distinction
    for legacy_key in ("item_id", "configured_model", "keyword"):
        leg_dir = _copy_case(case_src, tmp_path / f"legacy_{legacy_key}")
        leg_reg = copy.deepcopy(reg)
        r_rows = [
            json.loads(ln)
            for ln in (leg_dir / "runs.jsonl").read_text("utf-8").splitlines()
        ]
        r_rows[0][legacy_key] = "legacy-val"
        _write_jsonl_and_reseal(leg_dir, "runs.jsonl", r_rows, leg_reg)
        with pytest.raises(c5_reader.ReaderError) as exc_leg:
            c5_reader.read_batch(leg_dir, leg_reg, assigned)
        assert exc_leg.value.code == "invalid_format"
        assert exc_leg.value.path == f"runs[0].{legacy_key}"

    miss_dir = _copy_case(case_src, tmp_path / "missing_key")
    miss_reg = copy.deepcopy(reg)
    r_rows = [
        json.loads(ln)
        for ln in (miss_dir / "runs.jsonl").read_text("utf-8").splitlines()
    ]
    del r_rows[0]["requested_config"]
    _write_jsonl_and_reseal(miss_dir, "runs.jsonl", r_rows, miss_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_miss:
        c5_reader.read_batch(miss_dir, miss_reg, assigned)
    assert exc_miss.value.code == "invalid_format"
    assert exc_miss.value.path == "runs[0].requested_config"

    # Valid pack with missing_evidence_reasons parses cleanly & distinguishes
    # missing_evidence from unverified and outer-invalid.
    ev_dir = _copy_case(case_src, tmp_path / "valid_missing_ev")
    ev_reg = copy.deepcopy(reg)
    r_rows = [
        json.loads(ln)
        for ln in (ev_dir / "runs.jsonl").read_text("utf-8").splitlines()
    ]
    children_all = (
        [
            json.loads(ln)
            for ln in (ev_dir / "stages.jsonl").read_text("utf-8").splitlines()
            if ln
        ]
        + [
            json.loads(ln)
            for ln in (ev_dir / "work_units.jsonl")
            .read_text("utf-8")
            .splitlines()
            if ln
        ]
        + [
            json.loads(ln)
            for ln in (ev_dir / "attempts.jsonl")
            .read_text("utf-8")
            .splitlines()
            if ln
        ]
        + [
            json.loads(ln)
            for ln in (ev_dir / "events.jsonl").read_text("utf-8").splitlines()
            if ln
        ]
    )
    r_rows[0]["missing_evidence_reasons"] = ["provider_seed_absent"]
    r_rows[0]["run_receipt_digest"] = c5_digests.run_receipt_digest(
        r_rows[0], tuple(children_all)
    )
    _write_jsonl_and_reseal(ev_dir, "runs.jsonl", r_rows, ev_reg)
    ev_pack = c5_reader.read_batch(ev_dir, ev_reg, assigned)
    ev_receipts = c5_reader.verify_receipts(ev_pack)
    by_run = {row["run_id"]: row for row in ev_receipts}
    assert by_run["run-01"]["receipt_verified"] is True
    assert by_run["run-01"]["material_verification"] == "unverified"
    assert by_run["run-01"]["evidence_status"] == "missing_evidence"
    assert by_run["run-01"]["missing_evidence_reasons"] == (
        "provider_seed_absent",
    )
    assert by_run["run-02"]["evidence_status"] == "unverified"


@pytest.mark.parametrize(
    "case_dir", VALID_CASES, ids=[p.name for p in VALID_CASES]
)
def test_all_vendored_valid_contract_vectors(case_dir: Path) -> None:
    """Every vendored valid vector passes read_batch, digests, & assertions."""
    exp_dir = PACK_DIR / "expected" / case_dir.name
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))
    expected = _load_json(exp_dir / "expected.json")
    assert expected["valid"] is True

    pack = c5_reader.read_batch(case_dir, reg, assigned)
    assert len(pack.scenarios) == expected["scenario_count"]
    receipts = c5_reader.verify_receipts(pack)
    by_run = {r["run_id"]: r for r in receipts if r["run_id"] is not None}
    assert set(by_run) == set(expected["run_digests"])

    for run_id, exp_digests in expected["run_digests"].items():
        rec = by_run[run_id]
        assert rec["receipt_verified"] is True
        assert (
            rec["effective_config_digest"]
            == exp_digests["effective_config_digest"]
        )
        assert rec["run_receipt_digest"] == exp_digests["run_receipt_digest"]
        assert rec["material_verification"] == "unverified"

    assertions = expected.get("assertions", {})
    if "empty_tables" in assertions:
        files_by_path = {f["path"]: f for f in pack.manifest["files"]}
        for fname in assertions["empty_tables"]:
            assert files_by_path[fname]["row_count"] == 0
            assert files_by_path[fname]["byte_length"] == 0
            assert files_by_path[fname]["sha256"] == c5_reader.EMPTY_SHA256
    if "not_run_cell_id" in assertions:
        target_cid = assertions["not_run_cell_id"]
        not_run_rows = [r for r in receipts if r["cell_id"] == target_cid]
        assert len(not_run_rows) == 1
        assert not_run_rows[0]["run_id"] is None
        assert not_run_rows[0]["evidence_status"] == "not_run"
    if "s21_unicode_visible_input" in assertions:
        vis = assertions["s21_unicode_visible_input"]
        run_01 = next(
            r for r in pack.runs if r["run_id"] == assertions["s21_run_id"]
        )
        in_dig = c5_digests.input_digest(vis)
        assert in_dig == run_01["input_digest"]
        rev_vis = copy.deepcopy(vis)
        rev_vis["materials"] = list(reversed(rev_vis["materials"]))
        assert c5_digests.input_digest(rev_vis) != in_dig
    if "s22_equal_effective_distinct_receipt" in assertions:
        r_a, r_b = assertions["s22_equal_effective_distinct_receipt"]
        assert (
            by_run[r_a]["effective_config_digest"]
            == by_run[r_b]["effective_config_digest"]
        )
        assert (
            by_run[r_a]["run_receipt_digest"]
            != by_run[r_b]["run_receipt_digest"]
        )
    if "s8_same_requested_distinct_effective" in assertions:
        r_a, r_b = assertions["s8_same_requested_distinct_effective"]
        run_map = {r["run_id"]: r for r in pack.runs}
        assert run_map[r_a]["requested_config"] == run_map[r_b][
            "requested_config"
        ]
        assert (
            by_run[r_a]["effective_config_digest"]
            != by_run[r_b]["effective_config_digest"]
        )
    if "advice_turn_id" in assertions:
        adv = next(
            t
            for t in pack.turns
            if t["turn_id"] == assertions["advice_turn_id"]
        )
        assert adv["dispatched"] is False
        assert adv["delivered_run_id"] is None
    if "not_reached_stage_id" in assertions:
        st = next(
            s
            for s in pack.stages
            if s["stage_id"] == assertions["not_reached_stage_id"]
        )
        assert st["stage_status"] == "not_reached"
        assert st["stage_output_digest"] is None
    if "supplement_turn_id" in assertions:
        sturn = next(
            t
            for t in pack.turns
            if t["turn_id"] == assertions["supplement_turn_id"]
        )
        srun = next(
            r
            for r in pack.runs
            if r["run_id"] == assertions["supplement_run_id"]
        )
        assert sturn["supplement_count"] >= 1
        assert sturn["input_digest"] == srun["input_digest"]
        assert sturn["latest_input_digest"] != sturn["input_digest"]
    if "distinct_roles" in assertions:
        attempt_roles = {a["role_key"] for a in pack.attempts}
        for role in assertions["distinct_roles"]:
            assert role in attempt_roles
    if "hit_only_role" in assertions:
        attempt_roles = {a["role_key"] for a in pack.attempts}
        event_roles = {e["role_key"] for e in pack.events if e["role_key"]}
        assert assertions["hit_only_role"] not in attempt_roles
        assert assertions["hit_only_role"] in event_roles
    if "empty_stream_id" in assertions:
        wm = next(
            w
            for w in pack.manifest["stream_watermarks"]
            if w["stream_id"] == assertions["empty_stream_id"]
        )
        assert wm["last_seq"] == 0
    witness_file = exp_dir / "witness.json"
    if witness_file.exists():
        w_bytes = witness_file.read_bytes()
        w_doc = _load_json(witness_file)
        assert (
            audit_common.sha256_bytes(w_bytes)
            == pack.manifest["witness_manifest_sha256"]
        )
        assert w_doc["witness_ref"] == pack.manifest["witness_ref"]


@pytest.mark.parametrize(
    "case_dir", INVALID_CASES, ids=[p.name for p in INVALID_CASES]
)
def test_all_vendored_invalid_contract_vectors(case_dir: Path) -> None:
    """Every vendored invalid vector fails with exact expected code & path."""
    exp_dir = PACK_DIR / "expected" / case_dir.name
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))
    expected = _load_json(exp_dir / "expected.json")
    assert expected["valid"] is False

    with pytest.raises(c5_reader.ReaderError) as exc_info:
        c5_reader.read_batch(case_dir, reg, assigned)

    err = exc_info.value
    assert err.code == expected["expected_error_code"]
    assert err.path.startswith(expected["expected_error_path_prefix"])
    assert err.__cause__ is None


def test_vendored_vector_counts() -> None:
    assert len(VALID_CASES) == 4
    assert len(INVALID_CASES) == 11


def test_filesystem_security_symlinks_traversal_and_extras(
    tmp_path: Path,
) -> None:
    """Reject symlink dirs/files, traversal, extra files, missing files."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Symlink file inside batch dir
    sym_file_dir = _copy_case(case_src, tmp_path / "sym_file")
    outside = tmp_path / "outside_runs.jsonl"
    shutil.copyfile(sym_file_dir / "runs.jsonl", outside)
    (sym_file_dir / "runs.jsonl").unlink()
    (sym_file_dir / "runs.jsonl").symlink_to(outside)
    with pytest.raises(c5_reader.ReaderError) as exc_sf:
        c5_reader.read_batch(sym_file_dir, reg, assigned)
    assert exc_sf.value.code == "symlink_rejected"

    # Symlink batch directory
    real_dir = _copy_case(case_src, tmp_path / "real_batch")
    sym_dir = tmp_path / "sym_batch"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(c5_reader.ReaderError) as exc_sd:
        c5_reader.read_batch(sym_dir, reg, assigned)
    assert exc_sd.value.code == "symlink_rejected"

    # Path traversal in root
    trav_dir = Path(os.fspath(real_dir) + "/../real_batch")
    with pytest.raises(c5_reader.ReaderError) as exc_tr:
        c5_reader.read_batch(trav_dir, reg, assigned)
    assert exc_tr.value.code == "path_traversal"

    # Unknown extra file
    extra_dir = _copy_case(case_src, tmp_path / "extra_file")
    (extra_dir / "sneaky.jsonl").write_bytes(b"")
    with pytest.raises(c5_reader.ReaderError) as exc_ex:
        c5_reader.read_batch(extra_dir, reg, assigned)
    assert exc_ex.value.code == "unexpected_file"

    # Missing required file
    miss_dir = _copy_case(case_src, tmp_path / "missing_file")
    (miss_dir / "events.jsonl").unlink()
    with pytest.raises(c5_reader.ReaderError) as exc_mf:
        c5_reader.read_batch(miss_dir, reg, assigned)
    assert exc_mf.value.code == "file_integrity_mismatch"

    # Exceeding max_file_bytes bound
    with pytest.raises(c5_reader.ReaderError) as exc_big:
        c5_reader.read_batch(real_dir, reg, assigned, max_file_bytes=64)
    assert exc_big.value.code == "file_too_large"

    # Symlink / extra file inside vendored pack dir
    repo, pack_rel, commit1, _ = _make_git_contract_repo(tmp_path)
    v_dir = tmp_path / "v_sec"
    vendor_contract.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=v_dir,
    )
    (v_dir / "unlisted.txt").write_bytes(b"nope\n")
    with pytest.raises(c5_reader.ReaderError) as exc_vextra:
        c5_reader.verify_vendored_pack(v_dir)
    assert exc_vextra.value.code == "unlisted_file"
    (v_dir / "unlisted.txt").unlink()

    (v_dir / "link.txt").symlink_to(outside)
    with pytest.raises(c5_reader.ReaderError) as exc_vsym:
        c5_reader.verify_vendored_pack(v_dir)
    assert exc_vsym.value.code == "symlink_rejected"


def test_pre_open_swap_to_symlink_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swapping a file to a symlink before open is rejected via O_NOFOLLOW."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))
    work_dir = _copy_case(case_src, tmp_path / "race_sym")
    outside = tmp_path / "evil_runs.jsonl"
    outside.write_bytes(b'{"SWAPPED_SYMLINK":true}\n')

    real_open = os.open
    swapped = False

    def racing_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped
        if not swapped and path == "runs.jsonl":
            swapped = True
            target = work_dir / "runs.jsonl"
            target.unlink()
            target.symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(c5_reader.ReaderError) as exc_info:
        c5_reader.read_batch(work_dir, reg, assigned)
    assert exc_info.value.code == "symlink_rejected"


def test_redaction_of_unsafe_dynamic_keys_and_no_canary_echo(
    tmp_path: Path,
) -> None:
    """Unsafe dynamic keys are redacted to <key> and raw values never echo."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    work_dir = _copy_case(case_src, tmp_path / "unsafe_key")
    bad_reg = copy.deepcopy(reg)
    runs = [
        json.loads(ln)
        for ln in (work_dir / "runs.jsonl").read_text("utf-8").splitlines()
    ]
    unsafe_key = "SECRET_CANARY_KEY_999!"
    unsafe_val = "SECRET_CANARY_VALUE_888"
    runs[0][unsafe_key] = unsafe_val
    _write_jsonl_and_reseal(work_dir, "runs.jsonl", runs, bad_reg)

    with pytest.raises(c5_reader.ReaderError) as exc_info:
        c5_reader.read_batch(work_dir, bad_reg, assigned)
    err = exc_info.value
    assert (err.code, err.path) == ("invalid_format", "runs[0].<key>")
    assert unsafe_key not in str(err)
    assert unsafe_val not in str(err)
    assert err.__cause__ is None


def test_immutability_calendar_dates_and_receipt_attestation(
    tmp_path: Path,
) -> None:
    """Pack is deeply immutable, bad UTC dates fail, & attestation works."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    pack = c5_reader.read_batch(case_src, reg, assigned)
    with pytest.raises(TypeError):
        pack.manifest["batch_id"] = "mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        pack.runs[0]["run_id"] = "mutated"  # type: ignore[index]

    # Invalid calendar date Feb 30 rejected
    bad_ts_dir = _copy_case(case_src, tmp_path / "bad_ts")
    bad_reg = copy.deepcopy(reg)
    attempts = [
        json.loads(ln)
        for ln in (bad_ts_dir / "attempts.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    attempts[0]["started_ts"] = "2026-02-30T00:00:00.000Z"
    _write_jsonl_and_reseal(bad_ts_dir, "attempts.jsonl", attempts, bad_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_ts:
        c5_reader.read_batch(bad_ts_dir, bad_reg, assigned)
    assert exc_ts.value.code == "invalid_format"
    assert exc_ts.value.path == "attempts[0].started_ts"

    # Synthetic run stays evidence_status='unverified' even when attested,
    # while observed run with matching attestation becomes 'verified'.
    r0 = pack.runs[0]
    attest = {
        f"{r0['cell_id']}:{r0['run_id']}:input": r0["input_digest"],
        f"{r0['cell_id']}:{r0['run_id']}:output": r0["output_digest"],
    }
    res = c5_reader.verify_receipts(pack, attested_digests=attest)
    by_run = {r["run_id"]: r for r in res}
    assert by_run[r0["run_id"]]["material_verification"] == "verified"
    assert by_run[r0["run_id"]]["evidence_status"] == "unverified"

    # Tampered attestation digest raises digest_mismatch
    bad_attest = {f"{r0['cell_id']}:{r0['run_id']}:input": "0" * 64}
    with pytest.raises(c5_reader.ReaderError) as exc_att:
        c5_reader.verify_receipts(pack, attested_digests=bad_attest)
    assert exc_att.value.code == "digest_mismatch"


def test_digests_helpers_and_stdlib_only_import() -> None:
    """Verify standalone digest helpers and python -S import."""
    assert (
        c5_digests.context_digest([])
        == "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    )
    sec1 = c5_digests.stage_section_digest("stage-a", ["a" * 64, "b" * 64])
    sec2 = c5_digests.stage_section_digest("stage-a", ["b" * 64, "a" * 64])
    assert sec1 != sec2
    tpl_d = c5_digests.prompt_templates_digest(
        [{"template_id": "tpl-1", "sha256": "a" * 64}]
    )
    assert len(tpl_d) == 64
    assert c5_digests.assigned_cell_set_digest(["cell-02", "cell-01"]) == (
        c5_digests.assigned_cell_set_digest(["cell-01", "cell-02", "cell-01"])
    )
    assert c5_digests.canonical_jsonl_bytes(()) == b""

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import scripts.c5_reader, scripts.c5_digests; "
                "assert scripts.c5_reader.SCHEMA_VERSION == 1"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_git_origin_rejects_non_regular_mode(tmp_path: Path) -> None:
    """3-way origin verification rejects git commits containing symlinks."""
    repo, pack_rel, commit1, _ = _make_git_contract_repo(tmp_path)
    vendored = tmp_path / "v_norm"
    vendor_contract.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=vendored,
    )
    # Add a symlink in the git repo and commit it
    pack_in_repo = repo / pack_rel
    (pack_in_repo / "sym.txt").symlink_to("README.md")
    _git_run(repo, "add", ".")
    _git_run(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "add symlink in pack",
    )
    sym_commit = _git_run(repo, "rev-parse", "HEAD")
    src = _load_json(vendored / "SOURCE.json")
    src["commit"] = sym_commit
    (vendored / "SOURCE.json").write_text(
        json.dumps(src, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(c5_reader.ReaderError) as exc_info:
        c5_reader.verify_vendored_pack(vendored, source_repo=repo)
    assert exc_info.value.code == "origin_mismatch"
    assert exc_info.value.path == "source.path"


def test_framing_bool_coercion_and_registration_mismatches(
    tmp_path: Path,
) -> None:
    """Reject bad JSONL framing, bool-as-int/float, and reg mismatch."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Registration field mismatch
    for field, bad_val in (
        ("experiment_id", "exp-wrong"),
        ("batch_id", "batch-wrong"),
        ("observation_id", "obs-wrong"),
        ("batch_revision", 2),
    ):
        bad_reg = copy.deepcopy(reg)
        bad_reg[field] = bad_val
        with pytest.raises(c5_reader.ReaderError) as exc_reg:
            c5_reader.read_batch(case_src, bad_reg, assigned)
        assert exc_reg.value.code == "registration_mismatch"
        assert exc_reg.value.path == f"manifest.{field}"

    # JSONL framing errors: CRLF, missing trailing LF, blank line, BOM
    orig_scen = (case_src / "scenarios.jsonl").read_bytes()
    for label, mutated_bytes in (
        ("crlf", orig_scen.replace(b"\n", b"\r\n")),
        ("no_lf", orig_scen[:-1]),
        ("blank_line", orig_scen + b"\n"),
        ("bom", b"\xef\xbb\xbf" + orig_scen),
    ):
        fdir = _copy_case(case_src, tmp_path / f"frame_{label}")
        freg = copy.deepcopy(reg)
        (fdir / "scenarios.jsonl").write_bytes(mutated_bytes)
        _reseal_pack(fdir, update_registration=freg)
        with pytest.raises(c5_reader.ReaderError) as exc_fr:
            c5_reader.read_batch(fdir, freg, assigned)
        assert exc_fr.value.code == "invalid_format"

    # Duplicate key inside JSONL row
    dup_dir = _copy_case(case_src, tmp_path / "dup_json_key")
    dup_reg = copy.deepcopy(reg)
    dup_line = orig_scen.replace(b'{"arm_id":', b'{"arm_id":"x","arm_id":', 1)
    (dup_dir / "scenarios.jsonl").write_bytes(dup_line)
    _reseal_pack(dup_dir, update_registration=dup_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_dup:
        c5_reader.read_batch(dup_dir, dup_reg, assigned)
    assert exc_dup.value.code == "invalid_format"
    assert exc_dup.value.path == "scenarios[0]"

    # Bool-as-float in generation_params.temperature
    bf_dir = _copy_case(case_src, tmp_path / "bool_float")
    bf_reg = copy.deepcopy(reg)
    atts = [
        json.loads(ln)
        for ln in (bf_dir / "attempts.jsonl").read_text("utf-8").splitlines()
    ]
    atts[0]["generation_params"]["temperature"] = True
    _write_jsonl_and_reseal(bf_dir, "attempts.jsonl", atts, bf_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_bf:
        c5_reader.read_batch(bf_dir, bf_reg, assigned)
    assert (exc_bf.value.code, exc_bf.value.path) == (
        "invalid_format",
        "attempts[0].generation_params.temperature",
    )

    # Bool-as-int in turns[0].turn_seq
    bi_dir = _copy_case(case_src, tmp_path / "bool_int")
    bi_reg = copy.deepcopy(reg)
    turns = [
        json.loads(ln)
        for ln in (bi_dir / "turns.jsonl").read_text("utf-8").splitlines()
    ]
    turns[0]["turn_seq"] = True
    _write_jsonl_and_reseal(bi_dir, "turns.jsonl", turns, bi_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_bi:
        c5_reader.read_batch(bi_dir, bi_reg, assigned)
    assert (exc_bi.value.code, exc_bi.value.path) == (
        "invalid_format",
        "turns[0].turn_seq",
    )


def test_cross_table_dags_and_stream_edge_cases(tmp_path: Path) -> None:
    """Verify substitution/call cycles, stream gaps, and assigned mismatch."""
    case_src = PACK_DIR / "fixtures" / "valid" / "role_separation_and_witness"
    exp_dir = PACK_DIR / "expected" / "role_separation_and_witness"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Assigned cell mismatch
    with pytest.raises(c5_reader.ReaderError) as exc_asg:
        c5_reader.read_batch(case_src, reg, ({"cell_id": "cell-01"},))
    assert exc_asg.value.code == "assigned_cell_mismatch"

    # Substitution cycle between unit-01 and unit-02
    sub_dir = _copy_case(case_src, tmp_path / "sub_cycle")
    sub_reg = copy.deepcopy(reg)
    wus = [
        json.loads(ln)
        for ln in (sub_dir / "work_units.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    wus[0]["selected_output_status"] = "draft_substituted"
    wus[0]["substitution_source_unit_id"] = "unit-02"
    wus[0]["substitution_reason"] = "fallback_draft"
    wus[1]["selected_output_status"] = "draft_substituted"
    wus[1]["substitution_source_unit_id"] = "unit-01"
    wus[1]["substitution_reason"] = "fallback_draft"
    _write_jsonl_and_reseal(sub_dir, "work_units.jsonl", wus, sub_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_sub:
        c5_reader.read_batch(sub_dir, sub_reg, assigned)
    assert exc_sub.value.code == "substitution_cycle"
    assert exc_sub.value.path.endswith(".substitution_source_unit_id")

    # Call cycle (self-parent call)
    call_dir = _copy_case(case_src, tmp_path / "call_cycle")
    call_reg = copy.deepcopy(reg)
    atts = [
        json.loads(ln)
        for ln in (call_dir / "attempts.jsonl").read_text("utf-8").splitlines()
    ]
    atts[0]["parent_call_id"] = atts[0]["call_id"]
    _write_jsonl_and_reseal(call_dir, "attempts.jsonl", atts, call_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_call:
        c5_reader.read_batch(call_dir, call_reg, assigned)
    assert exc_call.value.code == "call_cycle"
    assert exc_call.value.path == "attempts[0].parent_call_id"

    # Stream missing tail (watermark last_seq > actual events)
    tail_dir = _copy_case(case_src, tmp_path / "stream_tail")
    tail_reg = copy.deepcopy(reg)
    mf = _load_json(tail_dir / "manifest.json")
    mf["stream_watermarks"][0]["last_seq"] = 4
    mb = audit_common.canonical_json_bytes(mf) + b"\n"
    (tail_dir / "manifest.json").write_bytes(mb)
    tail_reg["manifest_sha256"] = audit_common.sha256_bytes(mb)
    with pytest.raises(c5_reader.ReaderError) as exc_tail:
        c5_reader.read_batch(tail_dir, tail_reg, assigned)
    assert (exc_tail.value.code, exc_tail.value.path) == (
        "stream_seq_gap",
        "manifest.stream_watermarks[0].last_seq",
    )

    # Same-stream causal order violation (evt-01 references evt-02)
    ord_dir = _copy_case(case_src, tmp_path / "causal_order")
    ord_reg = copy.deepcopy(reg)
    evs = [
        json.loads(ln)
        for ln in (ord_dir / "events.jsonl").read_text("utf-8").splitlines()
    ]
    evs[0]["causal_refs"] = ["evt-02"]
    evs[1]["causal_refs"] = []
    _write_jsonl_and_reseal(ord_dir, "events.jsonl", evs, ord_reg)
    with pytest.raises(c5_reader.ReaderError) as exc_ord:
        c5_reader.read_batch(ord_dir, ord_reg, assigned)
    assert (exc_ord.value.code, exc_ord.value.path) == (
        "causal_order_violation",
        "events[0].causal_refs",
    )


def test_verify_receipts_observed_verified_unmatched_and_tamper(
    tmp_path: Path,
) -> None:
    """Distinguish verified observed, unmatched, missing_evidence, & tamper."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Make cell-01 run-01 'observed', cell-02 run-02 have child missing
    # evidence in generation_params, and cell-03 run-03 have
    # non_attributable_reasons.
    obs_dir = _copy_case(case_src, tmp_path / "obs_pack")
    obs_reg = copy.deepcopy(reg)
    runs = [
        json.loads(ln)
        for ln in (obs_dir / "runs.jsonl").read_text("utf-8").splitlines()
    ]
    stages = [
        json.loads(ln)
        for ln in (obs_dir / "stages.jsonl").read_text("utf-8").splitlines()
    ]
    wus = [
        json.loads(ln)
        for ln in (obs_dir / "work_units.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    atts = [
        json.loads(ln)
        for ln in (obs_dir / "attempts.jsonl").read_text("utf-8").splitlines()
    ]
    evs = [
        json.loads(ln)
        for ln in (obs_dir / "events.jsonl").read_text("utf-8").splitlines()
    ]
    runs[0]["observation_mode"] = "observed"
    for att in atts:
        if att["run_id"] == "run-02":
            att["generation_params"]["missing_evidence_reasons"] = [
                "top_p_absent"
            ]
    runs[2]["observation_mode"] = "observed"
    runs[2]["non_attributable_reasons"] = ["provider_drift"]
    all_children = tuple(stages + wus + atts + evs)
    for r in runs:
        r["effective_config_digest"] = c5_digests.effective_config_digest(
            r, all_children
        )
        r["run_receipt_digest"] = c5_digests.run_receipt_digest(
            r, all_children
        )
    (obs_dir / "attempts.jsonl").write_bytes(_canonical_jsonl(atts))
    _write_jsonl_and_reseal(obs_dir, "runs.jsonl", runs, obs_reg)

    pack = c5_reader.read_batch(obs_dir, obs_reg, assigned)
    attest = {
        f"{r['cell_id']}:{r['run_id']}:input": r["input_digest"]
        for r in pack.runs
    }
    attest.update(
        {
            f"{r['cell_id']}:{r['run_id']}:output": r["output_digest"]
            for r in pack.runs
            if r["output_digest"] is not None
        }
    )
    receipts = {r["run_id"]: r for r in c5_reader.verify_receipts(
        pack, attested_digests=attest
    )}
    assert receipts["run-01"]["evidence_status"] == "verified"
    assert receipts["run-01"]["material_verification"] == "verified"
    assert receipts["run-02"]["evidence_status"] == "missing_evidence"
    assert receipts["run-02"]["missing_evidence_reasons"] == ("top_p_absent",)
    assert receipts["run-03"]["evidence_status"] == "unverified"

    # Unmatched scenario (terminal with zero runs)
    unmatched_pack = c5_reader.Pack(
        manifest=pack.manifest,
        scenarios=(pack.scenarios[0],),
        turns=(),
        runs=(),
        stages=(),
        work_units=(),
        attempts=(),
        events=(),
    )
    um_rows = c5_reader.verify_receipts(unmatched_pack)
    assert len(um_rows) == 1
    assert um_rows[0]["evidence_status"] == "unmatched"
    assert um_rows[0]["receipt_verified"] is False

    # Manually tampered Pack passed directly to verify_receipts fails
    bad_run = dict(pack.runs[0])
    bad_run["run_receipt_digest"] = "0" * 64
    tampered_pack = c5_reader.Pack(
        manifest=pack.manifest,
        scenarios=pack.scenarios,
        turns=pack.turns,
        runs=(bad_run, *pack.runs[1:]),
        stages=pack.stages,
        work_units=pack.work_units,
        attempts=pack.attempts,
        events=pack.events,
    )
    with pytest.raises(c5_reader.ReaderError) as exc_tamp:
        c5_reader.verify_receipts(tampered_pack)
    assert exc_tamp.value.code == "digest_mismatch"
    assert exc_tamp.value.path == "runs[0].run_receipt_digest"


def test_effective_config_digest_invariance_and_role_swap() -> None:
    """Verify shuffle/volatile invariance and role-swap/access sensitivity."""
    case_src = PACK_DIR / "fixtures" / "valid" / "role_separation_and_witness"
    exp_dir = PACK_DIR / "expected" / "role_separation_and_witness"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))
    pack = c5_reader.read_batch(case_src, reg, assigned)

    run = dict(pack.runs[0])
    children = list(
        pack.stages + pack.work_units + pack.attempts + pack.events
    )
    base_eff = c5_digests.effective_config_digest(run, children)
    base_rcpt = c5_digests.run_receipt_digest(run, children)

    # Shuffling children preserves both digests
    assert (
        c5_digests.effective_config_digest(run, list(reversed(children)))
        == base_eff
    )
    assert (
        c5_digests.run_receipt_digest(run, list(reversed(children)))
        == base_rcpt
    )

    # Changing volatile fields keeps effective_config_digest equal
    # while changing run_receipt_digest
    vol_run = dict(run)
    vol_run["requested_config"] = "cfg-aliased-other"
    vol_run["seed_requested"] = 999
    assert c5_digests.effective_config_digest(vol_run, children) == base_eff
    assert c5_digests.run_receipt_digest(vol_run, children) != base_rcpt

    # Swapping bound_model between critic and reviser changes effective digest
    swapped_children = [
        dict(c) if isinstance(c, dict) else {k: v for k, v in c.items()}
        for c in children
    ]
    critic = next(c for c in swapped_children if c.get("role_key") == "critic")
    reviser = next(
        c for c in swapped_children if c.get("role_key") == "reviser"
    )
    critic["bound_model"], reviser["bound_model"] = (
        reviser["bound_model"],
        critic["bound_model"],
    )
    assert (
        c5_digests.effective_config_digest(run, swapped_children) != base_eff
    )

    # Changing evidence_access_digest changes effective_config_digest
    acc_children = [
        {k: v for k, v in c.items()} for c in children
    ]
    stage0 = next(c for c in acc_children if "stage_key" in c)
    stage0["evidence_access_digest"] = "f" * 64
    assert c5_digests.effective_config_digest(run, acc_children) != base_eff


def test_duplicate_paths_in_manifest_and_vendored_manifest(
    tmp_path: Path,
) -> None:
    """Reject duplicate path in manifest.files and in MANIFEST.sha256."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Duplicate path in manifest.files (8 entries)
    dup8_dir = _copy_case(case_src, tmp_path / "dup_mf_8")
    dup8_reg = copy.deepcopy(reg)
    mf = _load_json(dup8_dir / "manifest.json")
    mf["files"].append(dict(mf["files"][0]))
    mb = audit_common.canonical_json_bytes(mf) + b"\n"
    (dup8_dir / "manifest.json").write_bytes(mb)
    dup8_reg["manifest_sha256"] = audit_common.sha256_bytes(mb)
    with pytest.raises(c5_reader.ReaderError) as exc_d8:
        c5_reader.read_batch(dup8_dir, dup8_reg, assigned)
    assert (exc_d8.value.code, exc_d8.value.path) == (
        "invalid_format",
        "manifest.files",
    )

    # Duplicate path in manifest.files (7 entries, replacing last with first)
    dup7_dir = _copy_case(case_src, tmp_path / "dup_mf_7")
    dup7_reg = copy.deepcopy(reg)
    mf7 = _load_json(dup7_dir / "manifest.json")
    mf7["files"][-1] = dict(mf7["files"][0])
    mb7 = audit_common.canonical_json_bytes(mf7) + b"\n"
    (dup7_dir / "manifest.json").write_bytes(mb7)
    dup7_reg["manifest_sha256"] = audit_common.sha256_bytes(mb7)
    with pytest.raises(c5_reader.ReaderError) as exc_d7:
        c5_reader.read_batch(dup7_dir, dup7_reg, assigned)
    assert (exc_d7.value.code, exc_d7.value.path) == (
        "invalid_format",
        "manifest.files",
    )

    # Duplicate relative path in vendored MANIFEST.sha256
    repo, pack_rel, commit1, _ = _make_git_contract_repo(tmp_path)
    v_dup = tmp_path / "v_dup_manifest"
    vendor_contract.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=v_dup,
    )
    orig_m = (v_dup / "MANIFEST.sha256").read_bytes()
    first_line = orig_m.split(b"\n", 1)[0] + b"\n"
    dup_m = orig_m + first_line
    (v_dup / "MANIFEST.sha256").write_bytes(dup_m)
    src_doc = _load_json(v_dup / "SOURCE.json")
    src_doc["manifest_sha256"] = audit_common.sha256_bytes(dup_m)
    (v_dup / "SOURCE.json").write_text(
        json.dumps(src_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(c5_reader.ReaderError) as exc_vm:
        c5_reader.verify_vendored_pack(v_dup)
    assert exc_vm.value.code == "duplicate_key"
    assert exc_vm.value.path == "manifest"


def test_ancestor_non_dir_bytes_path_and_fifo_no_hang(
    tmp_path: Path,
) -> None:
    """Non-dir ancestor != symlink, bytes path rejected, FIFO never hangs."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Regular file used as ancestor directory -> file_integrity_mismatch
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_bytes(b"plain file\n")
    with pytest.raises(c5_reader.ReaderError) as exc_nd:
        c5_reader.read_batch(reg_file / "child", reg, assigned)
    assert exc_nd.value.code == "file_integrity_mismatch"
    assert exc_nd.value.code != "symlink_rejected"

    # Raw bytes path and PathLike returning bytes -> invalid_format
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return os.fsencode(case_src)

    raw_bytes_root: Any = os.fsencode(case_src)
    with pytest.raises(c5_reader.ReaderError) as exc_bp1:
        c5_reader.read_batch(raw_bytes_root, reg, assigned)
    assert (exc_bp1.value.code, exc_bp1.value.path) == (
        "invalid_format",
        "root",
    )
    bytes_pathlike: Any = _BytesPath()
    with pytest.raises(c5_reader.ReaderError) as exc_bp2:
        c5_reader.read_batch(bytes_pathlike, reg, assigned)
    assert (exc_bp2.value.code, exc_bp2.value.path) == (
        "invalid_format",
        "root",
    )

    # FIFO replacing runs.jsonl is rejected immediately without blocking
    fifo_dir = _copy_case(case_src, tmp_path / "fifo_pack")
    (fifo_dir / "runs.jsonl").unlink()
    os.mkfifo(fifo_dir / "runs.jsonl")
    with pytest.raises(c5_reader.ReaderError) as exc_fifo:
        c5_reader.read_batch(fifo_dir, reg, assigned)
    assert exc_fifo.value.code == "file_integrity_mismatch"


def test_verify_receipts_output_and_cross_cell_attestation(
    tmp_path: Path,
) -> None:
    """Strict output absence rules, cross-cell isolation, alias conflicts."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    def _build_pack(
        dest: Path, mutator: Any
    ) -> c5_reader.Pack:
        wdir = _copy_case(case_src, dest)
        wreg = copy.deepcopy(reg)
        runs = [
            json.loads(ln)
            for ln in (wdir / "runs.jsonl").read_text("utf-8").splitlines()
        ]
        stages = [
            json.loads(ln)
            for ln in (wdir / "stages.jsonl").read_text("utf-8").splitlines()
        ]
        wus = [
            json.loads(ln)
            for ln in (wdir / "work_units.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        atts = [
            json.loads(ln)
            for ln in (wdir / "attempts.jsonl").read_text("utf-8").splitlines()
        ]
        evs = [
            json.loads(ln)
            for ln in (wdir / "events.jsonl").read_text("utf-8").splitlines()
        ]
        turns = [
            json.loads(ln)
            for ln in (wdir / "turns.jsonl").read_text("utf-8").splitlines()
        ]
        mutator(turns, runs, stages, wus, atts, evs)
        children = tuple(stages + wus + atts + evs)
        for r in runs:
            r["effective_config_digest"] = c5_digests.effective_config_digest(
                r, children
            )
            r["run_receipt_digest"] = c5_digests.run_receipt_digest(
                r, children
            )
        for fname, rows in (
            ("turns.jsonl", turns),
            ("runs.jsonl", runs),
            ("stages.jsonl", stages),
            ("work_units.jsonl", wus),
            ("attempts.jsonl", atts),
            ("events.jsonl", evs),
        ):
            (wdir / fname).write_bytes(_canonical_jsonl(rows))
        _reseal_pack(wdir, update_registration=wreg)
        return c5_reader.read_batch(wdir, wreg, assigned)

    # 1. output_digest=None with output_ref!=None stays unverified;
    #    output_digest=None with output_revision!=None stays unverified;
    #    output_digest=None with both None becomes verified when input attested
    def _mut_null_outputs(
        _t: Any, runs: Any, _s: Any, _w: Any, _a: Any, _e: Any
    ) -> None:
        for i in range(3):
            runs[i]["observation_mode"] = "observed"
        # run-01: output_digest None, output_ref still set
        runs[0]["output_digest"] = None
        runs[0]["output_revision"] = None
        # run-02: output_digest None, output_revision still set
        runs[1]["output_digest"] = None
        runs[1]["output_ref"] = None
        # run-03: truly absent output (all three None)
        runs[2]["output_digest"] = None
        runs[2]["output_ref"] = None
        runs[2]["output_revision"] = None

    null_pack = _build_pack(tmp_path / "null_out", _mut_null_outputs)
    attest_in = {
        f"{r['cell_id']}:{r['run_id']}:input": r["input_digest"]
        for r in null_pack.runs[:3]
    }
    res = {
        r["run_id"]: r
        for r in c5_reader.verify_receipts(
            null_pack, attested_digests=attest_in
        )
    }
    assert res["run-01"]["material_verification"] == "unverified"
    assert res["run-01"]["evidence_status"] == "unverified"
    assert res["run-02"]["material_verification"] == "unverified"
    assert res["run-02"]["evidence_status"] == "unverified"
    assert res["run-03"]["material_verification"] == "verified"
    assert res["run-03"]["evidence_status"] == "verified"

    # output_digest=None yet non-null output attestation raises digest_mismatch
    r0 = null_pack.runs[0]
    phantom_att = {
        f"{r0['cell_id']}:{r0['run_id']}:input": r0["input_digest"],
        f"{r0['cell_id']}:{r0['run_id']}:output": "a" * 64,
    }
    with pytest.raises(c5_reader.ReaderError) as exc_ph:
        c5_reader.verify_receipts(null_pack, attested_digests=phantom_att)
    assert (exc_ph.value.code, exc_ph.value.path) == (
        "digest_mismatch",
        "runs[0].output_digest",
    )

    # 2. Cross-cell same run_id isolation & conflicting alias keys
    def _mut_shared_run_id(
        turns: Any, runs: Any, stages: Any, wus: Any, atts: Any, evs: Any
    ) -> None:
        for r in runs[:2]:
            old_id = r["run_id"]
            cid = r["cell_id"]
            r["run_id"] = "run-shared"
            r["observation_mode"] = "observed"
            for t in turns:
                if t["cell_id"] == cid and t["delivered_run_id"] == old_id:
                    t["delivered_run_id"] = "run-shared"
            for col in (stages, wus, atts, evs):
                for item in col:
                    if item["cell_id"] == cid and item["run_id"] == old_id:
                        item["run_id"] = "run-shared"
                        if (
                            item.get("subject_kind") == "run"
                            and item.get("subject_id") == old_id
                        ):
                            item["subject_id"] = "run-shared"

    shared_pack = _build_pack(tmp_path / "shared_rid", _mut_shared_run_id)
    sr0, sr1 = shared_pack.runs[0], shared_pack.runs[1]
    assert sr0["run_id"] == sr1["run_id"] == "run-shared"

    # Bare run_id keys must NOT verify either cell
    bare_att = {
        "run-shared:input": sr0["input_digest"],
        "run-shared:output": sr0["output_digest"],
    }
    bare_res = {
        r["cell_id"]: r
        for r in c5_reader.verify_receipts(
            shared_pack, attested_digests=bare_att
        )
    }
    assert bare_res[sr0["cell_id"]]["material_verification"] == "unverified"
    assert bare_res[sr1["cell_id"]]["material_verification"] == "unverified"

    # Cell-scoped attestation verifies ONLY cell-01, NOT cell-02
    scoped_att = {
        f"{sr0['cell_id']}:run-shared:input": sr0["input_digest"],
        f"{sr0['cell_id']}:run-shared:output": sr0["output_digest"],
    }
    scoped_res = {
        r["cell_id"]: r
        for r in c5_reader.verify_receipts(
            shared_pack, attested_digests=scoped_att
        )
    }
    assert scoped_res[sr0["cell_id"]]["material_verification"] == "verified"
    assert scoped_res[sr0["cell_id"]]["evidence_status"] == "verified"
    assert scoped_res[sr1["cell_id"]]["material_verification"] == "unverified"

    # Conflicting output attestation keys (scoped vs output_ref) -> mismatch
    conflict_att = {
        f"{sr0['cell_id']}:run-shared:input": sr0["input_digest"],
        f"{sr0['cell_id']}:run-shared:output": sr0["output_digest"],
        sr0["output_ref"]: "0" * 64,
    }
    with pytest.raises(c5_reader.ReaderError) as exc_conf:
        c5_reader.verify_receipts(shared_pack, attested_digests=conflict_att)
    assert (exc_conf.value.code, exc_conf.value.path) == (
        "digest_mismatch",
        "runs[0].output_digest",
    )


def test_vendored_pack_hardening_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty MANIFEST, framing edges, empty subdir, max_file_bytes, utf8."""
    repo, pack_rel, commit1, _ = _make_git_contract_repo(tmp_path)
    base_v = tmp_path / "v_base"
    vendor_contract.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=base_v,
    )

    # max_file_bytes validation on verify_vendored_pack
    for bad_max in (True, 0, -1):
        with pytest.raises(c5_reader.ReaderError) as exc_mb:
            c5_reader.verify_vendored_pack(base_v, max_file_bytes=bad_max)
        assert (exc_mb.value.code, exc_mb.value.path) == (
            "invalid_format",
            "max_file_bytes",
        )

    # Stray empty subdirectory rejected
    empty_sub_v = _copy_case(base_v, tmp_path / "v_empty_subdir")
    (empty_sub_v / "stray_empty_dir").mkdir()
    with pytest.raises(c5_reader.ReaderError) as exc_es:
        c5_reader.verify_vendored_pack(empty_sub_v)
    assert exc_es.value.code == "unexpected_file"

    # Empty MANIFEST.sha256 rejected with malformed_manifest
    empty_m_v = _copy_case(base_v, tmp_path / "v_empty_manifest")
    (empty_m_v / "MANIFEST.sha256").write_bytes(b"")
    src = _load_json(empty_m_v / "SOURCE.json")
    src["manifest_sha256"] = c5_reader.EMPTY_SHA256
    (empty_m_v / "SOURCE.json").write_text(
        json.dumps(src, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(c5_reader.ReaderError) as exc_em:
        c5_reader.verify_vendored_pack(empty_m_v)
    assert (exc_em.value.code, exc_em.value.path) == (
        "malformed_manifest",
        "manifest",
    )

    # MANIFEST.sha256 framing: no trailing LF, CRLF, \u2028, blank line
    orig_m = (base_v / "MANIFEST.sha256").read_bytes()
    for label, bad_m in (
        ("no_lf", orig_m[:-1]),
        ("crlf", orig_m.replace(b"\n", b"\r\n")),
        ("u2028", orig_m + "\u2028\n".encode("utf-8")),
        ("blank", orig_m + b"\n"),
    ):
        fm_v = _copy_case(base_v, tmp_path / f"v_mf_{label}")
        (fm_v / "MANIFEST.sha256").write_bytes(bad_m)
        s = _load_json(fm_v / "SOURCE.json")
        s["manifest_sha256"] = audit_common.sha256_bytes(bad_m)
        (fm_v / "SOURCE.json").write_text(
            json.dumps(s, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with pytest.raises(c5_reader.ReaderError) as exc_fm:
            c5_reader.verify_vendored_pack(fm_v)
        assert (exc_fm.value.code, exc_fm.value.path) == (
            "invalid_format",
            "manifest",
        )

    # Non-UTF-8 bytes in git ls-tree wrapped as ReaderError origin_mismatch
    orig_run_git = c5_reader._run_git

    def _bad_utf8_git(r: Path, *args: str) -> bytes:
        if args and args[0] == "ls-tree":
            return b"100644 blob " + b"a" * 40 + b"\tdocs/\xff\xfe\x00"
        return orig_run_git(r, *args)

    monkeypatch.setattr(c5_reader, "_run_git", _bad_utf8_git)
    with pytest.raises(c5_reader.ReaderError) as exc_utf:
        c5_reader.verify_vendored_pack(base_v, source_repo=repo)
    assert (exc_utf.value.code, exc_utf.value.path) == (
        "origin_mismatch",
        "source.path",
    )
    assert exc_utf.value.__cause__ is None


def test_manifest_canonical_batch_revision_2_and_strict_json_edges(
    tmp_path: Path,
) -> None:
    """Manifest CRLF/canonical, batch_revision>1, NaN/Inf/surrogate edges."""
    case_src = PACK_DIR / "fixtures" / "valid" / "single_turn_2x2"
    exp_dir = PACK_DIR / "expected" / "single_turn_2x2"
    reg = _load_json(exp_dir / "registration.json")
    assigned = tuple(_load_json(exp_dir / "assigned.json"))

    # Manifest with CRLF rejected
    crlf_dir = _copy_case(case_src, tmp_path / "mf_crlf")
    crlf_reg = copy.deepcopy(reg)
    mf_raw = (crlf_dir / "manifest.json").read_bytes().replace(b"\n", b"\r\n")
    (crlf_dir / "manifest.json").write_bytes(mf_raw)
    crlf_reg["manifest_sha256"] = audit_common.sha256_bytes(mf_raw)
    with pytest.raises(c5_reader.ReaderError) as exc_mc:
        c5_reader.read_batch(crlf_dir, crlf_reg, assigned)
    assert (exc_mc.value.code, exc_mc.value.path) == (
        "invalid_format",
        "manifest",
    )

    # Pretty-printed non-canonical manifest.json rejected
    pretty_dir = _copy_case(case_src, tmp_path / "mf_pretty")
    pretty_reg = copy.deepcopy(reg)
    mf_obj = _load_json(pretty_dir / "manifest.json")
    pretty_bytes = (
        json.dumps(mf_obj, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (pretty_dir / "manifest.json").write_bytes(pretty_bytes)
    pretty_reg["manifest_sha256"] = audit_common.sha256_bytes(pretty_bytes)
    with pytest.raises(c5_reader.ReaderError) as exc_mp:
        c5_reader.read_batch(pretty_dir, pretty_reg, assigned)
    assert (exc_mp.value.code, exc_mp.value.path) == (
        "non_canonical_bytes",
        "manifest",
    )

    # Double trailing newline in manifest.json rejected
    dbl_dir = _copy_case(case_src, tmp_path / "mf_dbl_nl")
    dbl_reg = copy.deepcopy(reg)
    dbl_bytes = (dbl_dir / "manifest.json").read_bytes() + b"\n"
    (dbl_dir / "manifest.json").write_bytes(dbl_bytes)
    dbl_reg["manifest_sha256"] = audit_common.sha256_bytes(dbl_bytes)
    with pytest.raises(c5_reader.ReaderError) as exc_dn:
        c5_reader.read_batch(dbl_dir, dbl_reg, assigned)
    assert (exc_dn.value.code, exc_dn.value.path) == (
        "non_canonical_bytes",
        "manifest",
    )

    # batch_revision == 2 valid case & invalid variants
    def _make_rev2(
        name: str, overrides: dict[str, Any]
    ) -> tuple[Path, dict[str, Any]]:
        rdir = _copy_case(case_src, tmp_path / name)
        rreg = copy.deepcopy(reg)
        rreg["batch_revision"] = 2
        m = _load_json(rdir / "manifest.json")
        m.update(
            {
                "batch_revision": 2,
                "prior_manifest_sha256": reg["manifest_sha256"],
                "revision_reason": "reconcile_late_receipt",
                "revision_evidence_refs": ["rev-ev-01"],
                "changed_cell_ids": ["cell-01", "cell-02"],
            }
        )
        m.update(overrides)
        mb = audit_common.canonical_json_bytes(m) + b"\n"
        (rdir / "manifest.json").write_bytes(mb)
        rreg["manifest_sha256"] = audit_common.sha256_bytes(mb)
        return rdir, rreg

    ok_r2_dir, ok_r2_reg = _make_rev2("rev2_ok", {})
    ok_r2_pack = c5_reader.read_batch(ok_r2_dir, ok_r2_reg, assigned)
    assert ok_r2_pack.manifest["batch_revision"] == 2

    for name, overrides, exp_code, exp_path in (
        (
            "rev2_missing_prior",
            {"prior_manifest_sha256": None},
            "invalid_format",
            "manifest",
        ),
        (
            "rev2_unsorted",
            {"changed_cell_ids": ["cell-02", "cell-01"]},
            "unsorted_records",
            "manifest.changed_cell_ids[1]",
        ),
        (
            "rev2_dup",
            {"changed_cell_ids": ["cell-01", "cell-01"]},
            "duplicate_key",
            "manifest.changed_cell_ids[1]",
        ),
        (
            "rev2_oos",
            {"changed_cell_ids": ["cell-99"]},
            "assigned_cell_mismatch",
            "manifest.changed_cell_ids[0]",
        ),
    ):
        bdir, breg = _make_rev2(name, overrides)
        with pytest.raises(c5_reader.ReaderError) as exc_r2:
            c5_reader.read_batch(bdir, breg, assigned)
        assert (exc_r2.value.code, exc_r2.value.path) == (exp_code, exp_path)

    # Direct NaN, Infinity, and unpaired surrogate in JSONL -> safe ReaderError
    orig_atts = (case_src / "attempts.jsonl").read_bytes()
    for label, raw_mut in (
        (
            "nan",
            orig_atts.replace(b'"temperature":0.5', b'"temperature":NaN', 1),
        ),
        (
            "inf",
            orig_atts.replace(
                b'"temperature":0.5', b'"temperature":Infinity', 1
            ),
        ),
        (
            "surrogate",
            orig_atts.replace(
                b'"role_key":"generator"', b'"role_key":"gen\\uD800"', 1
            ),
        ),
    ):
        assert raw_mut != orig_atts, label
        sdir = _copy_case(case_src, tmp_path / f"strict_{label}")
        sreg = copy.deepcopy(reg)
        (sdir / "attempts.jsonl").write_bytes(raw_mut)
        _reseal_pack(sdir, update_registration=sreg)
        with pytest.raises(c5_reader.ReaderError) as exc_sj:
            c5_reader.read_batch(sdir, sreg, assigned)
        assert exc_sj.value.code == "invalid_format"
        assert exc_sj.value.path == "attempts[0]"
        assert exc_sj.value.__cause__ is None

    # c5_digests._to_plain rejects unpaired surrogate in mapping key
    with pytest.raises(ValueError, match="unpaired_surrogate") as exc_uk:
        c5_digests.context_digest([{"bad\ud800key": 1}])
    assert exc_uk.value.__cause__ is None

    # Malformed prompt_templates in direct Pack wraps ValueError -> ReaderError
    bad_stage = dict(ok_r2_pack.stages[0])
    bad_stage["prompt_templates"] = ({"bad_key": "x"},)
    bad_pack = c5_reader.Pack(
        manifest=ok_r2_pack.manifest,
        scenarios=ok_r2_pack.scenarios,
        turns=ok_r2_pack.turns,
        runs=ok_r2_pack.runs,
        stages=(bad_stage, *ok_r2_pack.stages[1:]),
        work_units=ok_r2_pack.work_units,
        attempts=ok_r2_pack.attempts,
        events=ok_r2_pack.events,
    )
    with pytest.raises(c5_reader.ReaderError) as exc_pt:
        c5_reader.verify_receipts(bad_pack)
    assert (exc_pt.value.code, exc_pt.value.path) == (
        "invalid_format",
        "stages[0].prompt_templates",
    )
    assert exc_pt.value.__cause__ is None
