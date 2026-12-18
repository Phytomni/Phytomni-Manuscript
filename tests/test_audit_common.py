"""Offline unit tests for shared audit primitives."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common


def test_module_imports_cleanly_under_python_dash_s():
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.audit_common as m; assert len(m.CANONICAL_STATUSES) == 10",
        ],
        cwd=audit_common.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_canonical_status_sets_are_exact():
    expected_all = {
        "measured",
        "verified",
        "measured_zero",
        "not_measured",
        "unverified",
        "truncated",
        "log_contaminated",
        "invalid_format",
        "unadjudicated",
        "unmatched",
    }
    expected_non_scorable = {
        "not_measured",
        "unverified",
        "truncated",
        "log_contaminated",
        "invalid_format",
        "unadjudicated",
        "unmatched",
    }
    assert audit_common.CANONICAL_STATUSES == expected_all
    assert audit_common.NON_SCORABLE_STATUSES == expected_non_scorable
    assert audit_common.NON_SCORABLE_STATUSES < audit_common.CANONICAL_STATUSES


def test_ensure_isolated_output_dir_allows_fresh_local_export_and_external_dir(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    in_repo_run = fake_repo / "local_exports" / "seedbench-audit" / "run-01"
    out = audit_common.ensure_isolated_output_dir(
        in_repo_run, topic="seedbench-audit", repo_root=fake_repo
    )
    assert out == in_repo_run and out.is_dir()

    external_run = tmp_path / "outside" / "run-01"
    out_ext = audit_common.ensure_isolated_output_dir(
        external_run, topic="seedbench-audit", repo_root=fake_repo, create=False
    )
    assert out_ext == external_run and not out_ext.exists()


@pytest.mark.parametrize("bad_topic", ["", "../escape", "a/b", "UpperCase", "has space", "-leading"])
def test_ensure_isolated_output_dir_rejects_invalid_topic(tmp_path, bad_topic):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    target = tmp_path / "out" / "run-01"
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(target, topic=bad_topic, repo_root=fake_repo)
    assert not target.exists()


def test_ensure_isolated_output_dir_rejects_repo_root_ancestors_wrong_subdir_and_topic_root(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    for candidate in (
        fake_repo,
        tmp_path,
        fake_repo / "Fig. 2" / "output",
        fake_repo / "local_exports",
        fake_repo / "local_exports" / "other-topic" / "run-01",
        fake_repo / "local_exports" / "my-topic",
        fake_repo / "local_exports" / "my-topic" / ".." / "other-topic" / "run-01",
    ):
        with pytest.raises(ValueError):
            audit_common.ensure_isolated_output_dir(candidate, topic="my-topic", repo_root=fake_repo)


def test_ensure_isolated_output_dir_rejects_nonempty_existing_file_and_input_or_protected_overlap(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "stale.tsv").write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(nonempty, topic="audit", repo_root=fake_repo)

    existing_file = tmp_path / "not_a_dir"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(existing_file, topic="audit", repo_root=fake_repo)

    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    input_file = input_dir / "data.tsv"
    input_file.write_text("a\n", encoding="utf-8")
    protected = tmp_path / "frozen"
    protected.mkdir()
    for bad in (input_dir, input_file, protected, protected / "nested"):
        with pytest.raises(ValueError):
            audit_common.ensure_isolated_output_dir(
                bad, topic="audit", input_paths=(input_file,), protected_dirs=(protected,), repo_root=fake_repo
            )
    sibling = input_dir / "fresh-run"
    assert (
        audit_common.ensure_isolated_output_dir(
            sibling, topic="audit", input_paths=(input_file,), protected_dirs=(protected,), repo_root=fake_repo
        )
        == sibling
    )


def test_ensure_isolated_output_dir_rejects_symlink_in_path_or_pointing_into_repo(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "tracked").mkdir(parents=True)
    link_to_repo = tmp_path / "link_into_repo"
    link_to_repo.symlink_to(fake_repo / "tracked")
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(link_to_repo / "run-01", topic="audit", repo_root=fake_repo)

    ext_real = tmp_path / "ext_real"
    ext_real.mkdir()
    link_to_ext = tmp_path / "link_ext"
    link_to_ext.symlink_to(ext_real)
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(link_to_ext / "run-01", topic="audit", repo_root=fake_repo)


def test_validate_external_secret_path_accepts_external_regular_and_new_file(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    existing = tmp_path / "gold.tsv"
    existing.write_text("id\tgold\n1\tOsD18\n", encoding="utf-8")
    existing.chmod(0o644)

    assert (
        audit_common.validate_external_secret_path(
            existing, repo_root=fake_repo, must_exist=True
        )
        == existing
    )
    new_path = tmp_path / "new_dir" / "crosswalk.tsv"
    assert (
        audit_common.validate_external_secret_path(
            new_path, repo_root=fake_repo, must_exist=False, allow_existing=False
        )
        == new_path
    )


def test_validate_external_secret_path_rejects_in_repo_symlinks_nonregular_and_missing(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()

    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(fake_repo / "secret.tsv", repo_root=fake_repo)

    link_in = tmp_path / "link_in"
    link_in.symlink_to(fake_repo)
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(link_in / "secret.tsv", repo_root=fake_repo)

    existing_dir = tmp_path / "a_dir"
    existing_dir.mkdir()
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(existing_dir, repo_root=fake_repo)

    fifo = tmp_path / "pipe_target"
    os.mkfifo(fifo)
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(fifo, repo_root=fake_repo, must_exist=False)

    with pytest.raises(FileNotFoundError):
        audit_common.validate_external_secret_path(
            tmp_path / "absent.tsv", repo_root=fake_repo, must_exist=True
        )

    existing_file = tmp_path / "already.tsv"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        audit_common.validate_external_secret_path(
            existing_file, repo_root=fake_repo, allow_existing=False
        )


def test_validate_external_secret_path_enforces_optional_private_permissions(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    private_dir = tmp_path / "private_0700"
    private_dir.mkdir(mode=0o700)
    private_dir.chmod(0o700)
    secret = private_dir / "crosswalk.tsv"
    secret.write_text("a\tb\n", encoding="utf-8")
    secret.chmod(0o600)

    assert (
        audit_common.validate_external_secret_path(
            secret, repo_root=fake_repo, must_exist=True, require_private_permissions=True
        )
        == secret
    )

    secret.chmod(0o644)
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(
            secret, repo_root=fake_repo, must_exist=True, require_private_permissions=True
        )

    secret.chmod(0o600)
    private_dir.chmod(0o755)
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(
            secret, repo_root=fake_repo, must_exist=True, require_private_permissions=True
        )


def test_write_exclusive_private_file_creates_0700_parent_0600_file_and_refuses_overwrite(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    target = tmp_path / "blind_store" / "keys" / "crosswalk.tsv"

    written = audit_common.write_exclusive_private_file(
        target, b"id\tarm\n1\tA\n", repo_root=fake_repo
    )
    assert written == target
    assert target.read_bytes() == b"id\tarm\n1\tA\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700

    with pytest.raises(FileExistsError):
        audit_common.write_exclusive_private_file(
            target, b"overwrite", repo_root=fake_repo
        )
    assert target.read_bytes() == b"id\tarm\n1\tA\n"


def test_sha256_helpers_and_validate_sha256_hex(tmp_path):
    payload = b"phytomni" * 200_000  # > 1 MiB to exercise chunked read
    f = tmp_path / "blob.bin"
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert audit_common.sha256_bytes(payload) == expected
    assert audit_common.sha256_file(f) == expected
    assert audit_common.validate_sha256_hex(expected) == expected

    for bad in (expected.upper(), "abc123", "/var/tmp/example/private.xlsx", "z" * 64, 123):
        with pytest.raises(ValueError):
            audit_common.validate_sha256_hex(bad)


def test_canonical_json_digest_is_order_invariant_and_rejects_nan():
    d1 = audit_common.canonical_json_digest({"b": 1, "a": ["中文", 2]})
    d2 = audit_common.canonical_json_digest({"a": ["中文", 2], "b": 1})
    assert d1 == d2
    assert audit_common.canonical_json_bytes({"a": "中文"}) == b'{"a":"\xe4\xb8\xad\xe6\x96\x87"}'

    with pytest.raises(ValueError):
        audit_common.canonical_json_digest({"x": float("nan")})
    with pytest.raises(ValueError):
        audit_common.canonical_json_digest({"x": float("inf")})


def test_write_tsv_formats_atomically_and_rejects_symlink_destination(tmp_path):
    frame = pd.DataFrame({"Model": ["A", "B"], "Score": [0.1234567890123456, 0.0]})
    out = tmp_path / "metrics.tsv"
    digest = audit_common.write_tsv(frame, out)

    raw = out.read_bytes()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8").splitlines() == [
        "Model\tScore",
        "A\t0.123456789012346",
        "B\t0",
    ]
    assert list(tmp_path.iterdir()) == [out]

    real_target = tmp_path / "real.tsv"
    real_target.write_text("old\n", encoding="utf-8")
    link_dest = tmp_path / "link.tsv"
    link_dest.symlink_to(real_target)
    with pytest.raises(ValueError):
        audit_common.write_tsv(frame, link_dest)
    assert real_target.read_text(encoding="utf-8") == "old\n"


def test_write_provenance_uses_source_sha256_strips_private_filenames_and_blocks_bad_inputs(tmp_path):
    private_src = tmp_path / "1-3_0001_private.xlsx"
    private_src.write_bytes(b"secret-workbook-bytes")
    src_hex = hashlib.sha256(b"secret-workbook-bytes").hexdigest()
    out_hex = hashlib.sha256(b"output-tsv-bytes").hexdigest()
    prov_path = tmp_path / "summary-provenance.json"

    returned = audit_common.write_provenance(
        prov_path,
        schema_version=1,
        rule_version="entity-v1",
        mode="recompute",
        source_sha256={"primary_workbook": private_src, "frozen_list": out_hex},
        outputs={"summary.tsv": out_hex},
        denominators={"total": 100, "scorable": 95},
        exclusions={"truncated": 5},
        extra={"notes": "synthetic-check"},
    )
    assert returned == prov_path
    text = prov_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    for forbidden in ("1-3_0001", "private.xlsx", str(tmp_path)):
        assert forbidden not in text

    data = json.loads(text)
    assert data == {
        "denominators": {"scorable": 95, "total": 100},
        "exclusions": {"truncated": 5},
        "mode": "recompute",
        "notes": "synthetic-check",
        "outputs": {"summary.tsv": out_hex},
        "rule_version": "entity-v1",
        "schema_version": 1,
        "source_sha256": {"frozen_list": out_hex, "primary_workbook": src_hex},
    }

    with pytest.raises(ValueError):
        audit_common.write_provenance(
            tmp_path / "bad1.json",
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"dir/file": src_hex},
            outputs={"summary.tsv": out_hex},
        )
    with pytest.raises(ValueError):
        audit_common.write_provenance(
            tmp_path / "bad2.json",
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"primary": "/var/tmp/example/1-3_0001.xlsx"},
            outputs={"summary.tsv": out_hex},
        )
    with pytest.raises(ValueError):
        audit_common.write_provenance(
            tmp_path / "bad3.json",
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"primary": src_hex},
            outputs={"summary.tsv": out_hex},
            extra={"mode": "override"},
        )
    with pytest.raises(ValueError):
        audit_common.write_provenance(
            prov_path,
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"primary": src_hex},
            outputs={"summary.tsv": out_hex},
            extra={"bad_float": float("nan")},
        )
    link_prov = tmp_path / "link-prov.json"
    link_prov.symlink_to(prov_path)
    with pytest.raises(ValueError):
        audit_common.write_provenance(
            link_prov,
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"primary": src_hex},
            outputs={"summary.tsv": out_hex},
        )
    link_prov.unlink()
    assert json.loads(prov_path.read_text(encoding="utf-8")) == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1-3_0001_private.xlsx", "summary-provenance.json"]


def test_symlink_dotdot_traversal_is_rejected_across_all_path_guards(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "Fig. 2" / "sub").mkdir(parents=True)
    (fake_repo / "local_exports" / "audit").mkdir(parents=True)

    # External symlink into repo sub, traversed back with ".."
    ext_link_to_sub = tmp_path / "ext_link_to_sub"
    ext_link_to_sub.symlink_to(fake_repo / "Fig. 2" / "sub")
    with pytest.raises(ValueError):
        audit_common.reject_symlink_components(ext_link_to_sub / ".." / "secret.tsv")
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(
            ext_link_to_sub / ".." / "secret.tsv", repo_root=fake_repo
        )

    # Symlink inside local_exports/<topic>/ pointing back into tracked repo, both direct and with ".."
    sneaky_link = fake_repo / "local_exports" / "audit" / "sneaky_link"
    sneaky_link.symlink_to(fake_repo / "Fig. 2" / "sub")
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(
            sneaky_link / "run-01", topic="audit", repo_root=fake_repo
        )
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(
            sneaky_link / ".." / "run-01", topic="audit", repo_root=fake_repo
        )

    # Nonexistent dir followed by ".." then symlink
    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(
            tmp_path / "nonexistent" / ".." / "ext_link_to_sub" / "run-01",
            topic="audit",
            repo_root=fake_repo,
        )

    # Symlink + ".." as write_tsv / write_provenance destination
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        audit_common.write_tsv(frame, ext_link_to_sub / ".." / "escape.tsv")
    out_hex = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(ValueError):
        audit_common.write_provenance(
            ext_link_to_sub / ".." / "escape.json",
            schema_version=1,
            rule_version="v1",
            mode="recompute",
            source_sha256={"src": out_hex},
            outputs={"out.tsv": out_hex},
        )


def test_non_directory_ancestor_raises_value_error_not_not_a_directory_error(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    reg_file = tmp_path / "not_a_dir_parent"
    reg_file.write_text("file", encoding="utf-8")

    with pytest.raises(ValueError):
        audit_common.ensure_isolated_output_dir(
            reg_file / "run-01", topic="audit", repo_root=fake_repo
        )
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(
            reg_file / "secret.tsv", repo_root=fake_repo, must_exist=False
        )
    with pytest.raises(ValueError):
        audit_common.validate_external_secret_path(
            reg_file / "secret.tsv", repo_root=fake_repo, must_exist=True
        )
    with pytest.raises(ValueError):
        audit_common.write_tsv(pd.DataFrame({"a": [1]}), reg_file / "out.tsv")


def test_ensure_isolated_output_dir_accepts_existing_empty_directory(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    empty_run = fake_repo / "local_exports" / "audit" / "empty-run"
    empty_run.mkdir(parents=True)
    assert (
        audit_common.ensure_isolated_output_dir(empty_run, topic="audit", repo_root=fake_repo)
        == empty_run
    )


def test_write_provenance_rejects_non_json_serializable_infinity_bad_keys_and_bad_output_digests(tmp_path):
    src_hex = hashlib.sha256(b"src").hexdigest()
    out_hex = hashlib.sha256(b"out").hexdigest()
    prov_path = tmp_path / "prov.json"
    audit_common.write_provenance(
        prov_path,
        schema_version=1,
        rule_version="v1",
        mode="recompute",
        source_sha256={"src": src_hex},
        outputs={"summary.tsv": out_hex},
    )
    baseline_bytes = prov_path.read_bytes()

    for bad_extra in (
        {"bad_path": Path("/var/tmp/private.xlsx")},
        {"bad_obj": object()},
        {"bad_inf": float("inf")},
    ):
        with pytest.raises(ValueError):
            audit_common.write_provenance(
                prov_path,
                schema_version=1,
                rule_version="v1",
                mode="recompute",
                source_sha256={"src": src_hex},
                outputs={"summary.tsv": out_hex},
                extra=bad_extra,
            )

    for bad_key in ("a\\b", "..", "a..b", ""):
        with pytest.raises(ValueError):
            audit_common.write_provenance(
                tmp_path / "bad_src_key.json",
                schema_version=1,
                rule_version="v1",
                mode="recompute",
                source_sha256={bad_key: src_hex},
                outputs={"summary.tsv": out_hex},
            )
        with pytest.raises(ValueError):
            audit_common.write_provenance(
                tmp_path / "bad_out_key.json",
                schema_version=1,
                rule_version="v1",
                mode="recompute",
                source_sha256={"src": src_hex},
                outputs={bad_key: out_hex},
            )

    for bad_digest in (out_hex.upper(), "not-a-digest"):
        with pytest.raises(ValueError):
            audit_common.write_provenance(
                tmp_path / "bad_out_digest.json",
                schema_version=1,
                rule_version="v1",
                mode="recompute",
                source_sha256={"src": src_hex},
                outputs={"summary.tsv": bad_digest},
            )

    assert prov_path.read_bytes() == baseline_bytes
    assert list(tmp_path.iterdir()) == [prov_path]


def test_atomic_write_rejects_nonregular_dest_and_cleans_up_temp_on_replace_failure(tmp_path, monkeypatch):
    frame = pd.DataFrame({"a": [1]})
    dest_dir = tmp_path / "existing_dir"
    dest_dir.mkdir()
    fifo = tmp_path / "dest_fifo"
    os.mkfifo(fifo)
    out_hex = hashlib.sha256(b"x").hexdigest()

    for bad_dest in (dest_dir, fifo):
        with pytest.raises(ValueError):
            audit_common.write_tsv(frame, bad_dest)
        with pytest.raises(ValueError):
            audit_common.write_provenance(
                bad_dest,
                schema_version=1,
                rule_version="v1",
                mode="recompute",
                source_sha256={"src": out_hex},
                outputs={"out.tsv": out_hex},
            )

    target = tmp_path / "existing.tsv"
    target.write_text("original\n", encoding="utf-8")

    def boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        audit_common.write_tsv(frame, target)
    assert target.read_text(encoding="utf-8") == "original\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dest_fifo", "existing.tsv", "existing_dir"]


def test_write_exclusive_private_file_negative_guards_and_relaxed_parent(tmp_path):
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()

    with pytest.raises(ValueError):
        audit_common.write_exclusive_private_file(
            fake_repo / "inside.tsv", b"secret", repo_root=fake_repo
        )

    real_dir = tmp_path / "real_0700"
    real_dir.mkdir(mode=0o700)
    real_dir.chmod(0o700)
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError):
        audit_common.write_exclusive_private_file(
            link_dir / "key.tsv", b"secret", repo_root=fake_repo
        )

    open_parent = tmp_path / "open_0755"
    open_parent.mkdir(mode=0o755)
    open_parent.chmod(0o755)
    with pytest.raises(ValueError):
        audit_common.write_exclusive_private_file(
            open_parent / "strict.tsv", b"secret", repo_root=fake_repo, require_private_parent=True
        )
    assert not (open_parent / "strict.tsv").exists()

    relaxed = open_parent / "relaxed.tsv"
    assert (
        audit_common.write_exclusive_private_file(
            relaxed, b"secret", repo_root=fake_repo, require_private_parent=False
        )
        == relaxed
    )
    assert relaxed.read_bytes() == b"secret"
    assert stat.S_IMODE(relaxed.stat().st_mode) == 0o600


def test_spec_canonical_vectors() -> None:
    assert (
        audit_common.canonical_json_digest(
            {"a": "<>&", "z": ["甲", None, False]}
        )
        == "dd6663387f285c5217540fdca12a6c77bba531ba7b0767bee4495eb8f585cabe"
    )
    assert (
        audit_common.canonical_json_digest({"a": [0, 1, 2], "b": 1.25})
        == "382d0a49417bc00e5ce3e37696fb9c61b2815f6a512af56bb8e2785c762282d4"
    )


def test_float_budget_spelling_is_float() -> None:
    assert audit_common.canonical_json_bytes({"t": 600.0}) == b'{"t":600.0}'


def test_strict_loader_parses_valid_json() -> None:
    assert audit_common.load_strict_json_bytes(
        b'{"a":1.5,"z":["\xe7\x94\xb2","\\uD83D\\uDE00",null,false]}'
    ) == {"a": 1.5, "z": ["甲", "\U0001f600", None, False]}


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":1,"a":2}',
        b'\xef\xbb\xbf{"a":1}',
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b'{"a":-Infinity}',
        b'{"a":1e400}',
        b'{"a":-1e500}',
        b'{"a":"\\uD800"}',
        b'["\\uDC00"]',
        b'{"\\uD800":1}',
        b"\xff",
    ],
)
def test_strict_loader_rejects(raw: bytes) -> None:
    with pytest.raises(audit_common.StrictJsonError):
        audit_common.load_strict_json_bytes(raw)


def test_strict_loader_reports_duplicate_key() -> None:
    with pytest.raises(audit_common.StrictJsonError, match="duplicate key"):
        audit_common.load_strict_json_bytes(b'{"a":1,"a":2}')
