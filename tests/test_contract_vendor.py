"""Tests for vendored, read-only contract pack copies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import vendor_contract as vc

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contracts"
VENDORED = sorted(p.parent for p in FIXTURES.glob(f"*/*/v*/{vc.SOURCE_NAME}"))


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "v1"
    (pack / "fixtures").mkdir(parents=True)
    (pack / "README.md").write_bytes(b"readme\n")
    (pack / "fixtures" / "a.json").write_bytes(b"{}")
    lines = "".join(
        f"{hashlib.sha256((pack / rel).read_bytes()).hexdigest()}  {rel}\n"
        for rel in ("README.md", "fixtures/a.json")
    )
    (pack / vc.MANIFEST_NAME).write_text(lines, encoding="utf-8")
    return pack


def _source(pack: Path, **overrides: object) -> None:
    data: dict[str, object] = {
        "repo": "Phytomni-Bot",
        "path": "docs/contracts/demo/v1",
        "commit": "a" * 40,
        "schema_version": 1,
        "manifest_sha256": hashlib.sha256(
            (pack / vc.MANIFEST_NAME).read_bytes()
        ).hexdigest(),
    }
    data.update(overrides)
    (pack / vc.SOURCE_NAME).write_text(json.dumps(data), encoding="utf-8")


def test_consistent_copy_passes(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _source(pack)
    assert vc.check_vendored(pack) == []


def test_tampered_file_and_manifest_lock_fail(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _source(pack, manifest_sha256="0" * 64)
    (pack / "README.md").write_bytes(b"edited\n")
    problems = vc.check_vendored(pack)
    assert "digest_mismatch: README.md" in problems
    assert "manifest_sha256_mismatch" in problems


@pytest.mark.parametrize(
    "overrides",
    [
        {"commit": "abc"},
        {"path": "/abs/pack"},
        {"extra": 1},
        {"schema_version": True},
        {"schema_version": 0},
        {"schema_version": "1"},
        {"repo": ""},
        {"repo": 123},
    ],
)
def test_source_record_is_strict(tmp_path: Path, overrides: dict) -> None:
    pack = _pack(tmp_path)
    _source(pack, **overrides)
    assert any(p.startswith("source_") for p in vc.check_vendored(pack))


def test_invalid_utf8_and_json_in_manifest_and_source(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    (pack / vc.SOURCE_NAME).write_bytes(b"{not-json")
    assert "source_invalid_json" in vc.check_vendored(pack)

    (pack / vc.SOURCE_NAME).write_bytes(b"\xff\xfe")
    assert "source_invalid_json" in vc.check_vendored(pack)

    _source(pack)
    (pack / vc.MANIFEST_NAME).write_bytes(b"\xff\xfe")
    assert "malformed_manifest: invalid UTF-8" in vc.check_vendored(pack)


def test_vendor_from_git_rejects_invalid_pack_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pack_path"):
        vc.vendor_from_git(
            source_repo=tmp_path,
            commit="a" * 40,
            pack_path="/abs/invalid",
            repo_name="Phytomni-Bot",
            dest=tmp_path / "dest",
        )


@pytest.mark.parametrize(
    "pack",
    VENDORED,
    ids=[p.relative_to(FIXTURES).as_posix() for p in VENDORED],
)
def test_every_vendored_pack_is_intact(pack: Path) -> None:
    assert vc.check_vendored(pack) == []
