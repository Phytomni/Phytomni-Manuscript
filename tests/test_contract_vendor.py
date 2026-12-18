"""Tests for vendored, read-only contract pack copies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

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
        {"commit": ("a" * 40) + "\n"},
        {"path": "/abs/pack"},
        {"path": "docs/contracts/demo/v1\n"},
        {"manifest_sha256": ("a" * 64) + "\n"},
        {"extra": 1},
        {"schema_version": True},
        {"schema_version": 0},
        {"schema_version": 2},
        {"schema_version": "1"},
        {"repo": ""},
        {"repo": 123},
    ],
)
def test_source_record_is_strict(tmp_path: Path, overrides: dict) -> None:
    pack = _pack(tmp_path)
    _source(pack, **overrides)
    assert any(p.startswith("source_") for p in vc.check_vendored(pack))


def test_source_trailing_newlines_and_version_mismatch_codes(
    tmp_path: Path,
) -> None:
    pack = _pack(tmp_path)
    valid_digest = hashlib.sha256(
        (pack / vc.MANIFEST_NAME).read_bytes()
    ).hexdigest()

    _source(pack, commit=("a" * 40) + "\n")
    assert "source_commit" in vc.check_vendored(pack)

    _source(pack, path="docs/contracts/demo/v1\n")
    assert "source_path" in vc.check_vendored(pack)

    _source(pack, manifest_sha256=valid_digest + "\n")
    assert "source_manifest_sha256" in vc.check_vendored(pack)

    _source(pack, schema_version=2)
    assert "source_schema_version" in vc.check_vendored(pack)

    _source(pack, schema_version=True)
    assert "source_schema_version" in vc.check_vendored(pack)


def test_invalid_utf8_and_json_in_manifest_and_source(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    (pack / vc.SOURCE_NAME).write_bytes(b"{not-json")
    assert "source_invalid_json" in vc.check_vendored(pack)

    (pack / vc.SOURCE_NAME).write_bytes(b"\xff\xfe")
    assert "source_invalid_json" in vc.check_vendored(pack)

    _source(pack)
    (pack / vc.MANIFEST_NAME).write_bytes(b"\xff\xfe")
    assert "malformed_manifest: invalid UTF-8" in vc.check_vendored(pack)


@pytest.mark.parametrize(
    "bad_pack_path",
    ["/abs/invalid", "docs/contracts/demo/v1\n"],
)
def test_vendor_from_git_rejects_invalid_pack_path(
    tmp_path: Path, bad_pack_path: str
) -> None:
    with pytest.raises(ValueError, match="pack_path"):
        vc.vendor_from_git(
            source_repo=tmp_path,
            commit="a" * 40,
            pack_path=bad_pack_path,
            repo_name="Phytomni-Bot",
            dest=tmp_path / "dest",
        )


def _write_manifest(pack_dir: Path, rel_paths: tuple[str, ...]) -> None:
    lines = "".join(
        f"{hashlib.sha256((pack_dir / rel).read_bytes()).hexdigest()}  {rel}\n"
        for rel in sorted(rel_paths)
    )
    (pack_dir / vc.MANIFEST_NAME).write_text(lines, encoding="utf-8")


def _git_run(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_vendor_from_git_happy_path_pruning_and_cli(tmp_path: Path) -> None:
    repo = tmp_path / "upstream"
    pack_rel = "docs/contracts/demo/v1"
    pack_dir = repo / pack_rel
    (pack_dir / "fixtures").mkdir(parents=True)
    (pack_dir / "extra").mkdir(parents=True)
    (pack_dir / "README.md").write_bytes(b"readme v1\n")
    (pack_dir / "fixtures" / "a.json").write_bytes(b"{}")
    (pack_dir / "extra" / "stale.json").write_bytes(b"{}")
    _write_manifest(
        pack_dir, ("README.md", "fixtures/a.json", "extra/stale.json")
    )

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
        "add demo pack",
    )
    commit1 = _git_run(repo, "rev-parse", "HEAD")

    dest = tmp_path / "vendored" / "demo" / "v1"
    vc.vendor_from_git(
        source_repo=repo,
        commit=commit1,
        pack_path=pack_rel,
        repo_name="Phytomni-Bot",
        dest=dest,
    )
    assert vc.check_vendored(dest) == []
    assert (dest / "extra" / "stale.json").is_file()
    source_doc = json.loads(
        (dest / vc.SOURCE_NAME).read_text(encoding="utf-8")
    )
    assert source_doc["commit"] == commit1
    assert source_doc["schema_version"] == 1

    (pack_dir / "extra" / "stale.json").unlink()
    (pack_dir / "README.md").write_bytes(b"readme v2\n")
    _write_manifest(pack_dir, ("README.md", "fixtures/a.json"))
    _git_run(repo, "add", "-A")
    _git_run(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "prune stale file",
    )
    commit2 = _git_run(repo, "rev-parse", "HEAD")

    assert (
        vc.main(
            [
                "vendor",
                "--source-repo",
                str(repo),
                "--commit",
                commit2,
                "--pack",
                pack_rel,
                "--repo-name",
                "Phytomni-Bot",
                "--dest",
                str(dest),
            ]
        )
        == 0
    )
    assert not (dest / "extra" / "stale.json").exists()
    assert not (dest / "extra").exists()
    assert vc.main(["check", str(dest)]) == 0

    (dest / "README.md").write_bytes(b"tampered\n")
    assert vc.main(["check", str(dest)]) == 1


@pytest.mark.parametrize(
    "pack",
    VENDORED,
    ids=[p.relative_to(FIXTURES).as_posix() for p in VENDORED],
)
def test_every_vendored_pack_is_intact(pack: Path) -> None:
    assert vc.check_vendored(pack) == []
