"""Vendor producer contract packs by commit and verify local copies.

Copies are read-only evidence. ``SOURCE.json`` pins the producer
repository name, pack path, full commit SHA, schema version, and the
SHA-256 of the pack's MANIFEST.sha256. It never records local paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

MANIFEST_NAME = "MANIFEST.sha256"
SOURCE_NAME = "SOURCE.json"
_SOURCE_KEYS = frozenset(
    {"repo", "path", "commit", "schema_version", "manifest_sha256"}
)
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_REL_PATH = re.compile(r"^docs/contracts/[a-z0-9-]+/v[1-9][0-9]*$")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(pack: Path) -> list[str]:
    skip = {MANIFEST_NAME, SOURCE_NAME}
    return sorted(
        p.relative_to(pack).as_posix()
        for p in pack.rglob("*")
        if p.is_file() and p.name not in skip
    )


def check_pack(pack: Path) -> list[str]:
    """Compare files with MANIFEST.sha256 using Bot's problem strings."""
    manifest = pack / MANIFEST_NAME
    if not manifest.is_file():
        return ["missing_manifest"]
    try:
        manifest_text = manifest.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ["malformed_manifest: invalid UTF-8"]
    listed: dict[str, str] = {}
    for line in manifest_text.splitlines():
        digest, sep, rel = line.partition("  ")
        if not sep or not rel or not _HEX64.fullmatch(digest) or rel in listed:
            return [f"malformed_manifest: {line!r}"]
        listed[rel] = digest
    actual = set(_files(pack))
    problems = [f"missing_file: {r}" for r in sorted(set(listed) - actual)]
    problems += [f"unlisted_file: {r}" for r in sorted(actual - set(listed))]
    problems += [
        f"digest_mismatch: {r}"
        for r in sorted(actual & set(listed))
        if _sha256((pack / r).read_bytes()) != listed[r]
    ]
    return problems


def _check_source(pack: Path) -> list[str]:
    path = pack / SOURCE_NAME
    if not path.is_file():
        return ["source_missing"]
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return ["source_invalid_json"]
    if not isinstance(data, dict) or set(data) != _SOURCE_KEYS:
        return ["source_keys"]
    problems: list[str] = []
    if not isinstance(data["repo"], str) or not data["repo"]:
        problems.append("source_repo")
    commit_ok = isinstance(data["commit"], str) and bool(
        _COMMIT.fullmatch(data["commit"])
    )
    if not commit_ok:
        problems.append("source_commit")
    path_ok = isinstance(data["path"], str) and bool(
        _REL_PATH.fullmatch(data["path"])
    )
    if not path_ok:
        problems.append("source_path")
    schema_version = data["schema_version"]
    version_ok = (
        isinstance(schema_version, int)
        and not isinstance(schema_version, bool)
        and schema_version >= 1
    )
    if version_ok and path_ok:
        version_ok = schema_version == int(data["path"].rsplit("/v", 1)[1])
    if not version_ok:
        problems.append("source_schema_version")
    manifest_ok = isinstance(data["manifest_sha256"], str) and bool(
        _HEX64.fullmatch(data["manifest_sha256"])
    )
    if not manifest_ok:
        problems.append("source_manifest_sha256")
    manifest = pack / MANIFEST_NAME
    if (
        manifest.is_file()
        and _sha256(manifest.read_bytes()) != data["manifest_sha256"]
    ):
        problems.append("manifest_sha256_mismatch")
    return problems


def check_vendored(dest: Path) -> list[str]:
    """Return every problem with a vendored copy; empty means intact."""
    return check_pack(dest) + _check_source(dest)


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True
    ).stdout


def vendor_from_git(
    *,
    source_repo: Path,
    commit: str,
    pack_path: str,
    repo_name: str,
    dest: Path,
) -> None:
    """Copy ``pack_path`` at ``commit`` into ``dest`` and pin it."""
    if not isinstance(pack_path, str) or not _REL_PATH.fullmatch(pack_path):
        raise ValueError(f"invalid pack_path: {pack_path!r}")
    if not isinstance(repo_name, str) or not repo_name:
        raise ValueError(f"invalid repo_name: {repo_name!r}")
    version = int(pack_path.rsplit("/v", 1)[1])
    full = _git(source_repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    sha = full.decode("utf-8").strip()
    if not _COMMIT.fullmatch(sha):
        raise ValueError(f"invalid resolved commit: {sha!r}")
    names = (
        _git(source_repo, "ls-tree", "-r", "--name-only", sha, "--", pack_path)
        .decode("utf-8")
        .splitlines()
    )
    if not names:
        raise ValueError(f"no files at {pack_path} in {sha}")
    files = [
        (
            Path(name).relative_to(pack_path),
            _git(source_repo, "show", f"{sha}:{name}"),
        )
        for name in names
    ]
    keep = {rel.as_posix() for rel, _ in files} | {SOURCE_NAME}
    if dest.is_dir():
        for existing in sorted(dest.rglob("*"), reverse=True):
            if existing.is_file() or existing.is_symlink():
                if existing.relative_to(dest).as_posix() not in keep:
                    existing.unlink()
            elif existing.is_dir() and not any(existing.iterdir()):
                existing.rmdir()
    for rel, content in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    source = {
        "repo": repo_name,
        "path": pack_path,
        "commit": sha,
        "schema_version": version,
        "manifest_sha256": _sha256((dest / MANIFEST_NAME).read_bytes()),
    }
    (dest / SOURCE_NAME).write_text(
        json.dumps(source, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    """Run the ``vendor`` or ``check`` subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    vend = sub.add_parser("vendor")
    vend.add_argument("--source-repo", type=Path, required=True)
    vend.add_argument("--commit", required=True)
    vend.add_argument("--pack", required=True)
    vend.add_argument("--repo-name", required=True)
    vend.add_argument("--dest", type=Path, required=True)
    check = sub.add_parser("check")
    check.add_argument("dest", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "vendor":
        vendor_from_git(
            source_repo=args.source_repo,
            commit=args.commit,
            pack_path=args.pack,
            repo_name=args.repo_name,
            dest=args.dest,
        )
        problems = check_vendored(args.dest)
    else:
        problems = [p for d in args.dest for p in check_vendored(d)]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
