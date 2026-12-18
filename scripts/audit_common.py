"""Shared audit, isolation, digest, and provenance primitives."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


REPO_ROOT: Path = Path(__file__).resolve().parents[1]
LOCAL_EXPORTS_ROOT: Path = REPO_ROOT / "local_exports"

STATUS_MEASURED = "measured"
STATUS_VERIFIED = "verified"
STATUS_MEASURED_ZERO = "measured_zero"
STATUS_NOT_MEASURED = "not_measured"
STATUS_UNVERIFIED = "unverified"
STATUS_TRUNCATED = "truncated"
STATUS_LOG_CONTAMINATED = "log_contaminated"
STATUS_INVALID_FORMAT = "invalid_format"
STATUS_UNADJUDICATED = "unadjudicated"
STATUS_UNMATCHED = "unmatched"

CANONICAL_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_MEASURED,
        STATUS_VERIFIED,
        STATUS_MEASURED_ZERO,
        STATUS_NOT_MEASURED,
        STATUS_UNVERIFIED,
        STATUS_TRUNCATED,
        STATUS_LOG_CONTAMINATED,
        STATUS_INVALID_FORMAT,
        STATUS_UNADJUDICATED,
        STATUS_UNMATCHED,
    }
)

NON_SCORABLE_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_NOT_MEASURED,
        STATUS_UNVERIFIED,
        STATUS_TRUNCATED,
        STATUS_LOG_CONTAMINATED,
        STATUS_INVALID_FORMAT,
        STATUS_UNADJUDICATED,
        STATUS_UNMATCHED,
    }
)

TOPIC_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_RESERVED_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "rule_version",
        "mode",
        "source_sha256",
        "outputs",
        "denominators",
        "exclusions",
    }
)
_SHA256_CHUNK_SIZE = 1024 * 1024
_DIRECTORY_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_EXCLUSIVE_FILE_OPEN_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


def lexical_absolute(path: Path) -> Path:
    """Return a normalized absolute lexical path without resolving symlinks."""
    return Path(os.path.abspath(os.fspath(path)))


def reject_symlink_components(path: Path) -> None:
    """Reject any symlink or non-directory ancestor along the uncollapsed path."""
    raw = Path(os.fspath(path))
    uncollapsed = raw if raw.is_absolute() else Path(os.getcwd()) / raw
    current = Path(uncollapsed.anchor)
    components = [part for part in uncollapsed.parts[1:] if part and part != "."]
    for index, component in enumerate(components):
        if component == "..":
            current = current.parent
            continue
        current = current / component
        has_more = index + 1 < len(components)
        try:
            st = current.lstat()
        except FileNotFoundError:
            continue
        except NotADirectoryError as error:
            raise ValueError(f"Path contains a non-directory ancestor: {current.parent}") from error
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Path cannot contain a symbolic link: {current}")
        if has_more and not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"Path contains a non-directory ancestor: {current}")


def is_same_or_ancestor(ancestor: Path, descendant: Path) -> bool:
    """Return True when ancestor equals descendant or contains it."""
    return descendant == ancestor or descendant.is_relative_to(ancestor)


def ensure_isolated_output_dir(
    output_dir: Path,
    *,
    topic: str,
    input_paths: Sequence[Path] = (),
    protected_dirs: Sequence[Path] = (),
    repo_root: Path = REPO_ROOT,
    create: bool = True,
) -> Path:
    """Validate and optionally create a fresh, isolated output directory."""
    if not isinstance(topic, str) or not TOPIC_PATTERN.fullmatch(topic):
        raise ValueError(f"Invalid output topic segment: {topic!r}")

    reject_symlink_components(output_dir)
    lexical = lexical_absolute(output_dir)
    resolved = Path(os.fspath(output_dir)).resolve(strict=False)

    lexical_root = lexical_absolute(repo_root)
    resolved_root = Path(os.fspath(repo_root)).resolve(strict=False)

    for candidate in (lexical, resolved):
        for root in (lexical_root, resolved_root):
            if is_same_or_ancestor(candidate, root):
                raise ValueError("Output directory cannot be the repository or any of its ancestors.")
            if is_same_or_ancestor(root, candidate):
                allowed_topic_dir = root / "local_exports" / topic
                if candidate == allowed_topic_dir or not candidate.is_relative_to(allowed_topic_dir):
                    raise ValueError(
                        f"In-repository output must be a fresh subdirectory under local_exports/{topic}."
                    )

    for reference in (*input_paths, *protected_dirs):
        ref_lexical = lexical_absolute(reference)
        ref_resolved = Path(os.fspath(reference)).resolve(strict=False)
        for candidate in (lexical, resolved):
            for ref in (ref_lexical, ref_resolved):
                if is_same_or_ancestor(candidate, ref) or is_same_or_ancestor(ref, candidate):
                    raise ValueError("Output directory cannot overlap an input or protected path.")

    try:
        st = lexical.lstat()
    except FileNotFoundError:
        st = None
    if st is not None:
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError("Output path already exists and is not a directory.")
        if any(lexical.iterdir()):
            raise ValueError("Output directory must be new or empty.")

    if create:
        lexical.mkdir(parents=True, exist_ok=True)
    return lexical


def validate_external_secret_path(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    must_exist: bool = False,
    allow_existing: bool = True,
    require_private_permissions: bool = False,
) -> Path:
    """Validate that a secret path stays outside the repository without symlinks."""
    reject_symlink_components(path)
    lexical = lexical_absolute(path)
    resolved = Path(os.fspath(path)).resolve(strict=False)
    lexical_root = lexical_absolute(repo_root)
    resolved_root = Path(os.fspath(repo_root)).resolve(strict=False)

    if is_same_or_ancestor(lexical_root, lexical) or is_same_or_ancestor(resolved_root, resolved):
        raise ValueError("External secret path cannot reside inside the repository.")

    if not lexical.name:
        raise ValueError("External secret path must name a file.")

    try:
        file_stat = lexical.lstat()
    except FileNotFoundError:
        file_stat = None

    if file_stat is not None:
        if not allow_existing:
            raise FileExistsError(f"Refusing to overwrite existing external secret file: {lexical}")
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("External secret path must be a regular file.")
    elif must_exist:
        raise FileNotFoundError(f"External secret file does not exist: {lexical}")

    if require_private_permissions:
        current_uid = os.getuid()
        try:
            parent_stat = lexical.parent.lstat()
        except FileNotFoundError:
            parent_stat = None
        if parent_stat is not None:
            if not stat.S_ISDIR(parent_stat.st_mode):
                raise ValueError("External secret parent must be a real directory.")
            if parent_stat.st_uid != current_uid:
                raise ValueError("External secret parent directory must be owned by the current user.")
            if stat.S_IMODE(parent_stat.st_mode) != 0o700:
                raise ValueError("External secret parent directory permissions must be exactly 0700.")
        if file_stat is not None:
            if file_stat.st_uid != current_uid:
                raise ValueError("External secret file must be owned by the current user.")
            if stat.S_IMODE(file_stat.st_mode) != 0o600:
                raise ValueError("External secret file permissions must be exactly 0600.")

    return lexical


def _open_private_parent(path: Path, *, require_private_parent: bool) -> int:
    """Open path.parent without following symlinks, creating missing dirs with 0700."""
    descriptor = os.open(path.anchor, _DIRECTORY_OPEN_FLAGS)
    try:
        for component in path.parent.parts[1:]:
            created_dir = False
            try:
                next_descriptor = os.open(component, _DIRECTORY_OPEN_FLAGS, dir_fd=descriptor)
            except FileNotFoundError:
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                    created_dir = True
                except FileExistsError:
                    pass
                try:
                    next_descriptor = os.open(component, _DIRECTORY_OPEN_FLAGS, dir_fd=descriptor)
                except OSError as open_error:
                    if open_error.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise ValueError("External secret path cannot contain a symbolic link.") from open_error
                    raise
                if created_dir:
                    os.fchmod(next_descriptor, 0o700)
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise ValueError("External secret path cannot contain a symbolic link.") from error
                raise
            os.close(descriptor)
            descriptor = next_descriptor

        parent_stat = os.fstat(descriptor)
        if not stat.S_ISDIR(parent_stat.st_mode):
            raise ValueError("External secret parent must be a real directory.")
        if require_private_parent:
            if parent_stat.st_uid != os.getuid():
                raise ValueError("External secret parent directory must be owned by the current user.")
            if stat.S_IMODE(parent_stat.st_mode) != 0o700:
                raise ValueError("External secret parent directory permissions must be exactly 0700.")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def write_exclusive_private_file(
    path: Path,
    data: bytes,
    *,
    repo_root: Path = REPO_ROOT,
    require_private_parent: bool = True,
) -> Path:
    """Atomically create a new 0600 external secret file without overwriting."""
    lexical = validate_external_secret_path(
        path,
        repo_root=repo_root,
        must_exist=False,
        allow_existing=False,
        require_private_permissions=require_private_parent,
    )
    parent_fd = _open_private_parent(lexical, require_private_parent=require_private_parent)
    file_fd: int | None = None
    created = False
    try:
        try:
            file_fd = os.open(lexical.name, _EXCLUSIVE_FILE_OPEN_FLAGS, 0o600, dir_fd=parent_fd)
            created = True
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise ValueError("External secret path cannot contain a symbolic link.") from error
            raise
        os.fchmod(file_fd, 0o600)
        view = memoryview(data)
        total = 0
        while total < len(view):
            written = os.write(file_fd, view[total:])
            if written <= 0:
                raise OSError("Short write while creating private file.")
            total += written
        os.fsync(file_fd)
        return lexical
    except BaseException:
        if created:
            try:
                os.unlink(lexical.name, dir_fd=parent_fd)
            except OSError:
                pass
        raise
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(parent_fd)


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file in 1 MiB chunks and return its lowercase SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_SHA256_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sha256_hex(digest: str) -> str:
    """Validate that a string is a lowercase 64-character SHA-256 hex digest."""
    if not isinstance(digest, str) or not SHA256_HEX_PATTERN.fullmatch(digest):
        raise ValueError("Digest must be a lowercase 64-character SHA-256 hexadecimal string.")
    return digest


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload into deterministic UTF-8 JSON bytes without NaN/Infinity."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_digest(payload: Any) -> str:
    """Return the lowercase SHA-256 hex digest of canonical JSON bytes."""
    return sha256_bytes(canonical_json_bytes(payload))


class StrictJsonError(ValueError):
    """Raised when JSON input is not strictly valid for contracts."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError(f"duplicate key: {key}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise StrictJsonError(f"non-finite number: {name}")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise StrictJsonError(f"non-finite number: {raw}")
    return value


def _reject_surrogates(root: Any) -> None:
    stack: list[Any] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            try:
                node.encode("utf-8", "strict")
            except UnicodeEncodeError as exc:
                raise StrictJsonError("invalid Unicode surrogate") from exc
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            for key, val in node.items():
                stack.append(key)
                stack.append(val)


def load_strict_json_bytes(data: bytes) -> Any:
    """Parse UTF-8 JSON, rejecting BOM, duplicate keys, NaN, and surrogates."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise StrictJsonError("byte order mark is not allowed")
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except UnicodeDecodeError as exc:
        raise StrictJsonError("invalid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise StrictJsonError(f"invalid JSON: {exc.msg}") from exc
    _reject_surrogates(parsed)
    return parsed


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    """Atomically write bytes to a non-symlink regular-file destination."""
    reject_symlink_components(path)
    lexical = lexical_absolute(path)
    if not lexical.name:
        raise ValueError("Destination path must name a file.")
    try:
        st = lexical.lstat()
    except FileNotFoundError:
        st = None
    if st is not None and not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Destination path exists and is not a regular file: {lexical}")

    lexical.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=lexical.parent,
            prefix=f".{lexical.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, lexical)
        tmp_path = None
        return lexical
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _validate_provenance_key(key: str, *, field: str) -> str:
    if (
        not isinstance(key, str)
        or not key.strip()
        or key != key.strip()
        or "/" in key
        or "\\" in key
        or ".." in key
        or key == "."
    ):
        raise ValueError(f"Invalid provenance key in {field}: {key!r}")
    return key


def write_tsv(frame: Any, path: Path) -> str:
    """Atomically write a DataFrame as UTF-8 TSV with LF newlines and return its SHA-256."""
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("write_tsv requires a pandas DataFrame.")
    encoded = frame.to_csv(
        sep="\t",
        index=False,
        float_format="%.15g",
        lineterminator="\n",
    ).encode("utf-8")
    _atomic_write_bytes(path, encoded)
    return sha256_bytes(encoded)


def write_provenance(
    path: Path,
    *,
    schema_version: int,
    rule_version: str,
    mode: str,
    source_sha256: Mapping[str, Path | str],
    outputs: Mapping[str, str],
    denominators: Mapping[str, Any] | None = None,
    exclusions: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a sanitized provenance sidecar JSON file."""
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise ValueError("schema_version must be an integer.")
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise ValueError("rule_version must be a non-empty string.")
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("mode must be a non-empty string.")

    normalized_sources: dict[str, str] = {}
    for key, value in source_sha256.items():
        clean_key = _validate_provenance_key(key, field="source_sha256")
        if isinstance(value, os.PathLike):
            normalized_sources[clean_key] = sha256_file(Path(value))
        else:
            normalized_sources[clean_key] = validate_sha256_hex(value)

    normalized_outputs: dict[str, str] = {}
    for key, value in outputs.items():
        clean_key = _validate_provenance_key(key, field="outputs")
        normalized_outputs[clean_key] = validate_sha256_hex(value)

    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "rule_version": rule_version,
        "mode": mode,
        "source_sha256": normalized_sources,
        "outputs": normalized_outputs,
    }
    if denominators is not None:
        payload["denominators"] = dict(denominators)
    if exclusions is not None:
        payload["exclusions"] = dict(exclusions)
    if extra is not None:
        for key, value in extra.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Invalid extra provenance key: {key!r}")
            if key in _RESERVED_PROVENANCE_KEYS:
                raise ValueError(f"extra provenance key collides with reserved key: {key!r}")
            payload[key] = value

    try:
        encoded = (
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except TypeError as error:
        raise ValueError("Provenance payload must be JSON-serializable.") from error
    _atomic_write_bytes(path, encoded)
    return path
