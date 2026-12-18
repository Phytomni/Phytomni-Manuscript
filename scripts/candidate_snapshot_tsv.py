"""Expand candidate-snapshot v1 documents into TSV tables and back.

The JSON document stays the only contract source. Each TSV cell holds
the canonical JSON encoding of one scalar, so null, empty strings,
integers and floats survive a read-back without loss. Reading back
rebuilds the document and runs the full contract check again.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import candidate_snapshot_contract as csc

MANIFEST_NAME = "candidate_snapshot-manifest.json"
MANIFEST_VERSION = 1
CONTRACT = "candidate-snapshot/v1"
META_COLUMNS = ("snapshot_id", "snapshot_sha256", "scope_flag")
TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "candidates.tsv": (
        "candidates",
        (
            "source_row_index",
            "entity_id",
            "raw_id",
            "initial_rank",
            "score",
            "network_evidence",
            "tie_group",
        ),
    ),
    "filter_events.tsv": (
        "filter_events",
        (
            "step_seq",
            "stage",
            "source_row_index",
            "entity_id",
            "action",
            "reason",
            "new_rank",
            "new_score",
        ),
    ),
    "manual_additions.tsv": (
        "manual_additions",
        (
            "entity_id",
            "reason",
            "source_ref",
            "added_ts",
            "step_seq",
            "target_rank",
            "score",
            "network_evidence",
        ),
    ),
}
_SORT_KEY = {
    "candidates": "source_row_index",
    "filter_events": "step_seq",
    "manual_additions": "step_seq",
}


def encode_cell(value: Any) -> str:
    """Return the canonical JSON text of one scalar cell value."""
    if isinstance(value, (dict, list)):
        raise TypeError("TSV cells hold scalars only.")
    return audit_common.canonical_json_bytes(value).decode("utf-8")


def _header(columns: tuple[str, ...]) -> tuple[str, ...]:
    return (*columns, *META_COLUMNS)


def _table_bytes(
    doc: dict[str, Any], array: str, columns: tuple[str, ...]
) -> tuple[bytes, int]:
    rows = sorted(doc[array], key=lambda row: row[_SORT_KEY[array]])
    meta = [encode_cell(doc[name]) for name in META_COLUMNS]
    lines = ["\t".join(_header(columns))]
    for row in rows:
        lines.append(
            "\t".join([encode_cell(row[name]) for name in columns] + meta)
        )
    return ("\n".join(lines) + "\n").encode("utf-8"), len(rows)


def write_candidate_snapshot_tables(
    doc: dict[str, Any], directory: Path
) -> dict[str, Path]:
    """Validate doc, then write three tables and a manifest."""
    validated = csc.validate_candidate_snapshot_document(doc)
    directory = Path(directory)
    directory.mkdir(parents=False, exist_ok=False)
    written: dict[str, Path] = {}
    tables: dict[str, dict[str, Any]] = {}
    for name, (array, columns) in TABLES.items():
        payload, count = _table_bytes(validated, array, columns)
        path = directory / name
        path.write_bytes(payload)
        written[name] = path
        tables[name] = {
            "rows": count,
            "sha256": audit_common.sha256_bytes(payload),
        }
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "contract": CONTRACT,
        "snapshot": {
            key: value
            for key, value in validated.items()
            if key not in _SORT_KEY
        },
        "tables": tables,
    }
    manifest_path = directory / MANIFEST_NAME
    manifest_path.write_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    written[MANIFEST_NAME] = manifest_path
    return written


_MANIFEST_KEYS = {"manifest_version", "contract", "snapshot", "tables"}


def _load_manifest(directory: Path) -> dict[str, Any]:
    try:
        manifest = audit_common.load_strict_json_bytes(
            (directory / MANIFEST_NAME).read_bytes()
        )
    except (OSError, audit_common.StrictJsonError) as exc:
        raise csc.ContractError("tsv_manifest_invalid", MANIFEST_NAME) from exc
    if (
        not isinstance(manifest, dict)
        or set(manifest) != _MANIFEST_KEYS
        or type(manifest["manifest_version"]) is not int
        or manifest["manifest_version"] != MANIFEST_VERSION
        or manifest["contract"] != CONTRACT
        or not isinstance(manifest["snapshot"], dict)
        or not isinstance(manifest["tables"], dict)
        or set(manifest["tables"]) != set(TABLES)
        or set(_SORT_KEY) & set(manifest["snapshot"])
        or not set(META_COLUMNS) <= set(manifest["snapshot"])
    ):
        raise csc.ContractError("tsv_manifest_invalid", MANIFEST_NAME)
    for name, info in manifest["tables"].items():
        where = f"tables.{name}"
        if not isinstance(info, dict) or set(info) != {"rows", "sha256"}:
            raise csc.ContractError("tsv_manifest_invalid", where)
        if type(info["rows"]) is not int or info["rows"] < 0:
            raise csc.ContractError("tsv_manifest_invalid", where + ".rows")
        try:
            audit_common.validate_sha256_hex(info["sha256"])
        except ValueError as exc:
            raise csc.ContractError(
                "tsv_manifest_invalid", where + ".sha256"
            ) from exc
    return manifest


def _decode_cell(cell: str, where: str) -> Any:
    try:
        value = audit_common.load_strict_json_bytes(cell.encode("utf-8"))
    except audit_common.StrictJsonError as exc:
        raise csc.ContractError("tsv_cell_invalid", where) from exc
    if isinstance(value, (dict, list)) or encode_cell(value) != cell:
        raise csc.ContractError("tsv_cell_invalid", where)
    return value


def _read_table(
    directory: Path,
    name: str,
    info: Any,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    array, columns = TABLES[name]
    try:
        data = (directory / name).read_bytes()
    except OSError as exc:
        raise csc.ContractError("tsv_missing_table", name) from exc
    if audit_common.sha256_bytes(data) != info["sha256"]:
        raise csc.ContractError("tsv_digest_mismatch", name)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise csc.ContractError("tsv_cell_invalid", name) from exc
    if not text.endswith("\n"):
        raise csc.ContractError("tsv_cell_invalid", name)
    # Split on LF only: str.splitlines() would also break at U+2028.
    lines = text[:-1].split("\n")
    header = _header(columns)
    if tuple(lines[0].split("\t")) != header:
        raise csc.ContractError("tsv_header_mismatch", name)
    body = lines[1:]
    if len(body) != info["rows"]:
        raise csc.ContractError("tsv_row_count_mismatch", name)
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(body, start=2):
        where = f"{name}:{number}"
        cells = line.split("\t")
        if len(cells) != len(header):
            raise csc.ContractError("tsv_cell_invalid", where)
        record = dict(
            zip(header, (_decode_cell(cell, where) for cell in cells))
        )
        if any(record[key] != meta[key] for key in META_COLUMNS):
            raise csc.ContractError("tsv_metadata_mismatch", where)
        rows.append({column: record[column] for column in columns})
    keys = [row[_SORT_KEY[array]] for row in rows]
    integers = all(
        isinstance(key, int) and not isinstance(key, bool) for key in keys
    )
    if integers and keys != sorted(keys):
        raise csc.ContractError("tsv_order_mismatch", name)
    return rows


def read_candidate_snapshot_tables(directory: Path) -> dict[str, Any]:
    """Rebuild the snapshot from its tables and validate it again."""
    directory = Path(directory)
    manifest = _load_manifest(directory)
    meta = manifest["snapshot"]
    doc: dict[str, Any] = dict(meta)
    for name, (array, _columns) in TABLES.items():
        doc[array] = _read_table(
            directory, name, manifest["tables"][name], meta
        )
    return csc.validate_candidate_snapshot_document(doc)
