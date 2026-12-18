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
