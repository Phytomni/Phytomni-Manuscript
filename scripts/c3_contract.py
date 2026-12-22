"""Independent reader and validator for the claim-evidence v2 contract.

Implements the vendored pack's semantics.md and schema.json using only the
Python standard library, audit_common, and vendor_contract, with zero imports
from Phytomni-Bot runtime code.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import vendor_contract as vc

SCHEMA_VERSION = 2
REASON_INVALID_FORMAT = "invalid_format"
REASON_IDENTIFIER_CONFLICT = "identifier_conflict"
REASON_CODES = frozenset({REASON_INVALID_FORMAT, REASON_IDENTIFIER_CONFLICT})
LEGACY_ALIASES = frozenset(
    {"claim_text", "doc_version", "claims", "evidence_excerpt"}
)
MAX_SNIPPET_CODEPOINTS = 280

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", re.ASCII)
_HEX64_RE = re.compile(r"[a-f0-9]{64}", re.ASCII)
_HEX40_RE = re.compile(r"[a-f0-9]{40}", re.ASCII)
_PACK_PATH_RE = re.compile(r"docs/contracts/[a-z0-9-]+/v[1-9][0-9]*", re.ASCII)

_INVENTORY_STATUS = frozenset({"complete", "incomplete", "not_collected"})
_VERIFICATION_STATUS = frozenset(
    {"not_requested", "running", "complete", "incomplete"}
)
_RECORD_KIND = frozenset({"initial", "supplement", "recheck"})
_SCOPE_STATUS = frozenset({"in_scope", "out_of_scope"})
_CHECK_STATUS = frozenset(
    {
        "not_requested",
        "out_of_scope",
        "running",
        "complete",
        "incomplete",
        "no_checkable_material",
    }
)
_NO_EVIDENCE_STATUS = frozenset(
    {"not_requested", "out_of_scope", "no_checkable_material"}
)
_VERSION_SOURCE = frozenset({"upstream", "content_hash"})
_CANDIDATE_STATUS = frozenset({"candidate", "unverified"})
_ACCESSIBILITY = frozenset(
    {"accessible", "inaccessible", "unattempted", "transient_failure"}
)
_ORIG_RELATION = frozenset({"supports", "contradicts", "related_only"})
_ROW_RELATION = frozenset(
    {"supports", "contradicts", "related_only", "unsupported"}
)
_VERIFICATION_ORIGIN = frozenset({"auto_suggested", "human_verified"})
_SOURCE_SCOPE = frozenset(
    {"original_citation", "same_round_other", "supplement"}
)
_MATERIAL_TYPE = frozenset(
    {
        "paper",
        "preprint",
        "patent",
        "book",
        "database_annotation",
        "uploaded_document",
    }
)
_SOURCE_CHANNELS = frozenset(
    {"retrieval", "upload", "database", "supplement"}
)
_ACQUISITION_SCOPE = frozenset({"full_text", "excerpt", "metadata_only"})
_DELIVERY_STATE = frozenset({"inline", "reference", "unavailable"})
_REQUEST_KIND = frozenset({"initial", "recheck"})
_REQUEST_MODE = frozenset({"auto", "all", "selected"})
_PAGE_VIEW = frozenset({"inventory", "detail"})
_PROVENANCE_SCOPE = frozenset({"stream", "history"})
_BUNDLE_STATE = frozenset({"present", "empty", "unverified"})
_LINE_TYPE = frozenset({"header", "claim", "evidence", "end"})
_LOCK_KEYS = frozenset(
    {"repo", "path", "commit", "schema_version", "manifest_sha256"}
)
_DOC_NULL_FIELDS = (
    "version",
    "version_source",
    "version_byte_length",
    "locator",
    "snippet",
    "doc_title",
)

_ANS_V2_KEYS = frozenset(
    {"kind", "execution_id", "message_id", "output_revision", "answer_sha256"}
)
_ANS_NON_V2_KEYS = frozenset({"kind", "answer_id", "answer_sha256"})
_MAT_KEYS = frozenset(
    {
        "version",
        "version_source",
        "version_byte_length",
        "doc_id",
        "material_type",
        "source_channels",
        "acquisition_scope",
    }
)
_CAND_REQ = frozenset(
    {"version", "version_source", "version_byte_length", "doc_id", "locator"}
)
_CAND_OPT = frozenset({"status"})
_ORIG_KEYS = frozenset(
    {
        "version",
        "version_source",
        "version_byte_length",
        "citation_ref",
        "doc_id",
        "accessibility",
        "inaccessible_reason",
        "relation",
    }
)
_PARENT_BINDING_KEYS = frozenset(
    {"parent_claim_id", "selected_occurrence_ids", "answer_sha256"}
)
_OCC_KEYS = frozenset(
    {
        "occurrence_id",
        "quote",
        "context",
        "start",
        "end",
        "section_id",
        "candidate_locators",
        "original_citations",
    }
)
_CLAIM_REQ = frozenset(
    {
        "claim_id",
        "text",
        "qualifiers",
        "in_target_scope",
        "scope_status",
        "check_status",
        "has_conflict",
        "incomplete_reason",
        "occurrences",
    }
)
_CLAIM_OPT = frozenset({"parent_binding"})
_ASSOC_KEYS = frozenset({"occurrence_id", "source_scope"})
_ROW_REQ = frozenset(
    {
        "claim_id",
        "text",
        "doc_id",
        "version",
        "version_source",
        "version_byte_length",
        "locator",
        "relation",
        "associations",
    }
)
_ROW_OPT = frozenset({"snippet", "doc_title", "verification_origin"})
_BUNDLE_KEYS = frozenset(
    {
        "inventory_status",
        "verification_status",
        "incomplete_reason",
        "claim_count",
        "row_count",
        "schema_version",
        "answer_identity",
        "verification_id",
        "record_kind",
        "parent_verification_id",
        "scope_summary",
        "material_summary",
        "claim_inventory",
        "claim_evidence",
    }
)
_REF_KEYS = frozenset(
    {
        "kind",
        "id",
        "artifact_type",
        "schema_version",
        "answer_identity",
        "verification_id",
        "view_id",
        "claim_count",
        "row_count",
        "size_bytes",
        "content_sha256",
    }
)
_META_KEYS = frozenset(
    {"size_bytes", "content_sha256", "claim_count", "row_count", "view_id"}
)
_ENVELOPE_REQ = frozenset({"schema_version", "delivery_state"})
_ENVELOPE_OPT = frozenset(
    {"bundle", "transport_metadata", "claim_evidence_ref", "unavailable_reason"}
)
_LEGACY_REQ = frozenset({"status", "reason", "answer_identity"})
_LEGACY_OPT = frozenset({"source_schema_version"})
_TARGETS_OPT = frozenset({"section_ids", "quotes", "claim_ids"})
_REQ_REQ = frozenset({"request_kind"})
_REQ_OPT = frozenset({"mode", "targets", "supplement", "recheck_of"})
_PAGE_REQ = frozenset(
    {
        "schema_version",
        "view",
        "answer_identity",
        "verification_id",
        "content_sha256",
        "view_id",
        "offset",
        "limit",
        "total",
        "items",
        "next_cursor",
        "page_sha256",
    }
)
_PAGE_OPT = frozenset({"claim_id"})
_RENEWAL_KEYS = frozenset(
    {
        "schema_version",
        "verification_id",
        "claim_evidence_ref",
        "redacted_material_count",
        "missing_material_reasons",
    }
)
_BINDING_REQ = frozenset(
    {
        "schema_version",
        "answer_identity",
        "verification_id",
        "answer_sha256",
        "delivery_state",
        "verification_status",
    }
)
_BINDING_OPT = frozenset(
    {"claim_evidence_ref", "unavailable_reason", "incomplete_reason"}
)
_HEADER_KEYS = frozenset(
    {
        "inventory_status",
        "verification_status",
        "incomplete_reason",
        "claim_count",
        "row_count",
        "schema_version",
        "batch_id",
        "record_seq",
        "line_seq",
        "provenance_scope",
        "bundle_state",
        "line_type",
        "answer_identity",
        "verification_id",
        "record_kind",
        "parent_verification_id",
        "content_sha256",
    }
)
_CLAIM_LINE_KEYS = frozenset(
    {
        "schema_version",
        "batch_id",
        "record_seq",
        "line_seq",
        "provenance_scope",
        "bundle_state",
        "line_type",
        "verification_id",
        "claim",
    }
)
_EVIDENCE_LINE_KEYS = frozenset(
    {
        "schema_version",
        "batch_id",
        "record_seq",
        "line_seq",
        "provenance_scope",
        "bundle_state",
        "line_type",
        "verification_id",
        "evidence",
    }
)
_END_KEYS = frozenset(
    {
        "schema_version",
        "batch_id",
        "record_seq",
        "line_seq",
        "provenance_scope",
        "bundle_state",
        "line_type",
        "verification_id",
        "claim_count",
        "row_count",
        "line_count",
        "content_sha256",
    }
)
_RECIPE_KEYS = frozenset(
    {
        "recipe_version",
        "schema_version",
        "answer_identity_kind",
        "execution_id",
        "message_id",
        "output_revision",
        "verification_id",
        "record_kind",
        "parent_verification_id",
        "scope_summary",
        "inventory_status",
        "verification_status",
        "incomplete_reason",
        "material_summary",
        "answer_text",
        "claim_defaults",
        "occurrence_defaults",
        "pad_char",
        "snippet_pad_length",
        "row_defaults",
        "row_groups",
    }
)
_RECIPE_CLAIM_KEYS = frozenset(
    {
        "claim_id",
        "text",
        "qualifiers",
        "in_target_scope",
        "scope_status",
        "check_status",
        "has_conflict",
        "incomplete_reason",
        "parent_binding",
    }
)
_RECIPE_OCC_KEYS = frozenset(
    {
        "occurrence_id",
        "quote",
        "section_id",
        "candidate_locators",
        "original_citations",
    }
)
_RECIPE_ROW_KEYS = frozenset(
    {
        "version",
        "version_source",
        "version_byte_length",
        "verification_origin",
        "source_scope",
    }
)
_RECIPE_GROUP_KEYS = frozenset(
    {
        "relation",
        "count",
        "index_base",
        "index_width",
        "locator_index_offset",
        "doc_id_template",
        "locator_template",
        "snippet_template",
        "doc_title_template",
    }
)


class C3ContractError(ValueError):
    """Contract violation carrying a C3 v2 reason code and field path."""

    def __init__(
        self, reason_code: str, field_path: str, message: str = ""
    ) -> None:
        if reason_code not in REASON_CODES:
            raise ValueError(f"Unknown reason code: {reason_code!r}")
        detail = f": {message}" if message else ""
        super().__init__(f"{reason_code} at {field_path}{detail}")
        self.reason_code = reason_code
        self.field_path = field_path
        self.message = message


def _child(base: str, key: str) -> str:
    return f"{base}.{key}" if base else key


def _fail(path: str, message: str, *, conflict: bool = False) -> C3ContractError:
    code = REASON_IDENTIFIER_CONFLICT if conflict else REASON_INVALID_FORMAT
    return C3ContractError(code, path, message)


def parse_strict_json(raw: bytes, *, field_path: str = "root") -> Any:
    """Decode strict UTF-8 JSON bytes or raise C3ContractError."""
    if not isinstance(raw, (bytes, bytearray)):
        raise _fail(field_path, "expected raw JSON bytes")
    try:
        return audit_common.load_strict_json_bytes(bytes(raw))
    except audit_common.StrictJsonError as exc:
        raise _fail(field_path, str(exc)) from exc


def _check_keys(
    obj: Any,
    required: frozenset[str],
    optional: frozenset[str],
    path: str,
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _fail(path or "root", "expected JSON object")
    allowed = required | optional
    for key in sorted(obj):
        if key in LEGACY_ALIASES:
            raise _fail(_child(path, key), f"legacy alias forbidden: {key}")
    for key in sorted(obj):
        if key not in allowed:
            raise _fail(_child(path, key), f"unexpected field: {key}")
    for key in sorted(required):
        if key not in obj:
            raise _fail(_child(path, key), f"missing required field: {key}")
    return obj


def _req_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(path, "expected integer")
    if value < minimum:
        raise _fail(path, f"integer must be >= {minimum}")
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(path, "expected boolean")
    return value


def _req_str(
    value: Any,
    path: str,
    *,
    min_len: int = 1,
    max_len: int | None = None,
    non_blank: bool = False,
) -> str:
    if not isinstance(value, str):
        raise _fail(path, "expected string")
    if len(value) < min_len:
        raise _fail(path, f"string length must be >= {min_len}")
    if max_len is not None and len(value) > max_len:
        raise _fail(path, f"string length must be <= {max_len}")
    if non_blank and not value.strip():
        raise _fail(path, "string must not be blank")
    return value


def _req_opt_str(
    value: Any,
    path: str,
    *,
    min_len: int = 1,
    max_len: int | None = None,
    non_blank: bool = False,
) -> str | None:
    if value is None:
        return None
    return _req_str(
        value, path, min_len=min_len, max_len=max_len, non_blank=non_blank
    )


def _req_id(value: Any, path: str) -> str:
    text = _req_str(value, path, min_len=1, max_len=128)
    if not _ID_RE.fullmatch(text):
        raise _fail(path, "invalid identifier syntax")
    return text


def _req_opt_id(value: Any, path: str) -> str | None:
    return None if value is None else _req_id(value, path)


def _req_hex64(value: Any, path: str) -> str:
    text = _req_str(value, path, min_len=64, max_len=64)
    if not _HEX64_RE.fullmatch(text):
        raise _fail(path, "expected 64-char lowercase hex SHA-256")
    return text


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise _fail(path, f"expected one of {sorted(allowed)}")
    return value


def _req_const(value: Any, expected: Any, path: str) -> Any:
    if type(value) is not type(expected) or value != expected:
        raise _fail(path, f"expected constant {expected!r}")
    return value


def _req_list(value: Any, path: str, *, min_len: int = 0) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(path, "expected array")
    if len(value) < min_len:
        raise _fail(path, f"array length must be >= {min_len}")
    return value


def _check_version_triplet(obj: dict[str, Any], path: str) -> None:
    version = _req_opt_str(
        obj["version"], _child(path, "version"), min_len=1, max_len=256
    )
    src = obj["version_source"]
    if src is not None:
        src = _req_enum(src, _VERSION_SOURCE, _child(path, "version_source"))
    byte_len = obj["version_byte_length"]
    if byte_len is not None:
        byte_len = _req_int(
            byte_len, _child(path, "version_byte_length"), minimum=1
        )
    if version is None and src is not None:
        raise _fail(_child(path, "version"), "version required with source")
    if version is not None and src is None:
        raise _fail(
            _child(path, "version_source"), "version_source required with version"
        )
    if version is None and byte_len is not None:
        raise _fail(
            _child(path, "version_byte_length"),
            "version_byte_length must be null when version is null",
        )
    if src == "content_hash":
        assert version is not None
        if not _HEX64_RE.fullmatch(version):
            raise _fail(
                _child(path, "version"),
                "content_hash version must be 64-char lowercase SHA-256",
            )
        if byte_len is None:
            raise _fail(
                _child(path, "version_byte_length"),
                "content_hash requires positive version_byte_length",
            )
    elif src == "upstream" and byte_len is not None:
        raise _fail(
            _child(path, "version_byte_length"),
            "upstream version forbids version_byte_length",
        )


def _validate_answer_identity(
    obj: Any, path: str, *, answer_text: str | None = None
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _fail(path, "expected answer_identity object")
    kind = obj.get("kind")
    if kind == "v2":
        data = _check_keys(obj, _ANS_V2_KEYS, frozenset(), path)
        _req_id(data["execution_id"], _child(path, "execution_id"))
        _req_id(data["message_id"], _child(path, "message_id"))
        _req_int(data["output_revision"], _child(path, "output_revision"))
    elif kind == "non_v2":
        data = _check_keys(obj, _ANS_NON_V2_KEYS, frozenset(), path)
        _req_id(data["answer_id"], _child(path, "answer_id"))
    else:
        raise _fail(_child(path, "kind"), "expected 'v2' or 'non_v2'")
    sha = _req_hex64(data["answer_sha256"], _child(path, "answer_sha256"))
    if answer_text is not None:
        expected = audit_common.sha256_bytes(answer_text.encode("utf-8"))
        if sha != expected:
            raise _fail(
                _child(path, "answer_sha256"),
                "answer_sha256 does not match answer UTF-8 bytes",
            )
    return data


def _validate_material_entry(obj: Any, path: str) -> None:
    data = _check_keys(obj, _MAT_KEYS, frozenset(), path)
    _check_version_triplet(data, path)
    _req_str(data["doc_id"], _child(path, "doc_id"), max_len=256)
    _req_enum(
        data["material_type"], _MATERIAL_TYPE, _child(path, "material_type")
    )
    channels = _req_list(
        data["source_channels"], _child(path, "source_channels"), min_len=1
    )
    for idx, ch in enumerate(channels):
        _req_enum(
            ch, _SOURCE_CHANNELS, f"{_child(path, 'source_channels')}[{idx}]"
        )
    _req_enum(
        data["acquisition_scope"],
        _ACQUISITION_SCOPE,
        _child(path, "acquisition_scope"),
    )


def _validate_candidate_locator(obj: Any, path: str) -> None:
    data = _check_keys(obj, _CAND_REQ, _CAND_OPT, path)
    _check_version_triplet(data, path)
    _req_str(data["doc_id"], _child(path, "doc_id"), max_len=256)
    _req_str(data["locator"], _child(path, "locator"), max_len=512)
    if "status" in data:
        _req_enum(data["status"], _CANDIDATE_STATUS, _child(path, "status"))


def _validate_original_citation(obj: Any, path: str) -> None:
    data = _check_keys(obj, _ORIG_KEYS, frozenset(), path)
    _check_version_triplet(data, path)
    _req_str(data["citation_ref"], _child(path, "citation_ref"), max_len=128)
    _req_str(data["doc_id"], _child(path, "doc_id"), max_len=256)
    acc = _req_enum(
        data["accessibility"], _ACCESSIBILITY, _child(path, "accessibility")
    )
    reason = _req_opt_str(
        data["inaccessible_reason"],
        _child(path, "inaccessible_reason"),
        non_blank=True,
    )
    rel = data["relation"]
    if rel is not None:
        rel = _req_enum(rel, _ORIG_RELATION, _child(path, "relation"))
    if acc == "inaccessible":
        if reason is None:
            raise _fail(
                _child(path, "inaccessible_reason"),
                "inaccessible citation requires inaccessible_reason",
            )
        if rel is not None:
            raise _fail(
                _child(path, "relation"),
                "inaccessible citation must keep relation null",
            )
    elif acc == "accessible":
        if reason is not None:
            raise _fail(
                _child(path, "inaccessible_reason"),
                "accessible citation forbids inaccessible_reason",
            )
    elif rel is not None:
        raise _fail(
            _child(path, "relation"),
            f"{acc} citation must keep relation null",
        )


def _validate_parent_binding(
    obj: Any, path: str, *, answer_sha256: str | None
) -> None:
    data = _check_keys(obj, _PARENT_BINDING_KEYS, frozenset(), path)
    _req_id(data["parent_claim_id"], _child(path, "parent_claim_id"))
    sel = _req_list(
        data["selected_occurrence_ids"],
        _child(path, "selected_occurrence_ids"),
        min_len=1,
    )
    for idx, occ_id in enumerate(sel):
        _req_id(occ_id, f"{_child(path, 'selected_occurrence_ids')}[{idx}]")
    sha = _req_hex64(data["answer_sha256"], _child(path, "answer_sha256"))
    if answer_sha256 is not None and sha != answer_sha256:
        raise _fail(
            _child(path, "answer_sha256"),
            "parent_binding answer_sha256 mismatch",
            conflict=True,
        )


def _validate_claim_item(
    obj: Any,
    path: str,
    *,
    seen_occ_ids: set[str],
    record_kind: str | None = None,
    answer_sha256: str | None = None,
    answer_text: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    data = _check_keys(obj, _CLAIM_REQ, _CLAIM_OPT, path)
    _req_id(data["claim_id"], _child(path, "claim_id"))
    _req_str(data["text"], _child(path, "text"))
    quals = _req_list(data["qualifiers"], _child(path, "qualifiers"))
    for idx, qual in enumerate(quals):
        _req_str(qual, f"{_child(path, 'qualifiers')}[{idx}]")
    in_scope = _req_bool(
        data["in_target_scope"], _child(path, "in_target_scope")
    )
    scope_status = _req_enum(
        data["scope_status"], _SCOPE_STATUS, _child(path, "scope_status")
    )
    if in_scope != (scope_status == "in_scope"):
        raise _fail(
            _child(path, "scope_status"),
            "scope_status disagrees with in_target_scope",
        )
    check_status = _req_enum(
        data["check_status"], _CHECK_STATUS, _child(path, "check_status")
    )
    _req_bool(data["has_conflict"], _child(path, "has_conflict"))
    inc_reason = _req_opt_str(
        data["incomplete_reason"],
        _child(path, "incomplete_reason"),
        non_blank=True,
    )
    if check_status == "incomplete" and inc_reason is None:
        raise _fail(
            _child(path, "incomplete_reason"),
            "incomplete claim requires incomplete_reason",
        )
    parent_binding = data.get("parent_binding")
    if parent_binding is not None:
        if record_kind == "initial":
            raise _fail(
                _child(path, "parent_binding"),
                "initial record forbids parent_binding",
            )
        _validate_parent_binding(
            parent_binding,
            _child(path, "parent_binding"),
            answer_sha256=answer_sha256,
        )
    occurrences = _req_list(
        data["occurrences"], _child(path, "occurrences"), min_len=1
    )
    occ_ids: list[str] = []
    for idx, occ_raw in enumerate(occurrences):
        occ_path = f"{_child(path, 'occurrences')}[{idx}]"
        occ = _check_keys(occ_raw, _OCC_KEYS, frozenset(), occ_path)
        occ_id = _req_id(occ["occurrence_id"], _child(occ_path, "occurrence_id"))
        if occ_id in seen_occ_ids:
            raise _fail(
                _child(occ_path, "occurrence_id"),
                f"duplicate occurrence_id: {occ_id}",
                conflict=True,
            )
        seen_occ_ids.add(occ_id)
        occ_ids.append(occ_id)
        quote = _req_str(occ["quote"], _child(occ_path, "quote"))
        _req_str(occ["context"], _child(occ_path, "context"), min_len=0)
        start = _req_int(occ["start"], _child(occ_path, "start"), minimum=0)
        end = _req_int(occ["end"], _child(occ_path, "end"), minimum=1)
        if end <= start:
            raise _fail(_child(occ_path, "end"), "end must be greater than start")
        if answer_text is not None:
            if end > len(answer_text) or answer_text[start:end] != quote:
                raise _fail(
                    _child(occ_path, "quote"),
                    "occurrence span does not match answer text",
                )
        _req_opt_id(occ["section_id"], _child(occ_path, "section_id"))
        cands = _req_list(
            occ["candidate_locators"], _child(occ_path, "candidate_locators")
        )
        for c_idx, cand in enumerate(cands):
            _validate_candidate_locator(
                cand, f"{_child(occ_path, 'candidate_locators')}[{c_idx}]"
            )
        cits = _req_list(
            occ["original_citations"], _child(occ_path, "original_citations")
        )
        for c_idx, cit in enumerate(cits):
            _validate_original_citation(
                cit, f"{_child(occ_path, 'original_citations')}[{c_idx}]"
            )
    return data, occ_ids


def _validate_evidence_row(
    obj: Any,
    path: str,
    *,
    claims_by_id: dict[str, dict[str, Any]] | None = None,
    occ_to_claim: dict[str, str] | None = None,
    record_kind: str | None = None,
    seen_row_keys: set[tuple[str, str | None, str | None, str | None]]
    | None = None,
) -> dict[str, Any]:
    data = _check_keys(obj, _ROW_REQ, _ROW_OPT, path)
    claim_id = _req_id(data["claim_id"], _child(path, "claim_id"))
    text = _req_str(data["text"], _child(path, "text"))
    doc_id = _req_opt_str(data["doc_id"], _child(path, "doc_id"), max_len=256)
    _check_version_triplet(data, path)
    locator = _req_opt_str(
        data["locator"], _child(path, "locator"), max_len=512
    )
    relation = _req_enum(
        data["relation"], _ROW_RELATION, _child(path, "relation")
    )
    snippet = _req_opt_str(
        data.get("snippet"),
        _child(path, "snippet"),
        max_len=MAX_SNIPPET_CODEPOINTS,
    )
    doc_title = _req_opt_str(data.get("doc_title"), _child(path, "doc_title"))
    origin = data.get("verification_origin")
    if origin is not None:
        _req_enum(
            origin, _VERIFICATION_ORIGIN, _child(path, "verification_origin")
        )
    if claims_by_id is not None:
        if claim_id not in claims_by_id:
            raise _fail(
                _child(path, "claim_id"),
                f"orphan claim_id foreign key: {claim_id}",
            )
        claim = claims_by_id[claim_id]
        if text != claim["text"]:
            raise _fail(
                _child(path, "text"),
                "row text disagrees with claim_inventory text",
                conflict=True,
            )
        if claim["check_status"] in _NO_EVIDENCE_STATUS:
            raise _fail(
                _child(path, "claim_id"),
                f"claim check_status={claim['check_status']} forbids evidence",
            )
        if relation == "unsupported" and claim["check_status"] != "complete":
            raise _fail(
                _child(path, "relation"),
                "unsupported requires claim check_status='complete'",
            )
    assocs = _req_list(data["associations"], _child(path, "associations"))
    for idx, assoc_raw in enumerate(assocs):
        a_path = f"{_child(path, 'associations')}[{idx}]"
        assoc = _check_keys(assoc_raw, _ASSOC_KEYS, frozenset(), a_path)
        _req_opt_id(assoc["occurrence_id"], _child(a_path, "occurrence_id"))
        scope = _req_enum(
            assoc["source_scope"], _SOURCE_SCOPE, _child(a_path, "source_scope")
        )
        if record_kind == "initial" and scope == "supplement":
            raise _fail(
                _child(a_path, "source_scope"),
                "initial record forbids supplement source_scope",
            )
    if doc_id is None:
        if relation != "unsupported":
            raise _fail(
                _child(path, "relation"),
                "doc_id=null is allowed only for relation='unsupported'",
            )
        for field in _DOC_NULL_FIELDS:
            if data.get(field) is not None:
                raise _fail(
                    _child(path, field),
                    f"{field} must be null when doc_id is null",
                )
    else:
        if relation == "unsupported":
            raise _fail(
                _child(path, "doc_id"),
                "relation='unsupported' requires doc_id=null",
            )
        if locator is None:
            raise _fail(
                _child(path, "locator"),
                "locator required when doc_id is set",
            )
    if seen_row_keys is not None:
        key = (claim_id, doc_id, data["version"], locator)
        if key in seen_row_keys:
            raise _fail(path, "duplicate evidence row key", conflict=True)
        seen_row_keys.add(key)
    if occ_to_claim is not None:
        for idx, assoc in enumerate(assocs):
            occ_id = assoc["occurrence_id"]
            if occ_id is not None and occ_to_claim.get(occ_id) != claim_id:
                raise _fail(
                    f"{_child(path, 'associations')}[{idx}].occurrence_id",
                    f"unknown or mismatched occurrence_id: {occ_id}",
                )
    return {**data, "snippet": snippet, "doc_title": doc_title}


def _check_evidence_table_invariants(
    rows: list[Any],
    *,
    claims_by_id: dict[str, dict[str, Any]],
    occ_to_claim: dict[str, str],
    record_kind: str,
    path_fn: Any,
) -> None:
    seen_row_keys: set[tuple[str, str | None, str | None, str | None]] = set()
    claim_row_indices: dict[str, list[int]] = {}
    unsupported_claims: set[str] = set()
    for idx, raw_row in enumerate(rows):
        row_path = path_fn(idx)
        _validate_evidence_row(
            raw_row,
            row_path,
            claims_by_id=claims_by_id,
            occ_to_claim=occ_to_claim,
            record_kind=record_kind,
            seen_row_keys=seen_row_keys,
        )
        cid = raw_row["claim_id"]
        claim_row_indices.setdefault(cid, []).append(idx)
        if raw_row["relation"] == "unsupported":
            unsupported_claims.add(cid)
    for cid in sorted(unsupported_claims):
        indices = claim_row_indices[cid]
        if len(indices) > 1:
            raise _fail(
                path_fn(indices[1]),
                "unsupported row cannot coexist with other rows for claim",
            )


def _check_record_header_invariants(
    *,
    record_kind: str,
    verification_id: str,
    parent_verification_id: str | None,
    inventory_status: str,
    verification_status: str,
    incomplete_reason: str | None,
    path_prefix: str = "",
    allow_not_collected: bool = False,
) -> None:
    parent_path = _child(path_prefix, "parent_verification_id")
    if record_kind == "initial" and parent_verification_id is not None:
        raise _fail(
            parent_path, "initial record forbids parent_verification_id"
        )
    if record_kind in ("supplement", "recheck"):
        if parent_verification_id is None:
            raise _fail(
                parent_path, f"{record_kind} requires parent_verification_id"
            )
        if parent_verification_id == verification_id:
            raise _fail(
                parent_path,
                "parent_verification_id cannot self-link",
                conflict=True,
            )
    if not allow_not_collected and inventory_status == "not_collected":
        raise _fail(
            _child(path_prefix, "inventory_status"),
            "collected record forbids inventory_status='not_collected'",
        )
    if verification_status == "incomplete" and incomplete_reason is None:
        raise _fail(
            _child(path_prefix, "incomplete_reason"),
            "incomplete record requires incomplete_reason",
        )


def _validate_bundle(
    obj: Any, *, answer_text: str | None = None
) -> dict[str, Any]:
    data = _check_keys(obj, _BUNDLE_KEYS, frozenset(), "")
    _req_const(data["schema_version"], SCHEMA_VERSION, "schema_version")
    identity = _validate_answer_identity(
        data["answer_identity"], "answer_identity", answer_text=answer_text
    )
    ver_id = _req_id(data["verification_id"], "verification_id")
    record_kind = _req_enum(data["record_kind"], _RECORD_KIND, "record_kind")
    parent_id = _req_opt_id(
        data["parent_verification_id"], "parent_verification_id"
    )
    _req_str(data["scope_summary"], "scope_summary")
    inv_status = _req_enum(
        data["inventory_status"], _INVENTORY_STATUS, "inventory_status"
    )
    ver_status = _req_enum(
        data["verification_status"], _VERIFICATION_STATUS, "verification_status"
    )
    inc_reason = _req_opt_str(
        data["incomplete_reason"], "incomplete_reason", non_blank=True
    )
    _check_record_header_invariants(
        record_kind=record_kind,
        verification_id=ver_id,
        parent_verification_id=parent_id,
        inventory_status=inv_status,
        verification_status=ver_status,
        incomplete_reason=inc_reason,
        allow_not_collected=True,
    )
    claim_count = _req_int(data["claim_count"], "claim_count")
    row_count = _req_int(data["row_count"], "row_count")
    materials = _req_list(data["material_summary"], "material_summary")
    for idx, mat in enumerate(materials):
        _validate_material_entry(mat, f"material_summary[{idx}]")
    inventory = _req_list(data["claim_inventory"], "claim_inventory")
    evidence = _req_list(data["claim_evidence"], "claim_evidence")
    if inv_status == "not_collected" and (inventory or evidence):
        raise _fail(
            "inventory_status",
            "not_collected inventory forbids claim or evidence rows",
        )
    claims_by_id: dict[str, dict[str, Any]] = {}
    seen_occ_ids: set[str] = set()
    occ_to_claim: dict[str, str] = {}
    for idx, raw_claim in enumerate(inventory):
        c_path = f"claim_inventory[{idx}]"
        claim, occ_ids = _validate_claim_item(
            raw_claim,
            c_path,
            seen_occ_ids=seen_occ_ids,
            record_kind=record_kind,
            answer_sha256=identity["answer_sha256"],
            answer_text=answer_text,
        )
        cid = claim["claim_id"]
        if cid in claims_by_id:
            raise _fail(
                _child(c_path, "claim_id"),
                f"duplicate claim_id: {cid}",
                conflict=True,
            )
        claims_by_id[cid] = claim
        for occ_id in occ_ids:
            occ_to_claim[occ_id] = cid
    _check_evidence_table_invariants(
        evidence,
        claims_by_id=claims_by_id,
        occ_to_claim=occ_to_claim,
        record_kind=record_kind,
        path_fn=lambda i: f"claim_evidence[{i}]",
    )
    if claim_count != len(inventory):
        raise _fail("claim_count", "claim_count does not match inventory")
    if row_count != len(evidence):
        raise _fail("row_count", "row_count does not match claim_evidence")
    return data


def read_bundle(
    raw: bytes, *, answer_text: str | None = None
) -> dict[str, Any]:
    """Parse and strictly validate a standalone C3 v2 EvidenceBundle."""
    parsed = parse_strict_json(raw, field_path="bundle")
    return _validate_bundle(parsed, answer_text=answer_text)


def _validate_evidence_ref(obj: Any, path: str) -> dict[str, Any]:
    data = _check_keys(obj, _REF_KEYS, frozenset(), path)
    _req_const(data["kind"], "artifact", _child(path, "kind"))
    _req_id(data["id"], _child(path, "id"))
    _req_const(
        data["artifact_type"], "claim_evidence", _child(path, "artifact_type")
    )
    _req_const(
        data["schema_version"], SCHEMA_VERSION, _child(path, "schema_version")
    )
    _validate_answer_identity(
        data["answer_identity"], _child(path, "answer_identity")
    )
    _req_id(data["verification_id"], _child(path, "verification_id"))
    _req_id(data["view_id"], _child(path, "view_id"))
    _req_int(data["claim_count"], _child(path, "claim_count"))
    _req_int(data["row_count"], _child(path, "row_count"))
    _req_int(data["size_bytes"], _child(path, "size_bytes"))
    _req_hex64(data["content_sha256"], _child(path, "content_sha256"))
    return data


def read_evidence_ref(raw: bytes) -> dict[str, Any]:
    """Parse and validate a standalone EvidenceRef."""
    return _validate_evidence_ref(parse_strict_json(raw, field_path="ref"), "")


def read_delivery_envelope(raw: bytes) -> dict[str, Any]:
    """Parse and validate a tri-state ClaimEvidenceDeliveryEnvelope."""
    data = _check_keys(
        parse_strict_json(raw, field_path="delivery_envelope"),
        _ENVELOPE_REQ,
        _ENVELOPE_OPT,
        "",
    )
    _req_const(data["schema_version"], SCHEMA_VERSION, "schema_version")
    state = _req_enum(
        data["delivery_state"], _DELIVERY_STATE, "delivery_state"
    )
    bundle = data.get("bundle")
    meta = data.get("transport_metadata")
    ref = data.get("claim_evidence_ref")
    reason = data.get("unavailable_reason")

    if state == "inline":
        if (
            bundle is None
            or meta is None
            or ref is not None
            or reason is not None
        ):
            raise _fail("delivery_state", "inline field matrix violation")
        validated_bundle = _validate_bundle(bundle)
        if validated_bundle["answer_identity"]["kind"] == "v2":
            raise _fail(
                "delivery_state", "Execution V2 forbids inline delivery"
            )
        checked_meta = _check_keys(
            meta, _META_KEYS, frozenset(), "transport_metadata"
        )
        size_bytes = _req_int(
            checked_meta["size_bytes"], "transport_metadata.size_bytes"
        )
        sha = _req_hex64(
            checked_meta["content_sha256"], "transport_metadata.content_sha256"
        )
        c_count = _req_int(
            checked_meta["claim_count"], "transport_metadata.claim_count"
        )
        r_count = _req_int(
            checked_meta["row_count"], "transport_metadata.row_count"
        )
        _req_id(checked_meta["view_id"], "transport_metadata.view_id")
        canon = audit_common.canonical_json_bytes(validated_bundle)
        if (
            size_bytes != len(canon)
            or sha != audit_common.sha256_bytes(canon)
            or c_count != validated_bundle["claim_count"]
            or r_count != validated_bundle["row_count"]
        ):
            raise _fail(
                "transport_metadata",
                "transport_metadata does not match canonical bundle",
            )
    elif state == "reference":
        if (
            ref is None
            or bundle is not None
            or meta is not None
            or reason is not None
        ):
            raise _fail("delivery_state", "reference field matrix violation")
        _validate_evidence_ref(ref, "claim_evidence_ref")
    else:
        if bundle is not None or meta is not None or ref is not None:
            raise _fail("delivery_state", "unavailable field matrix violation")
        _req_str(reason, "unavailable_reason", non_blank=True)
    return data


def read_legacy_uncollected(raw: bytes) -> dict[str, Any]:
    """Parse and validate a LegacyUncollectedEnvelope (S6)."""
    data = _check_keys(
        parse_strict_json(raw, field_path="legacy_uncollected"),
        _LEGACY_REQ,
        _LEGACY_OPT,
        "",
    )
    _req_const(data["status"], "unverified", "status")
    _req_const(data["reason"], "legacy_not_collected", "reason")
    _validate_answer_identity(data["answer_identity"], "answer_identity")
    src_ver = data.get("source_schema_version")
    if src_ver is not None:
        _req_const(src_ver, 1, "source_schema_version")
    return data


def _validate_targets(obj: Any, path: str) -> dict[str, Any]:
    data = _check_keys(obj, frozenset(), _TARGETS_OPT, path)
    sec = _req_list(data.get("section_ids", []), _child(path, "section_ids"))
    for idx, val in enumerate(sec):
        _req_id(val, f"{_child(path, 'section_ids')}[{idx}]")
    quotes = _req_list(data.get("quotes", []), _child(path, "quotes"))
    for idx, val in enumerate(quotes):
        _req_str(val, f"{_child(path, 'quotes')}[{idx}]")
    cids = _req_list(data.get("claim_ids", []), _child(path, "claim_ids"))
    for idx, val in enumerate(cids):
        _req_id(val, f"{_child(path, 'claim_ids')}[{idx}]")
    return data


def read_verification_request(raw: bytes) -> dict[str, Any]:
    """Parse and validate a VerificationRequest (initial vs recheck)."""
    data = _check_keys(
        parse_strict_json(raw, field_path="verification_request"),
        _REQ_REQ,
        _REQ_OPT,
        "",
    )
    kind = _req_enum(data["request_kind"], _REQUEST_KIND, "request_kind")
    mode = data.get("mode")
    targets = data.get("targets")
    supplement = data.get("supplement")
    recheck_of = data.get("recheck_of")
    if kind == "initial":
        if recheck_of is not None:
            raise _fail("request_kind", "initial request forbids recheck_of")
        checked_mode = _req_enum(mode, _REQUEST_MODE, "mode")
        if supplement is not None:
            _req_bool(supplement, "supplement")
        if targets is not None:
            checked_targets = _validate_targets(targets, "targets")
        else:
            checked_targets = None
        if checked_mode == "selected":
            if checked_targets is None or not (
                checked_targets.get("section_ids")
                or checked_targets.get("quotes")
                or checked_targets.get("claim_ids")
            ):
                raise _fail(
                    "targets", "mode='selected' requires non-empty targets"
                )
    else:
        if mode is not None or targets is not None or supplement is not None:
            raise _fail(
                "request_kind", "recheck forbids mode, targets, and supplement"
            )
        _req_id(recheck_of, "recheck_of")
    return data


def read_evidence_page(raw: bytes) -> dict[str, Any]:
    """Parse and validate a paginated EvidencePage."""
    data = _check_keys(
        parse_strict_json(raw, field_path="evidence_page"),
        _PAGE_REQ,
        _PAGE_OPT,
        "",
    )
    _req_const(data["schema_version"], SCHEMA_VERSION, "schema_version")
    view = _req_enum(data["view"], _PAGE_VIEW, "view")
    claim_id = _req_opt_id(data.get("claim_id"), "claim_id")
    _validate_answer_identity(data["answer_identity"], "answer_identity")
    _req_id(data["verification_id"], "verification_id")
    _req_hex64(data["content_sha256"], "content_sha256")
    _req_id(data["view_id"], "view_id")
    offset = _req_int(data["offset"], "offset")
    limit = _req_int(data["limit"], "limit", minimum=1)
    total = _req_int(data["total"], "total")
    items = _req_list(data["items"], "items")
    next_cursor = _req_opt_str(data["next_cursor"], "next_cursor")
    page_sha = _req_hex64(data["page_sha256"], "page_sha256")
    body = {k: v for k, v in data.items() if k != "page_sha256"}
    if audit_common.canonical_json_digest(body) != page_sha:
        raise _fail("page_sha256", "page_sha256 digest mismatch")
    if len(items) > limit or offset + len(items) > total:
        raise _fail("offset", "page bounds exceed limit or total")
    if (next_cursor is None) != (offset + len(items) == total):
        raise _fail("next_cursor", "next_cursor disagrees with page bounds")
    if view == "inventory":
        if claim_id is not None:
            raise _fail("claim_id", "inventory page requires claim_id=null")
        seen_cids: set[str] = set()
        seen_occs: set[str] = set()
        for idx, item in enumerate(items):
            claim, _ = _validate_claim_item(
                item, f"items[{idx}]", seen_occ_ids=seen_occs
            )
            if claim["claim_id"] in seen_cids:
                raise _fail(
                    f"items[{idx}].claim_id",
                    "duplicate claim_id in page",
                    conflict=True,
                )
            seen_cids.add(claim["claim_id"])
    else:
        if claim_id is None:
            raise _fail("claim_id", "detail page requires claim_id")
        for idx, item in enumerate(items):
            row = _validate_evidence_row(item, f"items[{idx}]")
            if row["claim_id"] != claim_id:
                raise _fail(
                    f"items[{idx}].claim_id",
                    "detail item claim_id does not match page claim_id",
                )
    return data


def read_view_renewal(raw: bytes) -> dict[str, Any]:
    """Parse and validate a ViewRenewalResult."""
    data = _check_keys(
        parse_strict_json(raw, field_path="view_renewal"),
        _RENEWAL_KEYS,
        frozenset(),
        "",
    )
    _req_const(data["schema_version"], SCHEMA_VERSION, "schema_version")
    ver_id = _req_id(data["verification_id"], "verification_id")
    ref = _validate_evidence_ref(
        data["claim_evidence_ref"], "claim_evidence_ref"
    )
    if ref["verification_id"] != ver_id:
        raise _fail(
            "claim_evidence_ref.verification_id",
            "renewed ref verification_id mismatch",
            conflict=True,
        )
    _req_int(data["redacted_material_count"], "redacted_material_count")
    reasons = _req_list(
        data["missing_material_reasons"], "missing_material_reasons"
    )
    for idx, val in enumerate(reasons):
        _req_str(val, f"missing_material_reasons[{idx}]")
    return data


def read_review_binding(raw: bytes) -> dict[str, Any]:
    """Parse and validate a ReviewVerificationBinding (E2)."""
    data = _check_keys(
        parse_strict_json(raw, field_path="review_binding"),
        _BINDING_REQ,
        _BINDING_OPT,
        "",
    )
    _req_const(data["schema_version"], SCHEMA_VERSION, "schema_version")
    identity = _validate_answer_identity(
        data["answer_identity"], "answer_identity"
    )
    ver_id = _req_id(data["verification_id"], "verification_id")
    answer_sha = _req_hex64(data["answer_sha256"], "answer_sha256")
    if answer_sha != identity["answer_sha256"]:
        raise _fail(
            "answer_sha256",
            "answer_sha256 disagrees with answer_identity",
            conflict=True,
        )
    state = _req_enum(
        data["delivery_state"], _DELIVERY_STATE, "delivery_state"
    )
    if identity["kind"] == "v2" and state == "inline":
        raise _fail("delivery_state", "Execution V2 forbids inline binding")
    ref = data.get("claim_evidence_ref")
    unavailable = _req_opt_str(
        data.get("unavailable_reason"), "unavailable_reason", non_blank=True
    )
    status = _req_enum(
        data["verification_status"],
        _VERIFICATION_STATUS,
        "verification_status",
    )
    incomplete = _req_opt_str(
        data.get("incomplete_reason"), "incomplete_reason", non_blank=True
    )
    if state == "reference":
        if ref is None or unavailable is not None:
            raise _fail("delivery_state", "reference binding matrix violation")
        checked_ref = _validate_evidence_ref(ref, "claim_evidence_ref")
        if checked_ref["verification_id"] != ver_id:
            raise _fail(
                "claim_evidence_ref.verification_id",
                "binding ref verification_id mismatch",
                conflict=True,
            )
        if checked_ref["answer_identity"] != identity:
            raise _fail(
                "claim_evidence_ref.answer_identity",
                "binding ref answer_identity mismatch",
                conflict=True,
            )
    elif state == "unavailable":
        if ref is not None or unavailable is None:
            raise _fail(
                "delivery_state", "unavailable binding matrix violation"
            )
    elif ref is not None or unavailable is not None:
        raise _fail("delivery_state", "inline binding matrix violation")
    if status == "incomplete" and incomplete is None:
        raise _fail(
            "incomplete_reason",
            "incomplete review binding requires incomplete_reason",
        )
    return data


def _parse_export_line(obj: Any, line_idx: int) -> dict[str, Any]:
    path = f"line[{line_idx}]"
    if not isinstance(obj, dict):
        raise _fail(path, "expected JSON object line")
    line_type = _req_enum(
        obj.get("line_type"), _LINE_TYPE, _child(path, "line_type")
    )
    key_map = {
        "header": _HEADER_KEYS,
        "claim": _CLAIM_LINE_KEYS,
        "evidence": _EVIDENCE_LINE_KEYS,
        "end": _END_KEYS,
    }
    data = _check_keys(obj, key_map[line_type], frozenset(), path)
    _req_const(
        data["schema_version"], SCHEMA_VERSION, _child(path, "schema_version")
    )
    _req_id(data["batch_id"], _child(path, "batch_id"))
    _req_int(data["record_seq"], _child(path, "record_seq"), minimum=1)
    _req_int(data["line_seq"], _child(path, "line_seq"), minimum=1)
    _req_enum(
        data["provenance_scope"],
        _PROVENANCE_SCOPE,
        _child(path, "provenance_scope"),
    )
    _req_enum(
        data["bundle_state"], _BUNDLE_STATE, _child(path, "bundle_state")
    )
    if line_type == "header":
        _validate_answer_identity(
            data["answer_identity"], _child(path, "answer_identity")
        )
        _req_opt_id(data["verification_id"], _child(path, "verification_id"))
        if data["record_kind"] is not None:
            _req_enum(
                data["record_kind"], _RECORD_KIND, _child(path, "record_kind")
            )
        _req_opt_id(
            data["parent_verification_id"],
            _child(path, "parent_verification_id"),
        )
        _req_enum(
            data["inventory_status"],
            _INVENTORY_STATUS,
            _child(path, "inventory_status"),
        )
        _req_enum(
            data["verification_status"],
            _VERIFICATION_STATUS,
            _child(path, "verification_status"),
        )
        _req_opt_str(
            data["incomplete_reason"],
            _child(path, "incomplete_reason"),
            non_blank=True,
        )
        _req_int(data["claim_count"], _child(path, "claim_count"))
        _req_int(data["row_count"], _child(path, "row_count"))
        if data["content_sha256"] is not None:
            _req_hex64(data["content_sha256"], _child(path, "content_sha256"))
    elif line_type in ("claim", "evidence"):
        _req_id(data["verification_id"], _child(path, "verification_id"))
    else:
        _req_opt_id(data["verification_id"], _child(path, "verification_id"))
        _req_int(data["claim_count"], _child(path, "claim_count"))
        _req_int(data["row_count"], _child(path, "row_count"))
        _req_int(data["line_count"], _child(path, "line_count"), minimum=1)
        if data["content_sha256"] is not None:
            _req_hex64(data["content_sha256"], _child(path, "content_sha256"))
    return data


def _validate_export_record(rec_lines: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rec_lines) < 2:
        raise _fail("counts", "export record requires header and end lines")
    for expected_seq, line in enumerate(rec_lines, start=1):
        if line["line_seq"] != expected_seq:
            raise _fail("line_seq", "line_seq must be contiguous from 1")
    header = rec_lines[0]
    end = rec_lines[-1]
    if header["line_type"] != "header":
        raise _fail("header", "record must start with header line")
    if end["line_type"] != "end":
        raise _fail("end", "record must end with end line")
    state = header["bundle_state"]
    if state == "unverified":
        if (
            header["inventory_status"] != "not_collected"
            or header["verification_status"] in ("complete", "running")
            or header["verification_id"] is not None
            or header["record_kind"] is not None
            or header["parent_verification_id"] is not None
            or header["content_sha256"] is not None
            or header["claim_count"] != 0
            or header["row_count"] != 0
        ):
            raise _fail("header.bundle_state", "invalid unverified header")
    elif state == "empty":
        if (
            header["claim_count"] != 0
            or header["row_count"] != 0
            or header["verification_id"] is None
            or header["record_kind"] is None
            or header["content_sha256"] is None
        ):
            raise _fail("header.bundle_state", "invalid empty header")
        _check_record_header_invariants(
            record_kind=header["record_kind"],
            verification_id=header["verification_id"],
            parent_verification_id=header["parent_verification_id"],
            inventory_status=header["inventory_status"],
            verification_status=header["verification_status"],
            incomplete_reason=header["incomplete_reason"],
            path_prefix="header",
        )
    else:
        if (
            header["claim_count"] + header["row_count"] <= 0
            or header["verification_id"] is None
            or header["record_kind"] is None
            or header["content_sha256"] is None
        ):
            raise _fail("header.bundle_state", "invalid present header")
        _check_record_header_invariants(
            record_kind=header["record_kind"],
            verification_id=header["verification_id"],
            parent_verification_id=header["parent_verification_id"],
            inventory_status=header["inventory_status"],
            verification_status=header["verification_status"],
            incomplete_reason=header["incomplete_reason"],
            path_prefix="header",
        )

    for field in (
        "batch_id",
        "verification_id",
        "provenance_scope",
        "bundle_state",
        "claim_count",
        "row_count",
        "content_sha256",
    ):
        if header[field] != end[field]:
            raise _fail("counts", f"header/end mismatch on {field}")

    claim_lines: list[dict[str, Any]] = []
    evidence_lines: list[dict[str, Any]] = []
    seen_evidence = False
    for line in rec_lines[1:-1]:
        ltype = line["line_type"]
        if ltype not in ("claim", "evidence"):
            raise _fail(f"{ltype}.line_type", "unexpected inner line_type")
        if state in ("empty", "unverified"):
            raise _fail(
                f"{ltype}.bundle_state",
                f"bundle_state={state} forbids {ltype} lines",
            )
        for field in (
            "batch_id",
            "verification_id",
            "provenance_scope",
            "bundle_state",
        ):
            if line[field] != header[field]:
                raise _fail(
                    f"{ltype}.{field}",
                    f"inner line {field} disagrees with header",
                )
        if ltype == "claim":
            if seen_evidence:
                raise _fail(
                    "claim.line_seq", "claim lines must precede evidence lines"
                )
            claim_lines.append(line)
        else:
            seen_evidence = True
            evidence_lines.append(line)

    if (
        len(claim_lines) != header["claim_count"]
        or len(evidence_lines) != header["row_count"]
        or end["line_count"] != len(rec_lines)
        or end["line_count"] != 2 + header["claim_count"] + header["row_count"]
    ):
        raise _fail("counts", "export record line/claim/row count mismatch")

    if state == "present":
        assert header["record_kind"] is not None
        claims_by_id: dict[str, dict[str, Any]] = {}
        seen_occ_ids: set[str] = set()
        occ_to_claim: dict[str, str] = {}
        for idx, cline in enumerate(claim_lines):
            claim, occ_ids = _validate_claim_item(
                cline["claim"],
                f"record[{header['record_seq']}].claim[{idx}]",
                seen_occ_ids=seen_occ_ids,
                record_kind=header["record_kind"],
                answer_sha256=header["answer_identity"]["answer_sha256"],
            )
            cid = claim["claim_id"]
            if cid in claims_by_id:
                raise _fail(
                    f"record[{header['record_seq']}].claim[{idx}].claim_id",
                    f"duplicate claim_id: {cid}",
                    conflict=True,
                )
            claims_by_id[cid] = claim
            for occ_id in occ_ids:
                occ_to_claim[occ_id] = cid
        _check_evidence_table_invariants(
            [eline["evidence"] for eline in evidence_lines],
            claims_by_id=claims_by_id,
            occ_to_claim=occ_to_claim,
            record_kind=header["record_kind"],
            path_fn=lambda i: f"record[{header['record_seq']}].evidence[{i}]",
        )
    return {
        "record_seq": header["record_seq"],
        "batch_id": header["batch_id"],
        "verification_id": header["verification_id"],
        "provenance_scope": header["provenance_scope"],
        "bundle_state": state,
        "lines": rec_lines,
    }


def read_jsonl_export(raw: bytes) -> list[dict[str, Any]]:
    """Parse and validate a multi-record Web JSONL claim-evidence export."""
    if not isinstance(raw, (bytes, bytearray)):
        raise _fail("root", "expected raw JSONL bytes")
    data = bytes(raw)
    if data.startswith(b"\xef\xbb\xbf"):
        raise _fail("root", "byte order mark is not allowed")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail("root", "invalid UTF-8") from exc
    if not text:
        raise _fail("root", "empty JSONL export")
    has_trailing_lf = text.endswith("\n")
    trimmed = text[:-1] if has_trailing_lf else text
    parts = trimmed.split("\n")
    last = len(parts) - 1
    raw_lines = [
        line[:-1] if (i < last or has_trailing_lf) and line.endswith("\r") else line
        for i, line in enumerate(parts)
    ]
    for idx, line in enumerate(raw_lines, start=1):
        if "\r" in line:
            raise _fail(f"line[{idx}]", "unexpected bare carriage return")
    parsed_lines = [
        _parse_export_line(
            parse_strict_json(
                raw_line.encode("utf-8"), field_path=f"line[{idx}]"
            ),
            idx,
        )
        for idx, raw_line in enumerate(raw_lines, start=1)
    ]
    groups: list[list[dict[str, Any]]] = []
    for line in parsed_lines:
        if not groups or line["record_seq"] != groups[-1][0]["record_seq"]:
            groups.append([line])
        else:
            groups[-1].append(line)
    for expected_rec, group in enumerate(groups, start=1):
        if group[0]["record_seq"] != expected_rec:
            raise _fail("record_seq", "record_seq must be contiguous from 1")
    return [_validate_export_record(group) for group in groups]


def reconstruct_s19_bundle(raw: bytes) -> dict[str, Any]:
    """Deterministically reconstruct and validate the S19 size-boundary bundle."""
    recipe = _check_keys(
        parse_strict_json(raw, field_path="s19_recipe"),
        _RECIPE_KEYS,
        frozenset(),
        "",
    )
    _req_const(recipe["recipe_version"], 1, "recipe_version")
    _req_const(recipe["schema_version"], SCHEMA_VERSION, "schema_version")
    _req_const(recipe["answer_identity_kind"], "v2", "answer_identity_kind")
    claim_def = _check_keys(
        recipe["claim_defaults"], _RECIPE_CLAIM_KEYS, frozenset(), "claim_defaults"
    )
    occ_def = _check_keys(
        recipe["occurrence_defaults"],
        _RECIPE_OCC_KEYS,
        frozenset(),
        "occurrence_defaults",
    )
    row_def = _check_keys(
        recipe["row_defaults"], _RECIPE_ROW_KEYS, frozenset(), "row_defaults"
    )
    answer_text = _req_str(recipe["answer_text"], "answer_text")
    pad_char = _req_str(recipe["pad_char"], "pad_char", max_len=1)
    pad_len = _req_int(recipe["snippet_pad_length"], "snippet_pad_length")
    pad = pad_char * pad_len

    evidence: list[dict[str, Any]] = []
    groups = _req_list(recipe["row_groups"], "row_groups", min_len=1)
    for g_idx, raw_group in enumerate(groups):
        g_path = f"row_groups[{g_idx}]"
        group = _check_keys(raw_group, _RECIPE_GROUP_KEYS, frozenset(), g_path)
        relation = _req_enum(
            group["relation"], _ROW_RELATION, _child(g_path, "relation")
        )
        count = _req_int(group["count"], _child(g_path, "count"), minimum=1)
        base = _req_int(group["index_base"], _child(g_path, "index_base"))
        width = _req_int(
            group["index_width"], _child(g_path, "index_width"), minimum=1
        )
        loc_offset = _req_int(
            group["locator_index_offset"],
            _child(g_path, "locator_index_offset"),
        )
        for i in range(count):
            idx_num = base + i
            subs = {
                "{index}": str(idx_num).zfill(width),
                "{locator_index}": str(idx_num + loc_offset),
                "{pad}": pad,
            }

            def _expand(template: str) -> str:
                out = template
                for token, value in subs.items():
                    out = out.replace(token, value)
                return out

            evidence.append(
                {
                    "claim_id": claim_def["claim_id"],
                    "text": claim_def["text"],
                    "doc_id": _expand(group["doc_id_template"]),
                    "version": row_def["version"],
                    "version_source": row_def["version_source"],
                    "version_byte_length": row_def["version_byte_length"],
                    "locator": _expand(group["locator_template"]),
                    "relation": relation,
                    "snippet": _expand(group["snippet_template"]),
                    "doc_title": _expand(group["doc_title_template"]),
                    "verification_origin": row_def["verification_origin"],
                    "associations": [
                        {
                            "occurrence_id": occ_def["occurrence_id"],
                            "source_scope": row_def["source_scope"],
                        }
                    ],
                }
            )

    bundle: dict[str, Any] = {
        "schema_version": recipe["schema_version"],
        "answer_identity": {
            "kind": "v2",
            "execution_id": recipe["execution_id"],
            "message_id": recipe["message_id"],
            "output_revision": recipe["output_revision"],
            "answer_sha256": audit_common.sha256_bytes(
                answer_text.encode("utf-8")
            ),
        },
        "verification_id": recipe["verification_id"],
        "record_kind": recipe["record_kind"],
        "parent_verification_id": recipe["parent_verification_id"],
        "scope_summary": recipe["scope_summary"],
        "inventory_status": recipe["inventory_status"],
        "verification_status": recipe["verification_status"],
        "incomplete_reason": recipe["incomplete_reason"],
        "claim_count": 1,
        "row_count": len(evidence),
        "material_summary": recipe["material_summary"],
        "claim_inventory": [
            {
                **claim_def,
                "occurrences": [
                    {
                        **occ_def,
                        "context": answer_text,
                        "start": 0,
                        "end": len(answer_text),
                    }
                ],
            }
        ],
        "claim_evidence": evidence,
    }
    return read_bundle(
        audit_common.canonical_json_bytes(bundle), answer_text=answer_text
    )


def check_s21_vectors(
    raw: bytes, benchmark_vectors: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Verify S21 canonical JSON encoding and digests via audit_common."""
    doc = _check_keys(
        parse_strict_json(raw, field_path="s21_vectors"),
        frozenset({"vectors"}),
        frozenset(),
        "",
    )
    items = _req_list(doc["vectors"], "vectors", min_len=1)
    expected_by_id = {entry["id"]: entry for entry in benchmark_vectors}
    results: list[dict[str, str]] = []
    for idx, item in enumerate(items):
        entry = _check_keys(
            item, frozenset({"id", "raw_json"}), frozenset(), f"vectors[{idx}]"
        )
        vec_id = _req_str(entry["id"], f"vectors[{idx}].id")
        raw_json = _req_str(entry["raw_json"], f"vectors[{idx}].raw_json")
        if vec_id not in expected_by_id:
            raise _fail(f"vectors[{idx}].id", f"unknown benchmark id: {vec_id}")
        exp = expected_by_id[vec_id]
        parsed = parse_strict_json(
            raw_json.encode("utf-8"), field_path=f"vectors[{idx}].raw_json"
        )
        canon_bytes = audit_common.canonical_json_bytes(parsed)
        canon_text = canon_bytes.decode("utf-8")
        digest = audit_common.sha256_bytes(canon_bytes)
        if canon_text != exp["expected_canonical_utf8"]:
            raise _fail(
                f"vectors[{idx}].raw_json", "canonical UTF-8 mismatch"
            )
        if digest != exp["expected_sha256"]:
            raise _fail(f"vectors[{idx}].raw_json", "canonical SHA-256 mismatch")
        results.append({"id": vec_id, "sha256": digest})
    return results


class RevisionTracker:
    """Enforce S20 monotonic output_revision ordering without overwrite."""

    def __init__(self) -> None:
        self.active: dict[str, Any] | None = None
        self.archived: list[dict[str, Any]] = []
        self._stream_key: tuple[str, str] | None = None

    def ingest(self, bundle: dict[str, Any]) -> str:
        """Accept a newer bundle, archive an older one, or reject conflicts."""
        identity = bundle["answer_identity"]
        if identity["kind"] != "v2":
            raise _fail("answer_identity.kind", "S20 requires v2 identity")
        stream_key = (identity["execution_id"], identity["message_id"])
        rev = identity["output_revision"]
        if self._stream_key is None:
            self._stream_key = stream_key
        elif stream_key != self._stream_key:
            raise _fail(
                "answer_identity",
                "revision frame belongs to another message stream",
                conflict=True,
            )
        if self.active is None:
            self.active = bundle
            return "accepted"
        active_rev = self.active["answer_identity"]["output_revision"]
        if rev > active_rev:
            self.archived.append(self.active)
            self.active = bundle
            return "accepted"
        if rev < active_rev:
            self.archived.append(bundle)
            return "archived"
        if audit_common.canonical_json_bytes(
            bundle
        ) == audit_common.canonical_json_bytes(self.active):
            return "unchanged"
        raise _fail(
            "answer_identity.output_revision",
            "conflicting payload for active output_revision",
            conflict=True,
        )


def _validate_lock_object(obj: Any, path: str) -> dict[str, Any]:
    data = _check_keys(obj, _LOCK_KEYS, frozenset(), path)
    _req_str(data["repo"], _child(path, "repo"), non_blank=True)
    commit = _req_str(data["commit"], _child(path, "commit"), min_len=40, max_len=40)
    if not _HEX40_RE.fullmatch(commit):
        raise _fail(_child(path, "commit"), "expected 40-char lowercase SHA")
    pack_path = _req_str(data["path"], _child(path, "path"))
    if not _PACK_PATH_RE.fullmatch(pack_path):
        raise _fail(_child(path, "path"), "invalid relative contract pack path")
    schema_ver = _req_int(
        data["schema_version"], _child(path, "schema_version"), minimum=1
    )
    if schema_ver != int(pack_path.rsplit("/v", 1)[1]):
        raise _fail(
            _child(path, "schema_version"),
            "schema_version disagrees with pack path",
        )
    _req_hex64(data["manifest_sha256"], _child(path, "manifest_sha256"))
    return data


def verify_vendored_pack(pack_dir: Path, lock_path: Path) -> dict[str, Any]:
    """Verify vendored pack integrity against an out-of-pack approval lock."""
    pack = Path(pack_dir)
    lock_file = Path(lock_path)
    try:
        audit_common.reject_symlink_components(lock_file)
    except ValueError as exc:
        raise _fail("lock", str(exc)) from exc
    if lock_file.is_symlink() or not lock_file.is_file():
        raise _fail("lock", "external lock file is missing or not a file")
    try:
        audit_common.reject_symlink_components(pack)
    except ValueError as exc:
        raise _fail("pack", str(exc)) from exc
    if pack.is_symlink() or not pack.is_dir():
        raise _fail("pack", "vendored pack directory does not exist")
    pack_resolved = pack.resolve(strict=True)
    lock_resolved = lock_file.resolve(strict=True)
    if lock_resolved.is_relative_to(pack_resolved):
        raise _fail("lock", "external lock file cannot reside inside pack")
    lock = _validate_lock_object(
        parse_strict_json(lock_file.read_bytes(), field_path="lock"), "lock"
    )
    manifest_file = pack / vc.MANIFEST_NAME
    source_file = pack / vc.SOURCE_NAME
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise _fail("manifest", "MANIFEST.sha256 is missing or not a file")
    if source_file.is_symlink() or not source_file.is_file():
        raise _fail("source", "SOURCE.json is missing or not a file")
    source = _validate_lock_object(
        parse_strict_json(source_file.read_bytes(), field_path="source"),
        "source",
    )
    if source != lock:
        raise _fail("source", "SOURCE.json does not match external lock")
    manifest_digest = audit_common.sha256_bytes(manifest_file.read_bytes())
    if manifest_digest != lock["manifest_sha256"]:
        raise _fail(
            "manifest", "MANIFEST.sha256 digest does not match external lock"
        )
    problems = vc.check_vendored(pack)
    if problems:
        raise _fail("pack", f"vendored pack check failed: {problems}")
    return lock


if __name__ == "__main__":
    raise SystemExit(0)
