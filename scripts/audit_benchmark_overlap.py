"""Stage-stratified benchmark contamination and overlap audit."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import unicodedata

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common


RULE_VERSION = "benchmark-overlap-v1"
SCHEMA_VERSION = 1
OUTPUT_TOPIC = "benchmark-overlap"

STAGES: tuple[str, ...] = ("pretraining", "sft", "retrieval")
FIELDS: tuple[str, ...] = ("question", "question_plus_answer", "source_document")
SIMILARITY_METRICS: tuple[str, ...] = ("token_jaccard", "ngram_jaccard", "max_jaccard")
ADJUDICATION_VERDICTS: frozenset[str] = frozenset(
    {
        "confirmed_overlap",
        "not_overlap",
        "same_topic_different_answer",
        "unadjudicated",
    }
)
_TRUTHY_STRINGS: frozenset[str] = frozenset({"1", "true", "yes", "y"})
_FALSY_STRINGS: frozenset[str] = frozenset({"0", "false", "no", "n", ""})
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BenchmarkItem:
    """Versioned benchmark item evaluated for stage-stratified corpus overlap."""

    item_id: str
    benchmark_version: str
    question: str
    answer: str = ""
    source_document: str = ""
    question_plus_answer: str | None = None
    topic: str = ""
    score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("BenchmarkItem.item_id must be a non-empty string.")
        if not isinstance(self.benchmark_version, str) or not self.benchmark_version.strip():
            raise ValueError("BenchmarkItem.benchmark_version must be a non-empty string.")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError(f"BenchmarkItem.question must be non-empty for {self.item_id!r}.")
        if not isinstance(self.answer, str):
            raise ValueError(f"BenchmarkItem.answer must be a string for {self.item_id!r}.")
        if not isinstance(self.source_document, str):
            raise ValueError(f"BenchmarkItem.source_document must be a string for {self.item_id!r}.")
        if self.question_plus_answer is not None and not isinstance(self.question_plus_answer, str):
            raise ValueError(
                f"BenchmarkItem.question_plus_answer must be a string or None for {self.item_id!r}."
            )
        if not isinstance(self.topic, str):
            raise ValueError(f"BenchmarkItem.topic must be a string for {self.item_id!r}.")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise ValueError(f"BenchmarkItem.score must be numeric or None for {self.item_id!r}.")
            if not math.isfinite(float(self.score)):
                raise ValueError(f"BenchmarkItem.score must be finite for {self.item_id!r}.")

    def field_text(self, field: str) -> str | None:
        if field == "question":
            return self.question
        if field == "question_plus_answer":
            if self.question_plus_answer is not None:
                return self.question_plus_answer if self.question_plus_answer.strip() else None
            if not self.answer.strip():
                return None
            return f"{self.question}\n{self.answer}"
        if field == "source_document":
            return self.source_document if self.source_document.strip() else None
        raise ValueError(f"Unsupported benchmark field: {field!r}")


@dataclass(frozen=True)
class CorpusRecord:
    """Single stage corpus record or precomputed hash digest entry."""

    record_id: str
    text: str = ""
    question: str = ""
    answer: str = ""
    question_plus_answer: str = ""
    source_document: str = ""
    topic: str = ""
    text_raw_sha256: str | None = None
    text_norm_sha256: str | None = None
    question_raw_sha256: str | None = None
    question_norm_sha256: str | None = None
    qa_raw_sha256: str | None = None
    qa_norm_sha256: str | None = None
    source_document_raw_sha256: str | None = None
    source_document_norm_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("CorpusRecord.record_id must be a non-empty string.")
        for attr in (
            "text",
            "question",
            "answer",
            "question_plus_answer",
            "source_document",
            "topic",
        ):
            if not isinstance(getattr(self, attr), str):
                raise ValueError(f"CorpusRecord.{attr} must be a string for {self.record_id!r}.")
        for attr in (
            "text_raw_sha256",
            "text_norm_sha256",
            "question_raw_sha256",
            "question_norm_sha256",
            "qa_raw_sha256",
            "qa_norm_sha256",
            "source_document_raw_sha256",
            "source_document_norm_sha256",
        ):
            val = getattr(self, attr)
            if val is not None:
                audit_common.validate_sha256_hex(val)


@dataclass(frozen=True)
class StageCorpusManifest:
    """Metadata and optional accessible records for a single training/inference stage."""

    stage: str
    snapshot_id: str = ""
    snapshot_sha256: str = ""
    cutoff_date: str = ""
    accessible_flag: bool = False
    exclusion_reason: str = ""
    corpus_records: tuple[CorpusRecord, ...] | None = None
    expected_record_count: int | None = None
    accessible_record_count: int | None = None

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"Stage must be one of {STAGES}, got {self.stage!r}.")
        if not isinstance(self.snapshot_id, str):
            raise ValueError(f"snapshot_id must be a string for stage {self.stage!r}.")
        if not isinstance(self.snapshot_sha256, str):
            raise ValueError(f"snapshot_sha256 must be a string for stage {self.stage!r}.")
        if self.snapshot_sha256.strip():
            audit_common.validate_sha256_hex(self.snapshot_sha256.strip())
        if not isinstance(self.cutoff_date, str):
            raise ValueError(f"cutoff_date must be a string for stage {self.stage!r}.")
        if not isinstance(self.accessible_flag, bool):
            raise ValueError(f"accessible_flag must be a bool for stage {self.stage!r}.")
        if not isinstance(self.exclusion_reason, str):
            raise ValueError(f"exclusion_reason must be a string for stage {self.stage!r}.")
        if self.expected_record_count is not None:
            if isinstance(self.expected_record_count, bool) or self.expected_record_count < 0:
                raise ValueError("expected_record_count must be a non-negative integer.")
        if self.accessible_record_count is not None:
            if isinstance(self.accessible_record_count, bool) or self.accessible_record_count < 0:
                raise ValueError("accessible_record_count must be a non-negative integer.")
        if self.corpus_records is not None:
            seen: set[str] = set()
            for rec in self.corpus_records:
                if not isinstance(rec, CorpusRecord):
                    raise TypeError("corpus_records must contain CorpusRecord instances.")
                if rec.record_id in seen:
                    raise ValueError(
                        f"Duplicate record_id {rec.record_id!r} in stage {self.stage!r}."
                    )
                seen.add(rec.record_id)


@dataclass(frozen=True)
class AdjudicationRecord:
    """Independent human/curator adjudication of an approximate overlap candidate."""

    stage: str
    item_id: str
    field: str
    record_id: str
    verdict: str
    adjudicator_id: str
    adjudication_source: str = "independent"

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"Adjudication stage must be one of {STAGES}, got {self.stage!r}.")
        if self.field not in FIELDS:
            raise ValueError(f"Adjudication field must be one of {FIELDS}, got {self.field!r}.")
        if not self.item_id.strip():
            raise ValueError("Adjudication item_id must be non-empty.")
        if not self.record_id.strip():
            raise ValueError("Adjudication record_id must be non-empty.")
        if self.verdict not in ADJUDICATION_VERDICTS:
            raise ValueError(f"Unsupported adjudication verdict: {self.verdict!r}.")
        if not isinstance(self.adjudicator_id, str) or not self.adjudicator_id.strip():
            raise ValueError("Adjudication requires a non-empty adjudicator_id.")
        if self.adjudication_source != "independent":
            raise ValueError(
                "Only independent adjudications may resolve unadjudicated overlap candidates."
            )


@dataclass(frozen=True)
class ItemFieldOverlapResult:
    """Sanitized item-level overlap result for a single (stage, item, field)."""

    benchmark_version: str
    stage: str
    item_id: str
    field: str
    status: str
    snapshot_id: str
    snapshot_sha256: str
    cutoff_date: str
    item_field_sha256: str
    matched_record_id: str
    matched_record_sha256: str
    exact_raw_match: bool | None
    normalized_match: bool | None
    approximate_match: bool | None
    similarity_score: float | None
    match_type: str
    adjudication_status: str
    confirmed_overlap: bool | None
    answer_leakage: bool | None
    flagged_suspect: bool | None
    missing_scope: str
    rule_version: str


@dataclass(frozen=True)
class StageFieldSummary:
    """Aggregated stage-by-field overlap statistics."""

    benchmark_version: str
    stage: str
    field: str
    status: str
    snapshot_id: str
    snapshot_sha256: str
    cutoff_date: str
    accessible_flag: bool
    accessible_coverage_rate: float | None
    missing_scope: str
    total_items: int
    scorable_items: int | None
    exact_raw_match_count: int | None
    normalized_match_count: int | None
    confirmed_overlap_count: int | None
    confirmed_overlap_rate: float | None
    unadjudicated_count: int | None
    same_topic_different_answer_count: int | None
    clean_count: int | None
    rule_version: str


@dataclass(frozen=True)
class SensitivitySummary:
    """Sensitivity summary excluding confirmed and unadjudicated suspect items."""

    benchmark_version: str
    scope: str
    status: str
    missing_scope: str
    accessible_coverage_rate: float | None
    total_items: int
    clean_items_count: int | None
    confirmed_overlap_items_count: int | None
    unadjudicated_suspect_items_count: int | None
    flagged_suspect_items_count: int | None
    clean_retention_rate: float | None
    confirmed_overlap_item_rate: float | None
    upper_bound_suspect_rate: float | None
    full_score_denominator: int | None
    full_mean_score: float | None
    clean_score_denominator: int | None
    clean_mean_score: float | None
    score_delta_clean_minus_full: float | None
    rule_version: str


@dataclass(frozen=True)
class OverlapAuditReport:
    """Complete deterministic output of the benchmark overlap audit."""

    benchmark_version: str
    rule_version: str
    similarity_threshold: float
    similarity_metric: str
    ngram_size: int
    stage_summaries: tuple[StageFieldSummary, ...]
    item_details: tuple[ItemFieldOverlapResult, ...]
    sensitivity_summaries: tuple[SensitivitySummary, ...]
    unverified_stages: tuple[str, ...]


def normalize_text(text: str) -> str:
    """Normalize Unicode case, punctuation/symbols, and whitespace deterministically."""
    if not isinstance(text, str):
        raise TypeError("normalize_text requires a string.")
    nfkc = unicodedata.normalize("NFKC", text).casefold()
    chars: list[str] = []
    for ch in nfkc:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            chars.append(" ")
        else:
            chars.append(ch)
    return _WHITESPACE_RE.sub(" ", "".join(chars)).strip()


def _text_sha256(text: str) -> str:
    return audit_common.sha256_bytes(text.encode("utf-8"))


def _tokenize_normalized(norm_text: str) -> frozenset[str]:
    if not norm_text:
        return frozenset()
    return frozenset(norm_text.split(" "))


def _char_ngrams_normalized(norm_text: str, ngram_size: int) -> frozenset[str]:
    if not norm_text or ngram_size <= 0:
        return frozenset()
    if len(norm_text) <= ngram_size:
        return frozenset({norm_text})
    return frozenset(norm_text[i : i + ngram_size] for i in range(len(norm_text) - ngram_size + 1))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union_len = len(left | right)
    if union_len == 0:
        return 0.0
    return len(left & right) / union_len


def compute_similarity(
    left_raw: str,
    right_raw: str,
    *,
    metric: str = "token_jaccard",
    ngram_size: int = 4,
) -> float:
    """Compute bounded [0.0, 1.0] lexical similarity on normalized text."""
    if metric not in SIMILARITY_METRICS:
        raise ValueError(f"Unsupported similarity metric: {metric!r}.")
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer.")

    left_norm = normalize_text(left_raw)
    right_norm = normalize_text(right_raw)
    if not left_norm or not right_norm:
        return 0.0

    if metric == "token_jaccard":
        return _jaccard(_tokenize_normalized(left_norm), _tokenize_normalized(right_norm))
    if metric == "ngram_jaccard":
        return _jaccard(
            _char_ngrams_normalized(left_norm, ngram_size),
            _char_ngrams_normalized(right_norm, ngram_size),
        )
    return max(
        _jaccard(_tokenize_normalized(left_norm), _tokenize_normalized(right_norm)),
        _jaccard(
            _char_ngrams_normalized(left_norm, ngram_size),
            _char_ngrams_normalized(right_norm, ngram_size),
        ),
    )


def _parse_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUTHY_STRINGS:
            return True
        if lowered in _FALSY_STRINGS:
            return False
    raise ValueError(f"Invalid boolean value for {field_name}: {value!r}")


def _validate_benchmark_items(items: Sequence[BenchmarkItem]) -> tuple[str, tuple[BenchmarkItem, ...]]:
    if not items:
        raise ValueError("benchmark_items must be non-empty.")
    versions: set[str] = set()
    seen_ids: set[str] = set()
    validated: list[BenchmarkItem] = []
    for item in items:
        if not isinstance(item, BenchmarkItem):
            raise TypeError("benchmark_items must contain BenchmarkItem instances.")
        if item.item_id in seen_ids:
            raise ValueError(f"Duplicate benchmark item_id: {item.item_id!r}.")
        seen_ids.add(item.item_id)
        versions.add(item.benchmark_version)
        validated.append(item)
    if len(versions) != 1:
        raise ValueError(f"All benchmark items must share one benchmark_version, got {sorted(versions)}.")
    validated.sort(key=lambda entry: entry.item_id)
    return next(iter(versions)), tuple(validated)


def _validate_stage_manifests(
    manifests: Sequence[StageCorpusManifest],
) -> dict[str, StageCorpusManifest | None]:
    by_stage: dict[str, StageCorpusManifest | None] = {stage: None for stage in STAGES}
    for manifest in manifests:
        if not isinstance(manifest, StageCorpusManifest):
            raise TypeError("stage_manifests must contain StageCorpusManifest instances.")
        if by_stage[manifest.stage] is not None:
            raise ValueError(f"Duplicate stage manifest for stage {manifest.stage!r}.")
        by_stage[manifest.stage] = manifest
    return by_stage


def _stage_accessibility(
    stage: str, manifest: StageCorpusManifest | None
) -> tuple[bool, str, float | None]:
    """Determine whether a stage has an accessible verified corpus snapshot."""
    if manifest is None:
        return False, "missing_stage_manifest", 0.0
    if not manifest.accessible_flag:
        reason = manifest.exclusion_reason.strip() or "corpus_inaccessible"
        return False, reason, 0.0
    if not manifest.snapshot_id.strip():
        reason = manifest.exclusion_reason.strip() or "missing_snapshot_id"
        return False, reason, 0.0
    if not manifest.snapshot_sha256.strip():
        reason = manifest.exclusion_reason.strip() or "missing_snapshot_sha256"
        return False, reason, 0.0
    if manifest.corpus_records is None:
        reason = manifest.exclusion_reason.strip() or "missing_corpus_records"
        return False, reason, 0.0

    coverage: float = 1.0
    if manifest.expected_record_count is not None and manifest.expected_record_count > 0:
        actual = (
            manifest.accessible_record_count
            if manifest.accessible_record_count is not None
            else len(manifest.corpus_records)
        )
        coverage = min(1.0, actual / manifest.expected_record_count)
    if coverage == 0.0 and len(manifest.corpus_records) == 0 and (
        manifest.expected_record_count is not None and manifest.expected_record_count > 0
    ):
        reason = manifest.exclusion_reason.strip() or "zero_accessible_records"
        return False, reason, 0.0
    return True, manifest.exclusion_reason.strip(), coverage


def _record_candidates_for_field(
    record: CorpusRecord, field: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return (raw_texts, raw_hashes, norm_hashes) from a corpus record for a field."""
    texts: list[str] = []
    raw_hashes: list[str] = []
    norm_hashes: list[str] = []

    if field == "question":
        for val in (record.question, record.text):
            if val.strip():
                texts.append(val)
        for h in (record.question_raw_sha256, record.text_raw_sha256):
            if h is not None:
                raw_hashes.append(h)
        for h in (record.question_norm_sha256, record.text_norm_sha256):
            if h is not None:
                norm_hashes.append(h)
    elif field == "question_plus_answer":
        if record.question_plus_answer.strip():
            texts.append(record.question_plus_answer)
        if record.question.strip() and record.answer.strip():
            texts.append(f"{record.question}\n{record.answer}")
        if record.text.strip():
            texts.append(record.text)
        for h in (record.qa_raw_sha256, record.text_raw_sha256):
            if h is not None:
                raw_hashes.append(h)
        for h in (record.qa_norm_sha256, record.text_norm_sha256):
            if h is not None:
                norm_hashes.append(h)
    elif field == "source_document":
        for val in (record.source_document, record.text):
            if val.strip():
                texts.append(val)
        for h in (record.source_document_raw_sha256, record.text_raw_sha256):
            if h is not None:
                raw_hashes.append(h)
        for h in (record.source_document_norm_sha256, record.text_norm_sha256):
            if h is not None:
                norm_hashes.append(h)
    else:
        raise ValueError(f"Unsupported field: {field!r}")

    for txt in texts:
        raw_hashes.append(_text_sha256(txt))
        norm = normalize_text(txt)
        if norm:
            norm_hashes.append(_text_sha256(norm))

    return tuple(texts), tuple(dict.fromkeys(raw_hashes)), tuple(dict.fromkeys(norm_hashes))


def _record_primary_sha256(record: CorpusRecord, field: str) -> str:
    texts, raw_hashes, norm_hashes = _record_candidates_for_field(record, field)
    if raw_hashes:
        return raw_hashes[0]
    if norm_hashes:
        return norm_hashes[0]
    if texts:
        return _text_sha256(texts[0])
    return _text_sha256(record.record_id)


def _is_explicit_different_answer(item: BenchmarkItem, record: CorpusRecord) -> bool:
    if not item.answer.strip() or not record.answer.strip():
        return False
    return normalize_text(item.answer) != normalize_text(record.answer)


def _evaluate_item_field(
    *,
    stage: str,
    manifest: StageCorpusManifest,
    item: BenchmarkItem,
    field: str,
    ordered_records: Sequence[CorpusRecord],
    adjudication_map: Mapping[tuple[str, str, str, str], AdjudicationRecord],
    item_adjudication_map: Mapping[tuple[str, str, str], AdjudicationRecord],
    similarity_threshold: float,
    similarity_metric: str,
    ngram_size: int,
    rule_version: str,
) -> ItemFieldOverlapResult:
    raw_item_text = item.field_text(field)
    if raw_item_text is None:
        return ItemFieldOverlapResult(
            benchmark_version=item.benchmark_version,
            stage=stage,
            item_id=item.item_id,
            field=field,
            status=audit_common.STATUS_NOT_MEASURED,
            snapshot_id=manifest.snapshot_id.strip(),
            snapshot_sha256=manifest.snapshot_sha256.strip(),
            cutoff_date=manifest.cutoff_date.strip(),
            item_field_sha256="",
            matched_record_id="",
            matched_record_sha256="",
            exact_raw_match=None,
            normalized_match=None,
            approximate_match=None,
            similarity_score=None,
            match_type="not_measured",
            adjudication_status=audit_common.STATUS_NOT_MEASURED,
            confirmed_overlap=None,
            answer_leakage=None,
            flagged_suspect=None,
            missing_scope="",
            rule_version=rule_version,
        )

    item_norm = normalize_text(raw_item_text)
    item_raw_sha = _text_sha256(raw_item_text)
    item_norm_sha = _text_sha256(item_norm)

    best_rank = 99
    best_sim = -1.0
    best_record: CorpusRecord | None = None
    best_exact_raw = False
    best_norm = False
    best_approx = False
    best_diff_answer = False

    for record in ordered_records:
        rec_texts, rec_raw_hashes, rec_norm_hashes = _record_candidates_for_field(record, field)
        diff_answer = field == "question_plus_answer" and _is_explicit_different_answer(item, record)

        is_exact_raw = (item_raw_sha in rec_raw_hashes) and not diff_answer
        is_norm = (is_exact_raw or (item_norm_sha in rec_norm_hashes)) and not diff_answer

        sim = 0.0
        for rec_text in rec_texts:
            candidate_sim = compute_similarity(
                raw_item_text,
                rec_text,
                metric=similarity_metric,
                ngram_size=ngram_size,
            )
            if candidate_sim > sim:
                sim = candidate_sim
        if is_exact_raw or is_norm:
            sim = 1.0

        is_approx = (not is_exact_raw) and (not is_norm) and (sim >= similarity_threshold)

        if is_exact_raw:
            rank = 0
        elif is_norm:
            rank = 1
        elif is_approx and not diff_answer:
            rank = 2
        elif is_approx and diff_answer:
            rank = 3
        else:
            rank = 4

        if rank < best_rank or (rank == best_rank and sim > best_sim):
            best_rank = rank
            best_sim = sim
            best_record = record
            best_exact_raw = is_exact_raw
            best_norm = is_norm
            best_approx = is_approx
            best_diff_answer = diff_answer

    if best_record is None or best_rank == 4:
        return ItemFieldOverlapResult(
            benchmark_version=item.benchmark_version,
            stage=stage,
            item_id=item.item_id,
            field=field,
            status=audit_common.STATUS_MEASURED_ZERO,
            snapshot_id=manifest.snapshot_id.strip(),
            snapshot_sha256=manifest.snapshot_sha256.strip(),
            cutoff_date=manifest.cutoff_date.strip(),
            item_field_sha256=item_raw_sha,
            matched_record_id="",
            matched_record_sha256="",
            exact_raw_match=False,
            normalized_match=False,
            approximate_match=False,
            similarity_score=round(max(best_sim, 0.0), 6) if ordered_records else 0.0,
            match_type="none",
            adjudication_status=audit_common.STATUS_MEASURED_ZERO,
            confirmed_overlap=False,
            answer_leakage=False,
            flagged_suspect=False,
            missing_scope="",
            rule_version=rule_version,
        )

    matched_sha = _record_primary_sha256(best_record, field)
    adjudication = adjudication_map.get(
        (stage, item.item_id, field, best_record.record_id)
    ) or item_adjudication_map.get((stage, item.item_id, field))

    if best_rank in (0, 1):
        match_type = "exact_raw" if best_exact_raw else "normalized"
        return ItemFieldOverlapResult(
            benchmark_version=item.benchmark_version,
            stage=stage,
            item_id=item.item_id,
            field=field,
            status=audit_common.STATUS_VERIFIED,
            snapshot_id=manifest.snapshot_id.strip(),
            snapshot_sha256=manifest.snapshot_sha256.strip(),
            cutoff_date=manifest.cutoff_date.strip(),
            item_field_sha256=item_raw_sha,
            matched_record_id=best_record.record_id,
            matched_record_sha256=matched_sha,
            exact_raw_match=best_exact_raw,
            normalized_match=best_norm,
            approximate_match=False,
            similarity_score=1.0,
            match_type=match_type,
            adjudication_status=audit_common.STATUS_VERIFIED,
            confirmed_overlap=True,
            answer_leakage=(field == "question_plus_answer"),
            flagged_suspect=True,
            missing_scope="",
            rule_version=rule_version,
        )

    if best_diff_answer:
        return ItemFieldOverlapResult(
            benchmark_version=item.benchmark_version,
            stage=stage,
            item_id=item.item_id,
            field=field,
            status=audit_common.STATUS_MEASURED_ZERO,
            snapshot_id=manifest.snapshot_id.strip(),
            snapshot_sha256=manifest.snapshot_sha256.strip(),
            cutoff_date=manifest.cutoff_date.strip(),
            item_field_sha256=item_raw_sha,
            matched_record_id=best_record.record_id,
            matched_record_sha256=matched_sha,
            exact_raw_match=False,
            normalized_match=False,
            approximate_match=True,
            similarity_score=round(best_sim, 6),
            match_type="same_topic_different_answer",
            adjudication_status=audit_common.STATUS_MEASURED_ZERO,
            confirmed_overlap=False,
            answer_leakage=False,
            flagged_suspect=False,
            missing_scope="",
            rule_version=rule_version,
        )

    # Approximate / near-duplicate candidate: held as unadjudicated unless independently verified.
    if adjudication is not None:
        if adjudication.verdict == "confirmed_overlap":
            return ItemFieldOverlapResult(
                benchmark_version=item.benchmark_version,
                stage=stage,
                item_id=item.item_id,
                field=field,
                status=audit_common.STATUS_VERIFIED,
                snapshot_id=manifest.snapshot_id.strip(),
                snapshot_sha256=manifest.snapshot_sha256.strip(),
                cutoff_date=manifest.cutoff_date.strip(),
                item_field_sha256=item_raw_sha,
                matched_record_id=best_record.record_id,
                matched_record_sha256=matched_sha,
                exact_raw_match=False,
                normalized_match=False,
                approximate_match=True,
                similarity_score=round(best_sim, 6),
                match_type="adjudicated_overlap",
                adjudication_status=audit_common.STATUS_VERIFIED,
                confirmed_overlap=True,
                answer_leakage=(field == "question_plus_answer"),
                flagged_suspect=True,
                missing_scope="",
                rule_version=rule_version,
            )
        if adjudication.verdict in ("not_overlap", "same_topic_different_answer"):
            return ItemFieldOverlapResult(
                benchmark_version=item.benchmark_version,
                stage=stage,
                item_id=item.item_id,
                field=field,
                status=audit_common.STATUS_MEASURED_ZERO,
                snapshot_id=manifest.snapshot_id.strip(),
                snapshot_sha256=manifest.snapshot_sha256.strip(),
                cutoff_date=manifest.cutoff_date.strip(),
                item_field_sha256=item_raw_sha,
                matched_record_id=best_record.record_id,
                matched_record_sha256=matched_sha,
                exact_raw_match=False,
                normalized_match=False,
                approximate_match=True,
                similarity_score=round(best_sim, 6),
                match_type=adjudication.verdict,
                adjudication_status=audit_common.STATUS_MEASURED_ZERO,
                confirmed_overlap=False,
                answer_leakage=False,
                flagged_suspect=False,
                missing_scope="",
                rule_version=rule_version,
            )

    return ItemFieldOverlapResult(
        benchmark_version=item.benchmark_version,
        stage=stage,
        item_id=item.item_id,
        field=field,
        status=audit_common.STATUS_UNADJUDICATED,
        snapshot_id=manifest.snapshot_id.strip(),
        snapshot_sha256=manifest.snapshot_sha256.strip(),
        cutoff_date=manifest.cutoff_date.strip(),
        item_field_sha256=item_raw_sha,
        matched_record_id=best_record.record_id,
        matched_record_sha256=matched_sha,
        exact_raw_match=False,
        normalized_match=False,
        approximate_match=True,
        similarity_score=round(best_sim, 6),
        match_type="approximate_near_duplicate",
        adjudication_status=audit_common.STATUS_UNADJUDICATED,
        confirmed_overlap=False,
        answer_leakage=False,
        flagged_suspect=True,
        missing_scope="",
        rule_version=rule_version,
    )


def _compute_sensitivity_for_scope(
    *,
    benchmark_version: str,
    scope: str,
    items: Sequence[BenchmarkItem],
    accessible: bool,
    missing_scope: str,
    coverage_rate: float | None,
    confirmed_item_ids: set[str],
    unadjudicated_item_ids: set[str],
    rule_version: str,
) -> SensitivitySummary:
    total_items = len(items)
    if not accessible:
        return SensitivitySummary(
            benchmark_version=benchmark_version,
            scope=scope,
            status=audit_common.STATUS_UNVERIFIED,
            missing_scope=missing_scope,
            accessible_coverage_rate=coverage_rate,
            total_items=total_items,
            clean_items_count=None,
            confirmed_overlap_items_count=None,
            unadjudicated_suspect_items_count=None,
            flagged_suspect_items_count=None,
            clean_retention_rate=None,
            confirmed_overlap_item_rate=None,
            upper_bound_suspect_rate=None,
            full_score_denominator=None,
            full_mean_score=None,
            clean_score_denominator=None,
            clean_mean_score=None,
            score_delta_clean_minus_full=None,
            rule_version=rule_version,
        )

    confirmed_count = len(confirmed_item_ids)
    unadjudicated_only = unadjudicated_item_ids - confirmed_item_ids
    unadjudicated_count = len(unadjudicated_only)
    flagged_ids = confirmed_item_ids | unadjudicated_item_ids
    flagged_count = len(flagged_ids)
    clean_count = total_items - flagged_count

    scored_full = [float(it.score) for it in items if it.score is not None]
    scored_clean = [
        float(it.score) for it in items if it.score is not None and it.item_id not in flagged_ids
    ]
    full_den = len(scored_full) if scored_full else None
    full_mean = (sum(scored_full) / len(scored_full)) if scored_full else None
    clean_den = len(scored_clean) if scored_full else None
    clean_mean = (sum(scored_clean) / len(scored_clean)) if scored_clean else None
    score_delta = (
        (clean_mean - full_mean) if (clean_mean is not None and full_mean is not None) else None
    )

    status = audit_common.STATUS_MEASURED if not missing_scope else audit_common.STATUS_UNVERIFIED
    if status == audit_common.STATUS_MEASURED and unadjudicated_count == 0:
        status = audit_common.STATUS_VERIFIED

    return SensitivitySummary(
        benchmark_version=benchmark_version,
        scope=scope,
        status=status,
        missing_scope=missing_scope,
        accessible_coverage_rate=coverage_rate,
        total_items=total_items,
        clean_items_count=clean_count,
        confirmed_overlap_items_count=confirmed_count,
        unadjudicated_suspect_items_count=unadjudicated_count,
        flagged_suspect_items_count=flagged_count,
        clean_retention_rate=clean_count / total_items,
        confirmed_overlap_item_rate=confirmed_count / total_items,
        upper_bound_suspect_rate=flagged_count / total_items,
        full_score_denominator=full_den,
        full_mean_score=full_mean,
        clean_score_denominator=clean_den,
        clean_mean_score=clean_mean,
        score_delta_clean_minus_full=score_delta,
        rule_version=rule_version,
    )


def audit_benchmark_overlap(
    benchmark_items: Sequence[BenchmarkItem],
    stage_manifests: Sequence[StageCorpusManifest],
    *,
    adjudications: Sequence[AdjudicationRecord] = (),
    similarity_threshold: float = 0.75,
    similarity_metric: str = "token_jaccard",
    ngram_size: int = 4,
    rule_version: str = RULE_VERSION,
) -> OverlapAuditReport:
    """Evaluate stage-stratified exact, normalized, and approximate benchmark overlap."""
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(float(similarity_threshold))
        or not (0.0 < float(similarity_threshold) <= 1.0)
    ):
        raise ValueError("similarity_threshold must be a finite number in (0.0, 1.0].")
    if similarity_metric not in SIMILARITY_METRICS:
        raise ValueError(f"Unsupported similarity_metric: {similarity_metric!r}.")
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer.")
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise ValueError("rule_version must be a non-empty string.")

    benchmark_version, ordered_items = _validate_benchmark_items(benchmark_items)
    manifests_by_stage = _validate_stage_manifests(stage_manifests)

    adj_by_record: dict[tuple[str, str, str, str], AdjudicationRecord] = {}
    adj_by_item: dict[tuple[str, str, str], AdjudicationRecord] = {}
    for adj in adjudications:
        if not isinstance(adj, AdjudicationRecord):
            raise TypeError("adjudications must contain AdjudicationRecord instances.")
        adj_by_record[(adj.stage, adj.item_id, adj.field, adj.record_id)] = adj
        adj_by_item[(adj.stage, adj.item_id, adj.field)] = adj

    stage_summaries: list[StageFieldSummary] = []
    item_details: list[ItemFieldOverlapResult] = []
    sensitivity_summaries: list[SensitivitySummary] = []
    unverified_stages: list[str] = []

    overall_confirmed_ids: set[str] = set()
    overall_unadjudicated_ids: set[str] = set()
    accessible_stage_coverages: list[float] = []

    for stage in STAGES:
        manifest = manifests_by_stage[stage]
        accessible, missing_scope, coverage_rate = _stage_accessibility(stage, manifest)
        snapshot_id = manifest.snapshot_id.strip() if manifest is not None else ""
        snapshot_sha = manifest.snapshot_sha256.strip() if manifest is not None else ""
        cutoff_date = manifest.cutoff_date.strip() if manifest is not None else ""

        if not accessible:
            unverified_stages.append(stage)
            for field in FIELDS:
                stage_summaries.append(
                    StageFieldSummary(
                        benchmark_version=benchmark_version,
                        stage=stage,
                        field=field,
                        status=audit_common.STATUS_UNVERIFIED,
                        snapshot_id=snapshot_id,
                        snapshot_sha256=snapshot_sha,
                        cutoff_date=cutoff_date,
                        accessible_flag=False,
                        accessible_coverage_rate=coverage_rate,
                        missing_scope=missing_scope,
                        total_items=len(ordered_items),
                        scorable_items=None,
                        exact_raw_match_count=None,
                        normalized_match_count=None,
                        confirmed_overlap_count=None,
                        confirmed_overlap_rate=None,
                        unadjudicated_count=None,
                        same_topic_different_answer_count=None,
                        clean_count=None,
                        rule_version=rule_version,
                    )
                )
                for item in ordered_items:
                    raw_text = item.field_text(field)
                    item_details.append(
                        ItemFieldOverlapResult(
                            benchmark_version=benchmark_version,
                            stage=stage,
                            item_id=item.item_id,
                            field=field,
                            status=audit_common.STATUS_UNVERIFIED,
                            snapshot_id=snapshot_id,
                            snapshot_sha256=snapshot_sha,
                            cutoff_date=cutoff_date,
                            item_field_sha256=_text_sha256(raw_text) if raw_text else "",
                            matched_record_id="",
                            matched_record_sha256="",
                            exact_raw_match=None,
                            normalized_match=None,
                            approximate_match=None,
                            similarity_score=None,
                            match_type="unverified",
                            adjudication_status=audit_common.STATUS_UNVERIFIED,
                            confirmed_overlap=None,
                            answer_leakage=None,
                            flagged_suspect=None,
                            missing_scope=missing_scope,
                            rule_version=rule_version,
                        )
                    )
            sensitivity_summaries.append(
                _compute_sensitivity_for_scope(
                    benchmark_version=benchmark_version,
                    scope=stage,
                    items=ordered_items,
                    accessible=False,
                    missing_scope=missing_scope,
                    coverage_rate=coverage_rate,
                    confirmed_item_ids=set(),
                    unadjudicated_item_ids=set(),
                    rule_version=rule_version,
                )
            )
            continue

        assert manifest is not None and manifest.corpus_records is not None
        if coverage_rate is not None:
            accessible_stage_coverages.append(coverage_rate)
        ordered_records = tuple(sorted(manifest.corpus_records, key=lambda rec: rec.record_id))
        stage_confirmed_ids: set[str] = set()
        stage_unadjudicated_ids: set[str] = set()

        for field in FIELDS:
            scorable = 0
            exact_raw_count = 0
            normalized_count = 0
            confirmed_count = 0
            unadjudicated_count = 0
            diff_answer_count = 0
            clean_count = 0

            for item in ordered_items:
                res = _evaluate_item_field(
                    stage=stage,
                    manifest=manifest,
                    item=item,
                    field=field,
                    ordered_records=ordered_records,
                    adjudication_map=adj_by_record,
                    item_adjudication_map=adj_by_item,
                    similarity_threshold=float(similarity_threshold),
                    similarity_metric=similarity_metric,
                    ngram_size=ngram_size,
                    rule_version=rule_version,
                )
                item_details.append(res)
                if res.status == audit_common.STATUS_NOT_MEASURED:
                    continue
                scorable += 1
                if res.exact_raw_match:
                    exact_raw_count += 1
                if res.normalized_match:
                    normalized_count += 1
                if res.confirmed_overlap:
                    confirmed_count += 1
                    stage_confirmed_ids.add(item.item_id)
                elif res.adjudication_status == audit_common.STATUS_UNADJUDICATED:
                    unadjudicated_count += 1
                    stage_unadjudicated_ids.add(item.item_id)
                else:
                    clean_count += 1
                    if res.match_type == "same_topic_different_answer":
                        diff_answer_count += 1

            if scorable == 0:
                field_status = audit_common.STATUS_NOT_MEASURED
                overlap_rate: float | None = None
                out_exact: int | None = None
                out_norm: int | None = None
                out_conf: int | None = None
                out_unadj: int | None = None
                out_diff: int | None = None
                out_clean: int | None = None
            else:
                overlap_rate = confirmed_count / scorable
                out_exact = exact_raw_count
                out_norm = normalized_count
                out_conf = confirmed_count
                out_unadj = unadjudicated_count
                out_diff = diff_answer_count
                out_clean = clean_count
                if unadjudicated_count > 0:
                    field_status = audit_common.STATUS_MEASURED
                elif confirmed_count == 0:
                    field_status = audit_common.STATUS_MEASURED_ZERO
                else:
                    field_status = audit_common.STATUS_VERIFIED

            stage_summaries.append(
                StageFieldSummary(
                    benchmark_version=benchmark_version,
                    stage=stage,
                    field=field,
                    status=field_status,
                    snapshot_id=snapshot_id,
                    snapshot_sha256=snapshot_sha,
                    cutoff_date=cutoff_date,
                    accessible_flag=True,
                    accessible_coverage_rate=coverage_rate,
                    missing_scope=missing_scope,
                    total_items=len(ordered_items),
                    scorable_items=scorable,
                    exact_raw_match_count=out_exact,
                    normalized_match_count=out_norm,
                    confirmed_overlap_count=out_conf,
                    confirmed_overlap_rate=overlap_rate,
                    unadjudicated_count=out_unadj,
                    same_topic_different_answer_count=out_diff,
                    clean_count=out_clean,
                    rule_version=rule_version,
                )
            )

        overall_confirmed_ids.update(stage_confirmed_ids)
        overall_unadjudicated_ids.update(stage_unadjudicated_ids)
        sensitivity_summaries.append(
            _compute_sensitivity_for_scope(
                benchmark_version=benchmark_version,
                scope=stage,
                items=ordered_items,
                accessible=True,
                missing_scope=missing_scope,
                coverage_rate=coverage_rate,
                confirmed_item_ids=stage_confirmed_ids,
                unadjudicated_item_ids=stage_unadjudicated_ids,
                rule_version=rule_version,
            )
        )

    any_accessible = len(unverified_stages) < len(STAGES)
    overall_missing = (
        f"unverified_stages:{','.join(unverified_stages)}" if unverified_stages else ""
    )
    overall_coverage = (
        sum(accessible_stage_coverages) / len(STAGES)
        if accessible_stage_coverages
        else 0.0
    )
    sensitivity_summaries.append(
        _compute_sensitivity_for_scope(
            benchmark_version=benchmark_version,
            scope="overall_accessible",
            items=ordered_items,
            accessible=any_accessible,
            missing_scope=overall_missing,
            coverage_rate=overall_coverage,
            confirmed_item_ids=overall_confirmed_ids,
            unadjudicated_item_ids=overall_unadjudicated_ids,
            rule_version=rule_version,
        )
    )

    return OverlapAuditReport(
        benchmark_version=benchmark_version,
        rule_version=rule_version,
        similarity_threshold=float(similarity_threshold),
        similarity_metric=similarity_metric,
        ngram_size=ngram_size,
        stage_summaries=tuple(stage_summaries),
        item_details=tuple(item_details),
        sensitivity_summaries=tuple(sensitivity_summaries),
        unverified_stages=tuple(unverified_stages),
    )


def _read_tabular_or_json(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            return [dict(row) for row in payload]
        if isinstance(payload, dict):
            for key in ("items", "records", "manifests", "adjudications", "data"):
                if key in payload and isinstance(payload[key], list):
                    return [dict(row) for row in payload[key]]
            return [dict(payload)]
        raise ValueError(f"Unsupported JSON payload in {path}.")
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {lineno} of {path}.")
            rows.append(obj)
        return rows
    if suffix in (".tsv", ".csv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            return [dict(row) for row in reader]
    raise ValueError(f"Unsupported input format {path.suffix!r} for {path}.")


def load_benchmark_items(path: Path) -> tuple[BenchmarkItem, ...]:
    """Load versioned benchmark items from JSON, JSONL, TSV, or CSV."""
    rows = _read_tabular_or_json(path)
    items: list[BenchmarkItem] = []
    for row in rows:
        raw_score = row.get("score")
        score: float | None = None
        if raw_score not in (None, "", "NA", "na"):
            score = float(raw_score)
        qa_raw = row.get("question_plus_answer")
        qa_val = None if qa_raw in (None, "") else str(qa_raw)
        items.append(
            BenchmarkItem(
                item_id=str(row.get("item_id", "")),
                benchmark_version=str(row.get("benchmark_version", "")),
                question=str(row.get("question", "")),
                answer=str(row.get("answer") or ""),
                source_document=str(row.get("source_document") or ""),
                question_plus_answer=qa_val,
                topic=str(row.get("topic") or ""),
                score=score,
            )
        )
    return tuple(items)


def _load_corpus_records(path: Path) -> tuple[CorpusRecord, ...]:
    rows = _read_tabular_or_json(path)
    records: list[CorpusRecord] = []
    for row in rows:
        records.append(
            CorpusRecord(
                record_id=str(row.get("record_id", "")),
                text=str(row.get("text") or ""),
                question=str(row.get("question") or ""),
                answer=str(row.get("answer") or ""),
                question_plus_answer=str(row.get("question_plus_answer") or ""),
                source_document=str(row.get("source_document") or ""),
                topic=str(row.get("topic") or ""),
                text_raw_sha256=row.get("text_raw_sha256") or None,
                text_norm_sha256=row.get("text_norm_sha256") or None,
                question_raw_sha256=row.get("question_raw_sha256") or None,
                question_norm_sha256=row.get("question_norm_sha256") or None,
                qa_raw_sha256=row.get("qa_raw_sha256") or None,
                qa_norm_sha256=row.get("qa_norm_sha256") or None,
                source_document_raw_sha256=row.get("source_document_raw_sha256") or None,
                source_document_norm_sha256=row.get("source_document_norm_sha256") or None,
            )
        )
    return tuple(records)


def load_stage_manifests(path: Path) -> tuple[tuple[StageCorpusManifest, ...], tuple[Path, ...]]:
    """Load stage corpus manifests and resolve any external corpus record file paths."""
    rows = _read_tabular_or_json(path)
    manifests: list[StageCorpusManifest] = []
    referenced_corpus_paths: list[Path] = []
    base_dir = path.parent

    for row in rows:
        accessible = _parse_bool(row.get("accessible_flag", False), field_name="accessible_flag")
        records: tuple[CorpusRecord, ...] | None = None
        if "corpus_records" in row and row["corpus_records"] is not None:
            raw_recs = row["corpus_records"]
            if not isinstance(raw_recs, list):
                raise ValueError("corpus_records in manifest must be a list.")
            records = tuple(
                CorpusRecord(
                    record_id=str(rec.get("record_id", "")),
                    text=str(rec.get("text") or ""),
                    question=str(rec.get("question") or ""),
                    answer=str(rec.get("answer") or ""),
                    question_plus_answer=str(rec.get("question_plus_answer") or ""),
                    source_document=str(rec.get("source_document") or ""),
                    topic=str(rec.get("topic") or ""),
                    text_raw_sha256=rec.get("text_raw_sha256") or None,
                    text_norm_sha256=rec.get("text_norm_sha256") or None,
                    question_raw_sha256=rec.get("question_raw_sha256") or None,
                    question_norm_sha256=rec.get("question_norm_sha256") or None,
                    qa_raw_sha256=rec.get("qa_raw_sha256") or None,
                    qa_norm_sha256=rec.get("qa_norm_sha256") or None,
                    source_document_raw_sha256=rec.get("source_document_raw_sha256") or None,
                    source_document_norm_sha256=rec.get("source_document_norm_sha256") or None,
                )
                for rec in raw_recs
            )
        elif row.get("corpus_path"):
            corpus_path = Path(str(row["corpus_path"]))
            if not corpus_path.is_absolute():
                corpus_path = base_dir / corpus_path
            audit_common.reject_symlink_components(corpus_path)
            if corpus_path.exists():
                referenced_corpus_paths.append(corpus_path)
                if accessible:
                    records = _load_corpus_records(corpus_path)

        exp_cnt = row.get("expected_record_count")
        acc_cnt = row.get("accessible_record_count")
        manifests.append(
            StageCorpusManifest(
                stage=str(row.get("stage", "")),
                snapshot_id=str(row.get("snapshot_id") or ""),
                snapshot_sha256=str(row.get("snapshot_sha256") or ""),
                cutoff_date=str(row.get("cutoff_date") or ""),
                accessible_flag=accessible,
                exclusion_reason=str(row.get("exclusion_reason") or ""),
                corpus_records=records,
                expected_record_count=(int(exp_cnt) if exp_cnt not in (None, "") else None),
                accessible_record_count=(int(acc_cnt) if acc_cnt not in (None, "") else None),
            )
        )
    return tuple(manifests), tuple(referenced_corpus_paths)


def load_adjudications(path: Path) -> tuple[AdjudicationRecord, ...]:
    """Load independent adjudication verdicts from JSON, JSONL, TSV, or CSV."""
    rows = _read_tabular_or_json(path)
    return tuple(
        AdjudicationRecord(
            stage=str(row.get("stage", "")),
            item_id=str(row.get("item_id", "")),
            field=str(row.get("field", "")),
            record_id=str(row.get("record_id", "")),
            verdict=str(row.get("verdict", "")),
            adjudicator_id=str(row.get("adjudicator_id", "")),
            adjudication_source=str(row.get("adjudication_source") or "independent"),
        )
        for row in rows
    )


def write_audit_outputs(
    report: OverlapAuditReport,
    output_dir: Path,
    *,
    source_sha256: Mapping[str, Path | str],
    input_paths: Sequence[Path] = (),
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Path]:
    """Write sanitized TSV tables and provenance JSON into an isolated output directory."""
    import pandas as pd

    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
        repo_root=repo_root,
        create=True,
    )

    stage_rows = [vars(row) for row in report.stage_summaries]
    item_rows = [vars(row) for row in report.item_details]
    sensitivity_rows = [vars(row) for row in report.sensitivity_summaries]

    stage_path = isolated_dir / "stage_overlap_summary.tsv"
    item_path = isolated_dir / "item_overlap_detail.tsv"
    sensitivity_path = isolated_dir / "sensitivity_summary.tsv"
    prov_path = isolated_dir / "benchmark-overlap-provenance.json"

    stage_sha = audit_common.write_tsv(pd.DataFrame(stage_rows), stage_path)
    item_sha = audit_common.write_tsv(pd.DataFrame(item_rows), item_path)
    sensitivity_sha = audit_common.write_tsv(pd.DataFrame(sensitivity_rows), sensitivity_path)

    denominators: dict[str, Any] = {}
    exclusions: dict[str, Any] = {}
    for s in report.sensitivity_summaries:
        denominators[s.scope] = {
            "total_items": s.total_items,
            "clean_items_count": s.clean_items_count,
            "full_score_denominator": s.full_score_denominator,
            "clean_score_denominator": s.clean_score_denominator,
        }
        if s.scope != "overall_accessible":
            exclusions[s.scope] = {
                "status": s.status,
                "missing_scope": s.missing_scope,
                "confirmed_overlap_items_count": s.confirmed_overlap_items_count,
                "unadjudicated_suspect_items_count": s.unadjudicated_suspect_items_count,
                "flagged_suspect_items_count": s.flagged_suspect_items_count,
            }

    audit_common.write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=report.rule_version,
        mode="audit",
        source_sha256=source_sha256,
        outputs={
            "stage_overlap_summary.tsv": stage_sha,
            "item_overlap_detail.tsv": item_sha,
            "sensitivity_summary.tsv": sensitivity_sha,
        },
        denominators=denominators,
        exclusions=exclusions,
        extra={
            "benchmark_version": report.benchmark_version,
            "similarity_threshold": report.similarity_threshold,
            "similarity_metric": report.similarity_metric,
            "ngram_size": report.ngram_size,
            "stages": list(STAGES),
            "fields": list(FIELDS),
            "unverified_stages": list(report.unverified_stages),
        },
    )
    return {
        "stage_overlap_summary": stage_path,
        "item_overlap_detail": item_path,
        "sensitivity_summary": sensitivity_path,
        "provenance": prov_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit benchmark contamination and overlap separately across "
            "pretraining, sft, and retrieval stages without publishing raw corpus text."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--benchmark-items",
        type=Path,
        required=True,
        help="Path to versioned benchmark items (JSON, JSONL, TSV, or CSV).",
    )
    parser.add_argument(
        "--stage-manifests",
        type=Path,
        required=True,
        help="Path to stage corpus manifests (JSON or JSONL).",
    )
    parser.add_argument(
        "--adjudications",
        type=Path,
        default=None,
        help="Optional path to independent adjudication records (JSON, JSONL, TSV, or CSV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh isolated output directory (or local_exports/benchmark-overlap/<run>).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.75,
        help="Similarity threshold in (0, 1] for flagging near-duplicate candidates (default: 0.75).",
    )
    parser.add_argument(
        "--similarity-metric",
        choices=SIMILARITY_METRICS,
        default="token_jaccard",
        help="Lexical similarity metric for near-duplicate detection (default: token_jaccard).",
    )
    parser.add_argument(
        "--ngram-size",
        type=int,
        default=4,
        help="Character n-gram size used when ngram_jaccard or max_jaccard is selected (default: 4).",
    )
    parser.add_argument(
        "--rule-version",
        type=str,
        default=RULE_VERSION,
        help=f"Audit rule version recorded in outputs and provenance (default: {RULE_VERSION}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    audit_common.reject_symlink_components(args.benchmark_items)
    audit_common.reject_symlink_components(args.stage_manifests)
    if args.adjudications is not None:
        audit_common.reject_symlink_components(args.adjudications)

    items = load_benchmark_items(args.benchmark_items)
    manifests, corpus_paths = load_stage_manifests(args.stage_manifests)
    adjudications = load_adjudications(args.adjudications) if args.adjudications else ()

    report = audit_benchmark_overlap(
        items,
        manifests,
        adjudications=adjudications,
        similarity_threshold=args.similarity_threshold,
        similarity_metric=args.similarity_metric,
        ngram_size=args.ngram_size,
        rule_version=args.rule_version,
    )

    source_sha256: dict[str, Path | str] = {
        "benchmark_items": args.benchmark_items,
        "stage_manifests": args.stage_manifests,
    }
    for idx, corpus_path in enumerate(sorted(set(corpus_paths))):
        source_sha256[f"corpus_source_{idx}"] = corpus_path
    if args.adjudications is not None:
        source_sha256["adjudications"] = args.adjudications

    input_paths: list[Path] = [args.benchmark_items, args.stage_manifests, *corpus_paths]
    if args.adjudications is not None:
        input_paths.append(args.adjudications)

    write_audit_outputs(
        report,
        args.output_dir,
        source_sha256=source_sha256,
        input_paths=input_paths,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
