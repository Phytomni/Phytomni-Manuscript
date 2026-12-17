#!/usr/bin/env python3
"""Unified GeneTuring task-type scoring rules, conflict audit, and SF21 summary export."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common

if TYPE_CHECKING:
    import pandas as pd


SCHEMA_VERSION = 1
RULE_VERSION = "geneturing-rules-v1"
OUTPUT_TOPIC = "geneturing-rules"

CANONICAL_TASKS: tuple[str, ...] = (
    "Gene alias",
    "Gene name conversion",
    "Gene location",
    "SNP location",
    "Gene SNP association",
    "Protein-coding genes",
    "Human genome DNA aligment",
    "Multi-species DNA aligment",
)

TASK_ALIASES: dict[str, str] = {
    "gene alias": "Gene alias",
    "gene_alias": "Gene alias",
    "gene name conversion": "Gene name conversion",
    "gene_name_conversion": "Gene name conversion",
    "gene location": "Gene location",
    "gene_location": "Gene location",
    "snp location": "SNP location",
    "snp_location": "SNP location",
    "gene snp association": "Gene SNP association",
    "gene_snp_association": "Gene SNP association",
    "protein-coding genes": "Protein-coding genes",
    "protein coding genes": "Protein-coding genes",
    "protein_coding_genes": "Protein-coding genes",
    "human genome dna aligment": "Human genome DNA aligment",
    "human genome dna alignment": "Human genome DNA aligment",
    "human_genome_dna_aligment": "Human genome DNA aligment",
    "human_genome_dna_alignment": "Human genome DNA aligment",
    "multi-species dna aligment": "Multi-species DNA aligment",
    "multi-species dna alignment": "Multi-species DNA aligment",
    "multispecies dna aligment": "Multi-species DNA aligment",
    "multispecies dna alignment": "Multi-species DNA aligment",
    "multi_species_dna_aligment": "Multi-species DNA aligment",
    "multi_species_dna_alignment": "Multi-species DNA aligment",
}

CHROMOSOME_TASKS: frozenset[str] = frozenset(
    {
        "Gene location",
        "SNP location",
        "Human genome DNA aligment",
    }
)

SPECIES_PREFIX_MAP: dict[str, tuple[str, ...]] = {
    "arabidopsis thaliana": ("AT", "At"),
    "arabidopsis": ("AT", "At"),
    "oryza sativa": ("Os", "OS"),
    "rice": ("Os", "OS"),
    "zea mays": ("Zm", "ZM"),
    "maize": ("Zm", "ZM"),
    "triticum aestivum": ("Ta", "TA"),
    "wheat": ("Ta", "TA"),
    "glycine max": ("Gm", "GM"),
    "soybean": ("Gm", "GM"),
}

SPECIES_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("homo sapiens", "human", "h. sapiens"),
    ("mus musculus", "mouse", "house mouse", "m. musculus"),
    ("rattus norvegicus", "rat", "norway rat", "brown rat", "r. norvegicus"),
    ("danio rerio", "zebrafish", "d. rerio"),
    ("gallus gallus", "chicken", "g. gallus"),
    ("saccharomyces cerevisiae", "yeast", "budding yeast", "baker's yeast", "s. cerevisiae"),
    ("caenorhabditis elegans", "worm", "roundworm", "nematode", "c. elegans"),
    ("drosophila melanogaster", "fly", "fruit fly", "d. melanogaster"),
    ("arabidopsis thaliana", "arabidopsis", "thale cress", "a. thaliana"),
    ("oryza sativa", "rice", "asian rice", "o. sativa"),
    ("zea mays", "maize", "corn", "z. mays"),
    ("glycine max", "soybean", "soya bean", "g. max"),
    ("triticum aestivum", "wheat", "bread wheat", "t. aestivum"),
    ("pan troglodytes", "chimpanzee", "chimp", "p. troglodytes"),
    ("canis lupus familiaris", "canis familiaris", "dog", "c. lupus familiaris"),
    ("sus scrofa", "pig", "boar", "swine", "s. scrofa"),
    ("bos taurus", "cow", "cattle", "b. taurus"),
    ("escherichia coli", "e. coli", "e coli"),
    ("macaca mulatta", "rhesus macaque", "macaque", "m. mulatta"),
    ("xenopus tropicalis", "frog", "western clawed frog", "x. tropicalis"),
)

_SPECIES_CANONICAL_LOOKUP: dict[str, str] = {}
for _group in SPECIES_SYNONYM_GROUPS:
    _canon = _group[0]
    for _alias in _group:
        _SPECIES_CANONICAL_LOOKUP[_alias] = _canon

_NON_GENE_UPPER_TOKENS: frozenset[str] = frozenset(
    {
        "A",
        "AN",
        "AND",
        "ANSWER",
        "ARE",
        "AS",
        "ASSOCIATED",
        "AT",
        "BE",
        "BY",
        "CHR",
        "CHROMOSOME",
        "DNA",
        "FINAL",
        "FOR",
        "FROM",
        "GENE",
        "GENES",
        "GENOME",
        "HUMAN",
        "ID",
        "IN",
        "IS",
        "IT",
        "LOCATION",
        "NA",
        "NAME",
        "NO",
        "NOT",
        "OF",
        "ON",
        "OR",
        "OUTPUT",
        "PROTEIN",
        "CODING",
        "RESULT",
        "RNA",
        "SNP",
        "SPECIES",
        "SYMBOL",
        "THE",
        "THIS",
        "TO",
        "TRUE",
        "FALSE",
        "WAS",
        "WITH",
        "YES",
    }
)

_TRUNCATION_RE = re.compile(
    r"(?:\[\s*truncated\s*\]|<\s*truncated\s*>|\(\s*truncated\s*\)|"
    r"\[\s*\.\.\.\s*\]|\[\s*output\s+truncated\s*\]|"
    r"truncated\s+at\s+\d+\s+(?:chars?|characters?|bytes?|tokens?))",
    re.IGNORECASE,
)

_LOG_CONTAMINATION_RE = re.compile(
    r"(?:</?(?:tool_call|tool_response|tool_result|search_results|retrieval_results|observation)>|"
    r"\[(?:TOOL_CALL|TOOL_RESULT|TOOL_OUTPUT|SEARCH_LOG|RETRIEVAL_LOG)\]|"
    r"^\s*(?:Tool\s+Call|Tool\s+Output|Tool\s+Result|Search\s+Query|Search\s+Results|Action\s+Input)\s*:)",
    re.IGNORECASE | re.MULTILINE,
)

_REFUSAL_RE = re.compile(
    r"(?:"
    r"\bI\s+(?:cannot|can't|am\s+unable\s+to|do\s+not\s+have\s+(?:access|enough\s+information))\b"
    r"|\b(?:cannot|unable\s+to)\s+(?:answer|determine|verify|provide|complete)\b"
    r"|\brefuse\s+to\s+(?:answer|guess)\b"
    r"|\bnot\s+enough\s+information\s+to\s+(?:answer|determine)\b"
    r"|\binsufficient\s+(?:information|data|evidence)\s+to\s+(?:answer|determine)\b"
    r")",
    re.IGNORECASE,
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|rather\s+than|instead\s+of|unlike|except|excluding)\s+(?:the\s+)?(?:gene\s+|species\s+|chromosome\s+)?)$",
    re.IGNORECASE,
)

_THINK_BLOCK_RE = re.compile(r"(?is)<\s*think\b[^>]*>.*?<\s*/\s*think\s*>")
_THINK_OPEN_RE = re.compile(r"(?is)<\s*think\b[^>]*>.*$")
_ANSWER_TAG_RE = re.compile(r"(?is)<\s*(?:answer|final_answer)\b[^>]*>(.*?)<\s*/\s*(?:answer|final_answer)\s*>")
_ANSWER_PREFIX_RE = re.compile(r"(?im)^(?:Final\s+Answer|Answer|Output)\s*[:：]\s*")

_CHROMOSOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:chr(?:omosome)?\.?\s*)"
    r"(?P<chrom>(?:[0-9]{1,2}[A-Za-z]?|[XY]|MT|M))"
    r"(?P<band>[pq][0-9]+(?:\.[0-9]+)?(?:-[pq]?[0-9]+(?:\.[0-9]+)?)?)?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_COORD_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:chr(?:omosome)?\.?\s*)?(?P<chrom>(?:[0-9]{1,2}[A-Za-z]?|[XY]|MT|M))"
    r"\s*[:]\s*(?P<start>[0-9][0-9,]*)(?:\s*[-–]\s*(?P<end>[0-9][0-9,]*))?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_GENE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9](?![A-Za-z0-9_])")
_BARE_NUMERIC_RE = re.compile(r"^\s*[0-9]+(?:\.0+)?\s*$")


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_optional_float(value: Any, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} cannot be boolean: {value!r}")
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isnan(numeric):
            return None
        if not math.isfinite(numeric):
            raise ValueError(f"{field} must be finite, got {value!r}")
        return numeric
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "nan", "none", "null"}:
        return None
    numeric = float(text)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return numeric


def normalize_task_name(task: str) -> str:
    """Normalize a GeneTuring task name to its canonical SF21 spelling."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Task name must be a non-empty string.")
    raw = re.sub(r"\s+", " ", task.strip())
    key = raw.lower()
    if key in TASK_ALIASES:
        return TASK_ALIASES[key]
    key_underscore = key.replace("-", " ").replace("_", " ")
    key_underscore = re.sub(r"\s+", " ", key_underscore).strip()
    if key_underscore in TASK_ALIASES:
        return TASK_ALIASES[key_underscore]
    raise ValueError(
        f"Unsupported GeneTuring task type {task!r}. Expected one of {CANONICAL_TASKS}."
    )


@dataclass(frozen=True)
class GeneTuringItemInput:
    """Input record for evaluating a single GeneTuring item."""

    question_id: str
    task_type: str
    species: str
    model: str
    gold_answer: str | Sequence[str] | None
    config_id: str = "default"
    raw_answer: str | None = None
    raw_answer_sha256: str | None = None
    final_answer: str | None = None
    display_answer: str | None = None
    historical_score: float | str | None = None
    source_status: str | None = None
    access_manifest_valid: bool = True
    verification_mode: str = "fresh"
    evidence_ref: str = ""
    numeric_tolerance: float | None = None
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        qid = _clean_str(self.question_id)
        if not qid:
            raise ValueError("GeneTuringItemInput.question_id must be non-empty.")
        canon_task = normalize_task_name(self.task_type)
        species = _clean_str(self.species) or "Homo sapiens"
        model = _clean_str(self.model)
        if not model:
            raise ValueError(f"GeneTuringItemInput.model must be non-empty for {qid!r}.")
        config_id = _clean_str(self.config_id) or "default"
        hist = _parse_optional_float(self.historical_score, field="historical_score")
        tol = _parse_optional_float(self.numeric_tolerance, field="numeric_tolerance")
        if tol is not None and tol < 0.0:
            raise ValueError(f"numeric_tolerance must be >= 0, got {tol!r}.")
        if self.raw_answer_sha256 is not None and _clean_str(self.raw_answer_sha256):
            digest = audit_common.validate_sha256_hex(_clean_str(self.raw_answer_sha256))
        else:
            digest = None
        if self.source_status is not None and _clean_str(self.source_status):
            status_clean = _clean_str(self.source_status)
            if status_clean not in audit_common.CANONICAL_STATUSES:
                raise ValueError(f"Unsupported source_status: {status_clean!r}")
        else:
            status_clean = None
        if not isinstance(self.access_manifest_valid, bool):
            raise ValueError("access_manifest_valid must be a boolean.")
        vmode = _clean_str(self.verification_mode) or "fresh"
        if vmode not in {"fresh", "historical"}:
            raise ValueError(f"verification_mode must be 'fresh' or 'historical', got {vmode!r}.")

        object.__setattr__(self, "question_id", qid)
        object.__setattr__(self, "task_type", canon_task)
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "config_id", config_id)
        object.__setattr__(self, "historical_score", hist)
        object.__setattr__(self, "numeric_tolerance", tol)
        object.__setattr__(self, "raw_answer_sha256", digest)
        object.__setattr__(self, "source_status", status_clean)
        object.__setattr__(self, "verification_mode", vmode)
        object.__setattr__(self, "evidence_ref", _clean_str(self.evidence_ref))
        object.__setattr__(self, "aliases", tuple(_clean_str(a) for a in self.aliases if _clean_str(a)))


@dataclass(frozen=True)
class GeneTuringScoredItem:
    """Evaluated item-level record with unified rule provenance."""

    question_id: str
    task: str
    model: str
    config_id: str
    species: str
    raw_answer_sha256: str
    final_answer: str
    gold_answer: str
    historical_score: float | None
    new_score: float | None
    status: str
    scorable: bool
    reason: str
    verification_tier: str
    rule_version: str = RULE_VERSION
    evidence_ref: str = ""

    def to_row(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "task": self.task,
            "model": self.model,
            "config_id": self.config_id,
            "species": self.species,
            "raw_answer_sha256": self.raw_answer_sha256,
            "final_answer": self.final_answer,
            "gold_answer": self.gold_answer,
            "historical_score": "" if self.historical_score is None else self.historical_score,
            "new_score": "" if self.new_score is None else self.new_score,
            "status": self.status,
            "scorable": self.scorable,
            "reason": self.reason,
            "verification_tier": self.verification_tier,
            "rule_version": self.rule_version,
            "evidence_ref": self.evidence_ref,
        }


@dataclass(frozen=True)
class HistoricalConflictRecord:
    """Conflict diff record when identical (question_id, config_id, raw_answer_sha256) rows disagree."""

    question_id: str
    task: str
    model: str
    config_id: str
    raw_answer_sha256: str
    historical_scores: str
    new_scores: str
    statuses: str
    row_count: int
    conflict_reason: str
    rule_version: str = RULE_VERSION

    def to_row(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "task": self.task,
            "model": self.model,
            "config_id": self.config_id,
            "raw_answer_sha256": self.raw_answer_sha256,
            "historical_scores": self.historical_scores,
            "new_scores": self.new_scores,
            "statuses": self.statuses,
            "row_count": self.row_count,
            "conflict_reason": self.conflict_reason,
            "rule_version": self.rule_version,
        }


def is_truncated_answer(text: str) -> bool:
    """Return True if answer text appears truncated."""
    if not text:
        return False
    stripped = text.rstrip()
    if stripped.endswith("...") or stripped.endswith("\u2026"):
        return True
    return bool(_TRUNCATION_RE.search(text))


def is_log_contaminated_answer(text: str) -> bool:
    """Return True if tool/retrieval logs are embedded in answer text."""
    if not text:
        return False
    return bool(_LOG_CONTAMINATION_RE.search(text))


def is_refusal_answer(text: str) -> bool:
    """Return True if answer text expresses an explicit refusal or inability to answer."""
    if not text:
        return False
    return bool(_REFUSAL_RE.search(text))


def extract_final_answer(raw_answer: str) -> str:
    """Extract normalized final answer text from a raw model submission."""
    text = _THINK_BLOCK_RE.sub("", raw_answer)
    text = _THINK_OPEN_RE.sub("", text).strip()
    if not text:
        return ""
    tag_matches = list(_ANSWER_TAG_RE.finditer(text))
    if tag_matches:
        text = tag_matches[-1].group(1).strip()
    text = re.sub(r"(?is)^```(?:json|text|tsv|csv)?\s*", "", text)
    text = re.sub(r"(?is)\s*```$", "", text).strip()
    prefix_matches = list(_ANSWER_PREFIX_RE.finditer(text))
    if prefix_matches:
        text = text[prefix_matches[-1].end() :].strip()
    text = re.sub(r"\s+", " ", text).strip().strip('"\'`')
    return text


def _is_negated_at(text: str, start: int) -> bool:
    window = text[max(0, start - 45) : start]
    clause = re.split(r"[,;.:|\n]", window)[-1]
    return bool(_NEGATION_PREFIX_RE.search(clause))


def species_prefixes(species: str) -> tuple[str, ...]:
    """Return species-specific gene symbol prefix variants."""
    key = re.sub(r"\s+", " ", species.strip().lower())
    return SPECIES_PREFIX_MAP.get(key, ())


def expand_gene_aliases(symbol: str, species: str) -> list[str]:
    """Expand a gene symbol with species-aware prefix variants."""
    clean = symbol.strip()
    if not clean:
        return []
    candidates = {clean}
    for prefix in species_prefixes(species):
        stripped = re.sub(rf"^{re.escape(prefix)}", "", clean, flags=re.IGNORECASE)
        if stripped and stripped != clean and len(stripped) >= 2:
            candidates.add(stripped)
        if not re.match(rf"^{re.escape(prefix)}", clean, flags=re.IGNORECASE):
            candidates.add(f"{prefix}{clean}")
    return sorted(candidates, key=lambda s: (-len(s), s.lower(), s))


def _compile_gene_boundary_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token.strip())
    return re.compile(
        rf"(?<![A-Za-z0-9_])(?<![A-Za-z0-9][.-]){escaped}(?![A-Za-z0-9_])(?![.-][A-Za-z0-9])",
        re.IGNORECASE,
    )


def match_gene_symbol_with_boundary(
    gold_aliases: Sequence[str],
    prediction: str,
    species: str,
) -> tuple[bool, str]:
    """Match any gold gene alias with strict token boundaries and species prefix variants."""
    if not prediction.strip():
        return False, ""
    expanded: list[str] = []
    seen: set[str] = set()
    for alias in gold_aliases:
        for variant in expand_gene_aliases(alias, species):
            low = variant.lower()
            if low not in seen:
                seen.add(low)
                expanded.append(variant)
    for variant in expanded:
        pattern = _compile_gene_boundary_pattern(variant)
        for match in pattern.finditer(prediction):
            if not _is_negated_at(prediction, match.start()):
                return True, match.group(0)
    return False, ""


def extract_chromosome_tokens(text: str) -> list[tuple[str, str]]:
    """Extract normalized (chrom, band) tuples using complete chromosome boundaries.

    Bare numeric strings like '1' without a chromosome prefix are intentionally NOT extracted.
    """
    if not text.strip():
        return []
    tokens: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in _CHROMOSOME_RE.finditer(text):
        if _is_negated_at(text, match.start()):
            continue
        chrom = match.group("chrom").upper()
        if chrom == "M":
            chrom = "MT"
        band = (match.group("band") or "").lower()
        pair = (chrom, band)
        if pair not in seen:
            seen.add(pair)
            tokens.append(pair)
    for match in _COORD_RE.finditer(text):
        if _is_negated_at(text, match.start()):
            continue
        chrom = match.group("chrom").upper()
        if chrom == "M":
            chrom = "MT"
        pair = (chrom, "")
        if pair not in seen:
            seen.add(pair)
            tokens.append(pair)
    return tokens


def _extract_coordinates(text: str) -> list[tuple[str, float, float | None]]:
    out: list[tuple[str, float, float | None]] = []
    for match in _COORD_RE.finditer(text):
        if _is_negated_at(text, match.start()):
            continue
        chrom = match.group("chrom").upper()
        if chrom == "M":
            chrom = "MT"
        start = float(match.group("start").replace(",", ""))
        end_raw = match.group("end")
        end = float(end_raw.replace(",", "")) if end_raw else None
        out.append((chrom, start, end))
    return out


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        if _is_negated_at(text, match.start()):
            continue
        values.append(float(match.group(0).replace(",", "")))
    return values


def match_numeric_with_tolerance(
    gold_val: float,
    pred_text: str,
    *,
    tolerance: float = 0.0,
) -> tuple[bool, str]:
    """Match a numeric gold value against predicted text within absolute tolerance."""
    if tolerance < 0.0:
        raise ValueError("tolerance must be >= 0.")
    for candidate in _extract_numbers(pred_text):
        if abs(candidate - gold_val) <= tolerance:
            return True, str(candidate)
    return False, ""


def _parse_gold_items(
    gold_answer: str | Sequence[str] | None,
    extra_aliases: Sequence[str] = (),
) -> tuple[list[list[str]], str]:
    """Parse gold answer into groups of aliases.

    ';' or sequence items denote separate required entities (set members);
    '|' denotes equivalent aliases for a single entity.
    """
    if gold_answer is None:
        return [], ""
    if isinstance(gold_answer, str):
        raw_text = gold_answer.strip()
        if not raw_text:
            return [], ""
        if ";" in raw_text:
            groups = []
            for part in raw_text.split(";"):
                aliases = [a.strip() for a in part.split("|") if a.strip()]
                if aliases:
                    groups.append(aliases)
        else:
            aliases = [a.strip() for a in raw_text.split("|") if a.strip()]
            groups = [aliases] if aliases else []
    else:
        raw_list = [str(item).strip() for item in gold_answer if str(item).strip()]
        raw_text = "; ".join(raw_list)
        groups = [[a.strip() for a in item.split("|") if a.strip()] for item in raw_list]
        groups = [g for g in groups if g]

    if extra_aliases and len(groups) == 1:
        merged = list(groups[0])
        seen = {x.lower() for x in merged}
        for alias in extra_aliases:
            if alias.lower() not in seen:
                merged.append(alias)
                seen.add(alias.lower())
        groups = [merged]
    return groups, raw_text


def _evaluate_gene_alias(
    groups: list[list[str]],
    pred: str,
    species: str,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    matched_tokens: list[str] = []
    for aliases in groups:
        ok, tok = match_gene_symbol_with_boundary(aliases, pred, species)
        if not ok:
            return False, "gene_alias_not_matched"
        matched_tokens.append(tok)
    return True, f"gene_alias_matched:{','.join(matched_tokens)}"


def _evaluate_gene_name_conversion(
    groups: list[list[str]],
    pred: str,
    species: str,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    for aliases in groups:
        # Handle Ensembl ID version stripping carefully (e.g. ENSG00000141510.12 -> ENSG00000141510)
        expanded = list(aliases)
        for alias in aliases:
            if re.match(r"^ENS[A-Z]*G\d+\.\d+$", alias, re.IGNORECASE):
                expanded.append(alias.split(".", 1)[0])
        ok, tok = match_gene_symbol_with_boundary(expanded, pred, species)
        if ok:
            return True, f"conversion_matched:{tok}"
    return False, "conversion_not_matched"


def _evaluate_chromosome_location(
    groups: list[list[str]],
    pred: str,
    *,
    numeric_tolerance: float | None = None,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    if _BARE_NUMERIC_RE.fullmatch(pred):
        return False, "missing_chromosome_prefix_bare_numeric_ambiguous"

    tol = 0.0 if numeric_tolerance is None else numeric_tolerance
    pred_chroms = extract_chromosome_tokens(pred)
    pred_coords = _extract_coordinates(pred)

    for aliases in groups:
        for gold_entry in aliases:
            gold_coords = _extract_coordinates(gold_entry)
            if gold_coords:
                g_chrom, g_start, g_end = gold_coords[0]
                for p_chrom, p_start, p_end in pred_coords:
                    if p_chrom != g_chrom:
                        continue
                    if abs(p_start - g_start) <= tol:
                        if g_end is None or (p_end is not None and abs(p_end - g_end) <= tol):
                            return True, f"coordinate_matched:{p_chrom}:{p_start}"
                continue

            gold_chroms = extract_chromosome_tokens(gold_entry)
            if gold_chroms:
                g_chrom, g_band = gold_chroms[0]
                distinct_pred_chroms = {p_chrom for p_chrom, _ in pred_chroms}
                if len(distinct_pred_chroms) > 1:
                    return False, "chromosome_conflicting_mentions"
                for p_chrom, p_band in pred_chroms:
                    if p_chrom != g_chrom:
                        continue
                    if g_band:
                        if p_band == g_band:
                            return True, f"chromosome_band_matched:{p_chrom}{p_band}"
                    else:
                        return True, f"chromosome_matched:{p_chrom}"
                continue

            # Pure numeric gold position (e.g. SNP base-pair coordinate)
            try:
                gold_num = float(gold_entry.replace(",", ""))
            except ValueError:
                gold_num = None
            if gold_num is not None:
                ok, tok = match_numeric_with_tolerance(gold_num, pred, tolerance=tol)
                if ok:
                    return True, f"numeric_location_matched:{tok}"

    return False, "location_not_matched"


def _extract_candidate_gene_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _GENE_TOKEN_RE.finditer(text):
        tok = match.group(0).strip(".-_")
        if len(tok) < 2:
            continue
        if tok.upper() in _NON_GENE_UPPER_TOKENS:
            continue
        if _CHROMOSOME_RE.fullmatch(tok):
            continue
        if _is_negated_at(text, match.start()):
            continue
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(tok)
    return tokens


def _evaluate_gene_snp_association(
    groups: list[list[str]],
    pred: str,
    species: str,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    # Every required gold member must match, and no extraneous wrong gene tokens in a structured answer.
    allowed_lower: set[str] = set()
    matched_tokens: list[str] = []
    for aliases in groups:
        ok, tok = match_gene_symbol_with_boundary(aliases, pred, species)
        if not ok:
            return False, "association_missing_required_gene"
        matched_tokens.append(tok)
        for alias in aliases:
            for variant in expand_gene_aliases(alias, species):
                allowed_lower.add(variant.lower())

    # Strict set check on predicted gene-like tokens (ignoring rsIDs like rs429358).
    pred_tokens = [
        tok
        for tok in _extract_candidate_gene_tokens(pred)
        if not re.match(r"^rs\d+$", tok, re.IGNORECASE)
    ]
    extra_tokens = [tok for tok in pred_tokens if tok.lower() not in allowed_lower]
    if extra_tokens:
        return False, f"association_extraneous_genes:{','.join(extra_tokens)}"
    return True, f"association_set_matched:{','.join(matched_tokens)}"


def _parse_boolean_coding(text: str) -> bool | None:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    if not clean:
        return None
    has_yes = bool(
        re.search(
            r"\b(?:true|yes|protein[- ]coding|is\s+(?:a\s+)?protein[- ]coding)\b",
            clean,
        )
    )
    has_no = bool(
        re.search(
            r"\b(?:false|no|non[- ]?coding|not\s+(?:a\s+)?protein[- ]coding|pseudogene|lncrna)\b",
            clean,
        )
    )
    if has_yes and has_no:
        return None
    if has_yes:
        return True
    if has_no:
        return False
    if clean in {"1", "1.0"}:
        return True
    if clean in {"0", "0.0"}:
        return False
    return None


def _evaluate_protein_coding(
    groups: list[list[str]],
    pred: str,
    species: str,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    gold_flat = [alias for grp in groups for alias in grp]
    gold_bool = _parse_boolean_coding(gold_flat[0])
    if gold_bool is not None:
        pred_bool = _parse_boolean_coding(pred)
        if pred_bool is None:
            return False, "protein_coding_unparseable_or_contradictory"
        if pred_bool == gold_bool:
            return True, f"protein_coding_matched:{gold_bool}"
        return False, f"protein_coding_mismatch:expected_{gold_bool}_got_{pred_bool}"
    return _evaluate_gene_snp_association(groups, pred, species)


def _canonicalize_species_token(text: str) -> str | None:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    if clean in _SPECIES_CANONICAL_LOOKUP:
        return _SPECIES_CANONICAL_LOOKUP[clean]
    return None


def _extract_species_mentions(text: str) -> set[str]:
    found: set[str] = set()
    for alias, canonical in _SPECIES_CANONICAL_LOOKUP.items():
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", re.IGNORECASE)
        for match in pattern.finditer(text):
            if not _is_negated_at(text, match.start()):
                found.add(canonical)
    return found


def _evaluate_multi_species_alignment(
    groups: list[list[str]],
    pred: str,
) -> tuple[bool, str]:
    if not groups:
        return False, "empty_gold"
    gold_species: set[str] = set()
    for grp in groups:
        for alias in grp:
            canon = _canonicalize_species_token(alias)
            gold_species.add(canon if canon else alias.strip().lower())
    pred_species = _extract_species_mentions(pred)
    if not pred_species:
        # Fallback to exact boundary check on raw species string
        for grp in groups:
            for alias in grp:
                pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", re.IGNORECASE)
                match = pattern.search(pred)
                if match and not _is_negated_at(pred, match.start()):
                    return True, f"species_matched:{alias}"
        return False, "species_not_matched"
    if len(pred_species) > 1 and not pred_species.issubset(gold_species):
        return False, f"species_conflicting_mentions:{','.join(sorted(pred_species))}"
    if pred_species & gold_species:
        return True, f"species_matched:{','.join(sorted(pred_species & gold_species))}"
    return False, "species_not_matched"


def evaluate_task_answer(
    *,
    task: str,
    gold_answer: str | Sequence[str] | None,
    final_answer: str,
    species: str = "Homo sapiens",
    numeric_tolerance: float | None = None,
    aliases: Sequence[str] = (),
) -> tuple[bool, str]:
    """Evaluate a clean extracted final_answer against gold using the task's unified rule."""
    canon_task = normalize_task_name(task)
    groups, _ = _parse_gold_items(gold_answer, extra_aliases=aliases)
    if canon_task == "Gene alias":
        return _evaluate_gene_alias(groups, final_answer, species)
    if canon_task == "Gene name conversion":
        return _evaluate_gene_name_conversion(groups, final_answer, species)
    if canon_task in {"Gene location", "SNP location", "Human genome DNA aligment"}:
        return _evaluate_chromosome_location(
            groups,
            final_answer,
            numeric_tolerance=numeric_tolerance,
        )
    if canon_task == "Gene SNP association":
        return _evaluate_gene_snp_association(groups, final_answer, species)
    if canon_task == "Protein-coding genes":
        return _evaluate_protein_coding(groups, final_answer, species)
    if canon_task == "Multi-species DNA aligment":
        return _evaluate_multi_species_alignment(groups, final_answer)
    raise ValueError(f"Unhandled GeneTuring task type: {canon_task!r}")


def evaluate_item(item: GeneTuringItemInput) -> GeneTuringScoredItem:
    """Evaluate a single GeneTuring item with full status, provenance, and boundary safety."""
    _, gold_text = _parse_gold_items(item.gold_answer, extra_aliases=item.aliases)
    tier = (
        "verified_historical"
        if item.verification_mode == "historical" and item.access_manifest_valid
        else "unverified_historical"
        if item.verification_mode == "historical" and not item.access_manifest_valid
        else "fresh_isolated"
        if item.access_manifest_valid
        else "unverified"
    )

    if item.source_status in audit_common.NON_SCORABLE_STATUSES:
        raw_sha = item.raw_answer_sha256 or (
            audit_common.sha256_bytes(item.raw_answer.encode("utf-8"))
            if isinstance(item.raw_answer, str) and item.raw_answer != ""
            else ""
        )
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=raw_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=item.source_status,
            scorable=False,
            reason=f"preserved_{item.source_status}",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    if not item.access_manifest_valid:
        raw_sha = item.raw_answer_sha256 or (
            audit_common.sha256_bytes(item.raw_answer.encode("utf-8"))
            if isinstance(item.raw_answer, str) and item.raw_answer != ""
            else ""
        )
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=raw_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_UNVERIFIED,
            scorable=False,
            reason="missing_or_invalid_access_manifest",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    raw_text = "" if item.raw_answer is None else str(item.raw_answer)
    if not raw_text.strip():
        display_text = _clean_str(item.display_answer)
        if display_text or item.historical_score is not None:
            reason = (
                "ambiguous_bare_numeric_display_without_verified_raw_submission"
                if _BARE_NUMERIC_RE.fullmatch(display_text)
                else "missing_raw_answer_cannot_infer_from_display_or_history"
            )
            return GeneTuringScoredItem(
                question_id=item.question_id,
                task=item.task_type,
                model=item.model,
                config_id=item.config_id,
                species=item.species,
                raw_answer_sha256=item.raw_answer_sha256 or "",
                final_answer="",
                gold_answer=gold_text,
                historical_score=item.historical_score,
                new_score=None,
                status=audit_common.STATUS_UNVERIFIED,
                scorable=False,
                reason=reason,
                verification_tier=tier,
                evidence_ref=item.evidence_ref,
            )
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256="",
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_NOT_MEASURED,
            scorable=False,
            reason="missing_raw_answer",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    computed_sha = audit_common.sha256_bytes(raw_text.encode("utf-8"))
    if item.raw_answer_sha256 is not None and item.raw_answer_sha256 != computed_sha:
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=computed_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_UNVERIFIED,
            scorable=False,
            reason="raw_answer_sha256_mismatch",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    if is_truncated_answer(raw_text):
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=computed_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_TRUNCATED,
            scorable=False,
            reason="truncated_raw_answer",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    if is_log_contaminated_answer(raw_text):
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=computed_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_LOG_CONTAMINATED,
            scorable=False,
            reason="log_contaminated_raw_answer",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    if is_refusal_answer(raw_text):
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=computed_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_NOT_MEASURED,
            scorable=False,
            reason="refusal",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    final_ans = (
        _clean_str(item.final_answer)
        if item.final_answer is not None and _clean_str(item.final_answer)
        else extract_final_answer(raw_text)
    )
    if not final_ans:
        return GeneTuringScoredItem(
            question_id=item.question_id,
            task=item.task_type,
            model=item.model,
            config_id=item.config_id,
            species=item.species,
            raw_answer_sha256=computed_sha,
            final_answer="",
            gold_answer=gold_text,
            historical_score=item.historical_score,
            new_score=None,
            status=audit_common.STATUS_INVALID_FORMAT,
            scorable=False,
            reason="empty_final_answer_after_extraction",
            verification_tier=tier,
            evidence_ref=item.evidence_ref,
        )

    matched, match_reason = evaluate_task_answer(
        task=item.task_type,
        gold_answer=item.gold_answer,
        final_answer=final_ans,
        species=item.species,
        numeric_tolerance=item.numeric_tolerance,
        aliases=item.aliases,
    )
    new_score = 1.0 if matched else 0.0
    if matched:
        status = (
            audit_common.STATUS_VERIFIED
            if item.verification_mode == "historical"
            else audit_common.STATUS_MEASURED
        )
    else:
        status = audit_common.STATUS_MEASURED_ZERO

    return GeneTuringScoredItem(
        question_id=item.question_id,
        task=item.task_type,
        model=item.model,
        config_id=item.config_id,
        species=item.species,
        raw_answer_sha256=computed_sha,
        final_answer=final_ans,
        gold_answer=gold_text,
        historical_score=item.historical_score,
        new_score=new_score,
        status=status,
        scorable=True,
        reason=match_reason,
        verification_tier=tier,
        evidence_ref=item.evidence_ref,
    )


def detect_historical_conflicts(
    scored_items: Sequence[GeneTuringScoredItem],
) -> list[HistoricalConflictRecord]:
    """Detect rows sharing (question_id, config_id, raw_answer_sha256) with conflicting historical scores."""
    grouped: dict[tuple[str, str, str], list[GeneTuringScoredItem]] = defaultdict(list)
    for item in scored_items:
        grouped[(item.question_id, item.config_id, item.raw_answer_sha256)].append(item)

    conflicts: list[HistoricalConflictRecord] = []
    for (qid, config_id, raw_sha), rows in sorted(grouped.items()):
        hist_vals = sorted(
            {
                f"{row.historical_score:.15g}"
                for row in rows
                if row.historical_score is not None
            }
        )
        if len(hist_vals) <= 1:
            continue
        new_vals = sorted(
            {
                "NA" if row.new_score is None else f"{row.new_score:.15g}"
                for row in rows
            }
        )
        statuses = sorted({row.status for row in rows})
        models = sorted({row.model for row in rows})
        tasks = sorted({row.task for row in rows})
        reason = (
            "identical_raw_answer_conflicting_historical_scores"
            if raw_sha
            else "missing_raw_answer_conflicting_historical_scores"
        )
        conflicts.append(
            HistoricalConflictRecord(
                question_id=qid,
                task="|".join(tasks),
                model="|".join(models),
                config_id=config_id,
                raw_answer_sha256=raw_sha,
                historical_scores="|".join(hist_vals),
                new_scores="|".join(new_vals),
                statuses="|".join(statuses),
                row_count=len(rows),
                conflict_reason=reason,
            )
        )
    return conflicts


def summarize_per_task(
    scored_items: Sequence[GeneTuringScoredItem],
) -> list[dict[str, Any]]:
    """Aggregate scored items into SF21-compatible per-(model, task) summary rows."""
    grouped: dict[tuple[str, str], list[GeneTuringScoredItem]] = defaultdict(list)
    key_order: list[tuple[str, str]] = []
    for item in scored_items:
        key = (item.model, item.task)
        if key not in grouped:
            key_order.append(key)
        grouped[key].append(item)

    summary_rows: list[dict[str, Any]] = []
    for model, task in key_order:
        rows = grouped[(model, task)]
        total_n = len(rows)
        scorable_rows = [r for r in rows if r.scorable and r.new_score is not None]
        measured_n = len(scorable_rows)
        not_measured_n = total_n - measured_n
        unverified_n = sum(1 for r in rows if r.status == audit_common.STATUS_UNVERIFIED)
        correct_n = int(round(sum(float(r.new_score) for r in scorable_rows if r.new_score is not None)))
        tiers = sorted({r.verification_tier for r in rows})
        tier_label = tiers[0] if len(tiers) == 1 else "mixed"

        if measured_n > 0:
            accuracy = sum(float(r.new_score) for r in scorable_rows if r.new_score is not None) / measured_n
            if accuracy == 0.0:
                status = audit_common.STATUS_MEASURED_ZERO
            elif all(r.status == audit_common.STATUS_VERIFIED for r in scorable_rows) and unverified_n == 0:
                status = audit_common.STATUS_VERIFIED
            else:
                status = audit_common.STATUS_MEASURED
            accuracy_out: Any = f"{accuracy:.6f}"
        else:
            accuracy_out = ""
            non_scorable_statuses = [r.status for r in rows if r.status in audit_common.NON_SCORABLE_STATUSES]
            unique_statuses = set(non_scorable_statuses)
            if len(unique_statuses) == 1:
                status = next(iter(unique_statuses))
            elif audit_common.STATUS_UNVERIFIED in unique_statuses:
                status = audit_common.STATUS_UNVERIFIED
            else:
                status = audit_common.STATUS_NOT_MEASURED

        custom_refs = [r.evidence_ref for r in rows if r.evidence_ref]
        ref_note = (
            f"Rule {RULE_VERSION} ({tier_label}): {correct_n}/{measured_n} scorable "
            f"(total={total_n}, non_scorable={not_measured_n}, unverified={unverified_n})."
        )
        if custom_refs:
            ref_note = f"{ref_note} {custom_refs[0]}"

        summary_rows.append(
            {
                "model": model,
                "task": task,
                "accuracy": accuracy_out,
                "status": status,
                "evidence_ref": ref_note,
                "measured_n": measured_n,
                "correct_n": correct_n,
                "not_measured_n": not_measured_n,
                "unverified_n": unverified_n,
                "total_n": total_n,
                "verification_tier": tier_label,
                "rule_version": RULE_VERSION,
            }
        )
    return summary_rows


def _write_rows_tsv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], path: Path) -> str:
    import pandas as pd

    frame = pd.DataFrame(list(rows), columns=list(columns))
    return audit_common.write_tsv(frame, path)


ITEM_SCORE_COLUMNS: tuple[str, ...] = (
    "question_id",
    "task",
    "model",
    "config_id",
    "species",
    "raw_answer_sha256",
    "final_answer",
    "gold_answer",
    "historical_score",
    "new_score",
    "status",
    "scorable",
    "reason",
    "verification_tier",
    "rule_version",
    "evidence_ref",
)

PER_TASK_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model",
    "task",
    "accuracy",
    "status",
    "evidence_ref",
    "measured_n",
    "correct_n",
    "not_measured_n",
    "unverified_n",
    "total_n",
    "verification_tier",
    "rule_version",
)

CONFLICT_COLUMNS: tuple[str, ...] = (
    "question_id",
    "task",
    "model",
    "config_id",
    "raw_answer_sha256",
    "historical_scores",
    "new_scores",
    "statuses",
    "row_count",
    "conflict_reason",
    "rule_version",
)


def evaluate_and_export(
    items: Sequence[GeneTuringItemInput],
    output_dir: Path,
    *,
    mode: str = "recompute",
    source_sha256: Mapping[str, Path | str] | None = None,
    input_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Evaluate GeneTuring items, export item scores, summary, conflict diff, and provenance."""
    out_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )
    scored = [evaluate_item(item) for item in items]
    conflicts = detect_historical_conflicts(scored)
    summary = summarize_per_task(scored)

    item_path = out_dir / "item_scores.tsv"
    summary_path = out_dir / "per_task_summary.tsv"
    conflicts_path = out_dir / "historical_conflicts.tsv"
    provenance_path = out_dir / "rules_provenance.json"

    outputs_sha = {
        "item_scores": _write_rows_tsv([s.to_row() for s in scored], ITEM_SCORE_COLUMNS, item_path),
        "per_task_summary": _write_rows_tsv(summary, PER_TASK_SUMMARY_COLUMNS, summary_path),
        "historical_conflicts": _write_rows_tsv(
            [c.to_row() for c in conflicts], CONFLICT_COLUMNS, conflicts_path
        ),
    }

    denominators = {
        "total_items": len(scored),
        "scorable_items": sum(1 for s in scored if s.scorable),
        "non_scorable_items": sum(1 for s in scored if not s.scorable),
        "conflict_groups": len(conflicts),
    }
    exclusions: dict[str, int] = {}
    for s in scored:
        if not s.scorable:
            exclusions[s.status] = exclusions.get(s.status, 0) + 1

    audit_common.write_provenance(
        provenance_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode=mode,
        source_sha256=source_sha256 or {"inline_items": audit_common.canonical_json_digest([s.to_row() for s in scored])},
        outputs=outputs_sha,
        denominators=denominators,
        exclusions=exclusions,
    )
    return {
        "scored_items": scored,
        "summary_rows": summary,
        "conflicts": conflicts,
        "output_dir": out_dir,
        "outputs": {
            "item_scores": item_path,
            "per_task_summary": summary_path,
            "historical_conflicts": conflicts_path,
            "provenance": provenance_path,
        },
    }


def _load_items_from_tsv(path: Path, *, numeric_tolerance: float | None = None) -> list[GeneTuringItemInput]:
    items: list[GeneTuringItemInput] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            aliases_raw = row.get("aliases", "")
            aliases = tuple(a.strip() for a in aliases_raw.split("|") if a.strip()) if aliases_raw else ()
            manifest_raw = str(row.get("access_manifest_valid", "true")).strip().lower()
            manifest_valid = manifest_raw not in {"0", "false", "no", "n"}
            items.append(
                GeneTuringItemInput(
                    question_id=row["question_id"],
                    task_type=row["task_type"],
                    species=row.get("species", "Homo sapiens"),
                    model=row["model"],
                    config_id=row.get("config_id", "default"),
                    gold_answer=row.get("gold_answer") or row.get("gold"),
                    raw_answer=row.get("raw_answer"),
                    raw_answer_sha256=row.get("raw_answer_sha256") or None,
                    final_answer=row.get("final_answer") or None,
                    display_answer=row.get("display_answer") or None,
                    historical_score=row.get("historical_score"),
                    source_status=row.get("source_status") or None,
                    access_manifest_valid=manifest_valid,
                    verification_mode=row.get("verification_mode", "fresh"),
                    evidence_ref=row.get("evidence_ref", ""),
                    numeric_tolerance=(
                        _parse_optional_float(row.get("numeric_tolerance"), field="numeric_tolerance")
                        if row.get("numeric_tolerance")
                        else numeric_tolerance
                    ),
                    aliases=aliases,
                )
            )
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate GeneTuring answers using unified task-type rules and export SF21-compatible summaries."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input TSV with GeneTuring item rows.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (outside repo or under local_exports/geneturing-rules/<run>).",
    )
    parser.add_argument(
        "--numeric-tolerance",
        type=float,
        default=0.0,
        help="Default numeric tolerance for coordinate/position tasks (default: 0.0).",
    )
    parser.add_argument(
        "--mode",
        default="recompute",
        choices=("recompute", "historical_audit"),
        help="Audit mode recorded in provenance sidecar.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    input_path = Path(args.input)
    audit_common.reject_symlink_components(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input TSV not found: {input_path}")
    items = _load_items_from_tsv(input_path, numeric_tolerance=args.numeric_tolerance)
    evaluate_and_export(
        items,
        args.output_dir,
        mode=args.mode,
        source_sha256={"input_tsv": input_path},
        input_paths=(input_path,),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
