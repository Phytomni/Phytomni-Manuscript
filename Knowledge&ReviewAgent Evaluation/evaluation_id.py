#!/usr/bin/env python3
"""ID benchmark evaluator.

Evaluate gene-name answers against pipe-separated gold aliases. The matching
logic follows the original species-aware ID benchmark rule: a prediction is
correct when it contains any gold alias, with simple species prefix variants
for Arabidopsis, rice, maize, and wheat.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
import csv
import hashlib
import html
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

MAIN_SPECIES = [
    "Oryza sativa",
    "Arabidopsis thaliana",
    "Zea mays",
    "Glycine max",
    "Triticum Aestivum",
]
CORE_COLUMNS = {
    "ID",
    "Species",
    "species",
    "Query",
    "query",
    "Answer",
    "answer",
    "Reference",
    "reference",
    "Prompts",
    "Prompts_modified",
    "prompt",
}


def ensure_dependencies() -> None:
    global pd, plt, openpyxl
    try:
        import openpyxl as _openpyxl
        import pandas as _pd
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt
    except ImportError as exc:
        raise RuntimeError("Install pandas, openpyxl, and matplotlib before running this evaluator.") from exc
    openpyxl = _openpyxl
    pd = _pd
    plt = _plt


def decode_tokens(value: Any) -> str:
    text = html.unescape("" if value is None else str(value))
    replacements = {
        "__LT__": "<",
        "__GT__": ">",
        "__PIPE__": " | ",
        "PIPE__": " | ",
        "__SEMI__": ";",
        "SEMI__": ";",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def strip_think(text: str) -> str:
    text = re.sub(r"(?is)<\s*think\b[^>]*>.*?<\s*/\s*think\s*>", "", text)
    text = re.sub(r"(?is)<\s*think\b[^>]*>.*$", "", text)
    return text.strip()


def strip_wrappers(text: str) -> str:
    text = text.strip()
    text = re.sub(r"(?is)^```(?:json|text|python)?\s*", "", text)
    text = re.sub(r"(?is)\s*```$", "", text).strip()
    text = re.sub(r"(?is)^Output\s*:\s*", "", text).strip()
    text = re.sub(r"(?is)^Final\s*Answer\s*[:：]\s*", "", text).strip()
    text = re.sub(r"(?is)^Answer\s*[:：]\s*", "", text).strip()
    return text


def parse_gene_json(text: str) -> str:
    candidates = [text]
    candidates.extend(m.group(0) for m in re.finditer(r"\{.*?\}", text, flags=re.S))
    keys = ["Gene Names", "Gene names", "gene_names", "Gene_Names", "genes", "Genes", "answer", "Answer"]
    for candidate in candidates:
        for raw in (candidate, candidate.replace("'", '"')):
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            if isinstance(obj, dict):
                for key in keys:
                    if key in obj and str(obj[key]).strip():
                        return str(obj[key]).strip()
    return ""


def extract_tag_block(text: str) -> str:
    blocks = list(
        re.finditer(
            r"(?is)<\s*(?:answer|response)\b[^>]*>(.*?)<\s*/\s*(?:answer|response)\s*>",
            text,
        )
    )
    if blocks:
        return blocks[-1].group(1).strip()
    openings = list(re.finditer(r"(?is)<\s*(?:answer|response)\b[^>]*>", text))
    if openings:
        return text[openings[-1].end() :].strip()
    return text


def extract_label(text: str) -> str:
    matches = list(re.finditer(r"(?is)(?:Gene\s*Names?|Genes?|基因名)\s*[:：]\s*", text))
    if not matches:
        return ""
    tail = text[matches[-1].end() :].strip()
    tail = re.split(r"(?is)(?:Reference|Reason|Explanation|Note|分析|理由)\s*[:：]", tail, maxsplit=1)[0]
    return tail.strip().strip('"\'{}[]`')


def last_gene_like_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return text.strip()
    gene_pat = re.compile(r"\b(?:AT\dG\d+|Os\w+|Zm\w+|Glyma\.|TraesCS|Ta\w+|PUB\d+|NAC\d+|WRKY\d+)\b", re.I)
    for line in reversed(lines[-5:]):
        if "|" in line or gene_pat.search(line):
            return line.strip('"\'{}[]`')
    return text.strip().strip('"\'{}[]`')


_EXPLANATION_SPLIT_RE = re.compile(
    r"(?is)(?:^|\n|\s+)(?:Reference|Reason|Explanation|Note|分析|理由)\s*[:：]"
)
_EXPLANATION_LEADING_RE = re.compile(
    r"(?is)^\s*(?:Reference|Reason|Explanation|Note|分析|理由)\s*[:：]"
)
_ANSWER_LINE_RE = re.compile(r"(?im)^(?:Final\s*Answer|Answer|Output)\s*[:：]\s*")
_GENE_LABEL_RE = re.compile(r"(?is)(?:Gene\s*Names?|Genes?|基因名)\s*[:：]\s*")
_CHR_TOKEN_RE = re.compile(r"^chr(?:[0-9]{1,2}|[xy])$", flags=re.I)
_NEGATION_PREFIX_RE = re.compile(
    r"(?is)(?:"
    r"(?:\b(?:not|no|never|neither|nor|rather\s+than|instead\s+of|unlike|except|excluding|non-?))\s+(?:(?:the|a|an)\s+)?(?:gene\s+)?"
    r"|(?:并非|不是|非|而不是|排除|不同于|而非)\s*(?:基因)?"
    r")$"
)
_GENE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9](?![A-Za-z0-9_])"
)
_NON_GENE_ACRONYMS = frozenset(
    {
        "ID",
        "OK",
        "NA",
        "NO",
        "OR",
        "AND",
        "NOT",
        "THE",
        "IS",
        "ARE",
        "WAS",
        "WERE",
        "BE",
        "IN",
        "ON",
        "OF",
        "TO",
        "FOR",
        "WITH",
        "FROM",
        "BY",
        "AS",
        "AT",
        "IT",
        "THIS",
        "THAT",
        "GENE",
        "GENES",
        "ANSWER",
        "FINAL",
        "NAME",
        "NAMES",
        "OUTPUT",
        "NONE",
        "NULL",
        "UNKNOWN",
        "PLANT",
        "PLANTS",
        "RICE",
        "MAIZE",
        "WHEAT",
        "SOYBEAN",
        "CANDIDATE",
        "RESULT",
        "DNA",
        "RNA",
        "MRNA",
        "CDNA",
        "CDS",
        "ORF",
        "UTR",
        "SNP",
        "QTL",
        "GWAS",
        "PCR",
        "WT",
        "KO",
        "OE",
        "TF",
        "GO",
        "EC",
        "GA",
        "ABA",
        "IAA",
        "JA",
        "SA",
        "BR",
        "CK",
        "ROS",
        "PMID",
        "PMCID",
        "DOI",
        "URL",
        "HTTP",
        "HTTPS",
        "TDNA",
        "T-DNA",
        "KEGG",
        "NCBI",
        "RAP",
        "MSU",
        "TAIR",
        "JSON",
    }
)
_SPECIES_WORDS = frozenset(
    {
        "oryza",
        "sativa",
        "arabidopsis",
        "thaliana",
        "zea",
        "mays",
        "glycine",
        "max",
        "triticum",
        "aestivum",
        "rice",
        "maize",
        "wheat",
        "soybean",
    }
)


class ParsedGeneAnswer(NamedTuple):
    raw_text: str
    raw_answer_sha256: str
    post_think_text: str
    post_think_sha256: str
    cleaned_answer: str
    final_answer: str
    unparseable_reason: str
    has_conflicting_blocks: bool


class EntityMatchResult(NamedTuple):
    matched: bool
    matched_snippet: str
    matched_alias: str
    negated_match: bool
    conflicting_candidates: bool
    matched_groups: int
    required_groups: int


class ModelSlot(NamedTuple):
    col_index: int
    col_letter: str
    header: str
    slot_id: str
    stored_label_col_index: int | None


DIFF_CATEGORIES = (
    "empty_answer",
    "conflicting_answer",
    "explanation_mention_only",
    "substring_or_regex_false_positive",
    "agree_true",
    "agree_false",
    "mode_divergence",
)


def excel_column_letter(zero_based_index: int) -> str:
    """Convert a 0-based column index into an Excel column letter (0 -> A, 58 -> BG)."""
    if zero_based_index < 0:
        raise ValueError(f"Column index must be non-negative: {zero_based_index}")
    n = zero_based_index + 1
    letters: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def _atomic_write_tsv(frame, path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to write TSV through symbolic link: {path}")
    encoded = frame.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def read_raw_table(path: Path, sheet: str | int | None = None) -> tuple[list[str], list[list[Any]]]:
    """Read .xlsx or .csv preserving duplicate column headers and original 0-based indices."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        ensure_dependencies()
        with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as wb:
            if not wb.worksheets:
                return [], []
            if sheet is None:
                ws = wb.worksheets[0]
            elif isinstance(sheet, int):
                ws = wb.worksheets[sheet]
            else:
                ws = wb[sheet]
            iterator = ws.iter_rows(values_only=True)
            try:
                raw_header = next(iterator)
            except StopIteration:
                return [], []
            headers = ["" if v is None else str(v) for v in raw_header]
            width = len(headers)
            rows: list[list[Any]] = []
            for raw_row in iterator:
                values = ["" if v is None else v for v in raw_row]
                if len(values) < width:
                    values.extend([""] * (width - len(values)))
                elif len(values) > width:
                    values = values[:width]
                rows.append(values)
            while rows and all(v == "" for v in rows[-1]):
                rows.pop()
            return headers, rows
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                raw_header = next(reader)
            except StopIteration:
                return [], []
            headers = [str(v) for v in raw_header]
            width = len(headers)
            rows = []
            for raw_row in reader:
                if not raw_row:
                    continue
                values: list[Any] = list(raw_row)
                if len(values) < width:
                    values.extend([""] * (width - len(values)))
                elif len(values) > width:
                    values = values[:width]
                rows.append(values)
            return headers, rows
    raise ValueError(f"Unsupported input extension: {path.suffix}")


def _is_stored_label_header(model_header: str, candidate: str, *, is_adjacent: bool) -> bool:
    if not candidate:
        return False
    expected = {f"{model_header}__correct", f"{model_header}_check", f"{model_header}__judgment"}
    if model_header.endswith("__answer"):
        base = model_header[: -len("__answer")]
        expected.update({f"{base}__correct", f"{base}_check", f"{base}__judgment"})
    if candidate in expected:
        return True
    if is_adjacent and candidate.strip().lower() in {"judgment", "correct", "check"}:
        return True
    return False


def resolve_model_slots(
    headers: Sequence[str],
    *,
    requested_models: Sequence[str] | None,
    id_column: str,
    species_column: str,
    answer_column: str,
) -> tuple[dict[str, int], list[ModelSlot]]:
    """Resolve required base columns and all model slots while preserving duplicate headers."""
    base_indices: dict[str, int] = {}
    missing_base: list[str] = []
    for required in (id_column, species_column, answer_column):
        matches = [idx for idx, h in enumerate(headers) if h == required]
        if not matches:
            missing_base.append(required)
        elif len(matches) > 1:
            raise ValueError(f"Duplicate required column: {required!r}")
        else:
            base_indices[required] = matches[0]
    if missing_base:
        raise ValueError(f"Missing required columns: {sorted(missing_base)}")

    base_index_set = set(base_indices.values())
    if requested_models:
        missing_models = [m for m in requested_models if m not in headers]
        if missing_models:
            raise ValueError(f"Missing model columns: {missing_models}")
        requested_set = set(requested_models)
        selected_indices = [
            idx for idx, h in enumerate(headers) if idx not in base_index_set and h in requested_set
        ]
    else:
        answer_indices = [
            idx
            for idx, h in enumerate(headers)
            if idx not in base_index_set and h.endswith("__answer")
        ]
        if answer_indices:
            selected_indices = answer_indices
        else:
            selected_indices = [
                idx
                for idx, h in enumerate(headers)
                if idx not in base_index_set
                and h
                and h not in CORE_COLUMNS
                and not h.endswith("__correct")
                and not h.endswith("_check")
                and not h.endswith("__judgment")
                and h.strip().lower() not in {"judgment", "correct", "check"}
                and not h.startswith("Unnamed:")
            ]

    if not selected_indices:
        raise ValueError("No model columns found. Pass --models explicitly.")

    header_counts = Counter(headers[idx] for idx in selected_indices)
    slots: list[ModelSlot] = []
    for idx in selected_indices:
        header = headers[idx]
        letter = excel_column_letter(idx)
        slot_id = header if header_counts[header] == 1 else f"{header}__col{idx}_{letter}"

        stored_idx: int | None = None
        if idx + 1 < len(headers) and _is_stored_label_header(header, headers[idx + 1], is_adjacent=True):
            stored_idx = idx + 1
        elif header_counts[header] == 1:
            non_adj = [
                j
                for j, h in enumerate(headers)
                if j != idx and _is_stored_label_header(header, h, is_adjacent=False)
            ]
            if len(non_adj) == 1:
                stored_idx = non_adj[0]

        slots.append(
            ModelSlot(
                col_index=idx,
                col_letter=letter,
                header=header,
                slot_id=slot_id,
                stored_label_col_index=stored_idx,
            )
        )
    return base_indices, slots


def _parse_stored_label(value: Any) -> tuple[str, bool | None]:
    if value is None:
        return "", None
    if isinstance(value, bool):
        return ("1" if value else "0"), value
    text = str(value).strip()
    if not text:
        return "", None
    low = text.lower()
    if low in {"1", "1.0", "true", "yes", "correct"}:
        return text, True
    if low in {"0", "0.0", "false", "no", "incorrect"}:
        return text, False
    return text, None


def evaluate_cells(
    rows: Sequence[Sequence[Any]],
    *,
    base_indices: dict[str, int],
    id_column: str,
    species_column: str,
    answer_column: str,
    model_slots: Sequence[ModelSlot],
    main_species: list[str],
    multi_answer_mode: str = "any",
):
    """Evaluate every (row, model_slot) across regex, literal, and entity modes with exhaustive diff categories."""
    ensure_dependencies()
    diff_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    category_counter: Counter[str] = Counter()

    id_idx = base_indices[id_column]
    sp_idx = base_indices[species_column]
    ans_idx = base_indices[answer_column]

    for row_index, row in enumerate(rows):
        question_id = "" if row[id_idx] is None else str(row[id_idx])
        species = "" if row[sp_idx] is None else str(row[sp_idx])
        sp_group = species_group(species, main_species)
        gold = "" if row[ans_idx] is None else str(row[ans_idx])

        for slot in model_slots:
            raw_val = row[slot.col_index]
            parsed = parse_gene_answer(raw_val)
            regex_ok = check_match(gold, parsed.cleaned_answer, species, mode="regex")
            literal_ok = check_match(gold, parsed.cleaned_answer, species, mode="literal")
            entity_res = match_entity(gold, parsed.final_answer, species, multi_answer_mode=multi_answer_mode)
            post_think_res = match_entity(
                gold, parsed.post_think_text, species, multi_answer_mode=multi_answer_mode
            )
            entity_ok = entity_res.matched and not parsed.has_conflicting_blocks

            stored_raw = "" if slot.stored_label_col_index is None else row[slot.stored_label_col_index]
            stored_text, stored_bool = _parse_stored_label(stored_raw)
            stored_disagrees = stored_bool is not None and stored_bool != entity_ok

            if parsed.unparseable_reason:
                category = "empty_answer"
                reason = parsed.unparseable_reason
            elif parsed.has_conflicting_blocks or entity_res.negated_match or entity_res.conflicting_candidates:
                category = "conflicting_answer"
                flags = []
                if parsed.has_conflicting_blocks:
                    flags.append("conflicting_blocks")
                if entity_res.negated_match:
                    flags.append("negated_match")
                if entity_res.conflicting_candidates:
                    flags.append("conflicting_candidates")
                reason = ",".join(flags)
            elif (not entity_ok) and (
                post_think_res.matched_groups > entity_res.matched_groups or post_think_res.negated_match
            ):
                category = "explanation_mention_only"
                reason = "gold_entity_only_in_post_think_explanation"
            elif (not entity_ok) and entity_res.matched_groups == 0 and (regex_ok or literal_ok):
                category = "substring_or_regex_false_positive"
                reason = "legacy_matched_without_entity_boundary"
            elif entity_ok and regex_ok and literal_ok:
                category = "agree_true"
                reason = "all_modes_agree_true"
            elif (not entity_ok) and (not regex_ok) and (not literal_ok):
                category = "agree_false"
                reason = "all_modes_agree_false"
            else:
                category = "mode_divergence"
                reason = "mode_rule_divergence"

            needs_adjudication = bool(
                stored_disagrees
                or category in {"conflicting_answer", "explanation_mention_only", "mode_divergence"}
                or parsed.unparseable_reason in {"empty_after_strip_think", "unclosed_think_tag", "empty_after_clean"}
            )
            category_counter[category] += 1

            diff_rows.append(
                {
                    "row_index": row_index,
                    "question_id": question_id,
                    "species": species,
                    "species_group": sp_group,
                    "original_col_index": slot.col_index,
                    "original_col_letter": slot.col_letter,
                    "model_column": slot.header,
                    "model_slot_id": slot.slot_id,
                    "raw_answer_sha256": parsed.raw_answer_sha256,
                    "post_think_sha256": parsed.post_think_sha256,
                    "cleaned_answer": parsed.cleaned_answer,
                    "final_answer": parsed.final_answer,
                    "unparseable_reason": parsed.unparseable_reason,
                    "stored_label": stored_text,
                    "stored_label_disagrees": stored_disagrees,
                    "regex_correct": regex_ok,
                    "literal_correct": literal_ok,
                    "entity_correct": entity_ok,
                    "matched_snippet": entity_res.matched_snippet,
                    "matched_alias": entity_res.matched_alias,
                    "multi_answer_mode": multi_answer_mode,
                    "diff_category": category,
                    "diff_reason": reason,
                    "needs_adjudication": needs_adjudication,
                }
            )
            audit_rows.append(
                {
                    "row_index": row_index,
                    "question_id": question_id,
                    "original_col_index": slot.col_index,
                    "original_col_letter": slot.col_letter,
                    "model_column": slot.header,
                    "model_slot_id": slot.slot_id,
                    "raw_answer_sha256": parsed.raw_answer_sha256,
                    "post_think_sha256": parsed.post_think_sha256,
                    "cleaned_answer": parsed.cleaned_answer,
                    "final_answer": parsed.final_answer,
                    "unparseable_reason": parsed.unparseable_reason,
                    "has_conflicting_blocks": parsed.has_conflicting_blocks,
                }
            )

    cell_diff_columns = [
        "row_index",
        "question_id",
        "species",
        "species_group",
        "original_col_index",
        "original_col_letter",
        "model_column",
        "model_slot_id",
        "raw_answer_sha256",
        "post_think_sha256",
        "cleaned_answer",
        "final_answer",
        "unparseable_reason",
        "stored_label",
        "stored_label_disagrees",
        "regex_correct",
        "literal_correct",
        "entity_correct",
        "matched_snippet",
        "matched_alias",
        "multi_answer_mode",
        "diff_category",
        "diff_reason",
        "needs_adjudication",
    ]
    audit_columns = [
        "row_index",
        "question_id",
        "original_col_index",
        "original_col_letter",
        "model_column",
        "model_slot_id",
        "raw_answer_sha256",
        "post_think_sha256",
        "cleaned_answer",
        "final_answer",
        "unparseable_reason",
        "has_conflicting_blocks",
    ]
    cell_diff_df = pd.DataFrame(diff_rows, columns=cell_diff_columns)
    counts_df = pd.DataFrame(
        [{"diff_category": cat, "count": int(category_counter.get(cat, 0))} for cat in DIFF_CATEGORIES]
    )
    audit_df = pd.DataFrame(audit_rows, columns=audit_columns)
    return cell_diff_df, counts_df, audit_df


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _has_unclosed_think_tag(text: str) -> bool:
    openings = list(re.finditer(r"(?is)<\s*think\b[^>]*>", text))
    if not openings:
        return False
    closings = list(re.finditer(r"(?is)<\s*/\s*think\s*>", text))
    return not closings or openings[-1].start() > closings[-1].start()


def _detect_conflicting_blocks(post_think_text: str) -> bool:
    tag_blocks = [
        re.sub(r"\s+", " ", m.group(1)).strip().lower()
        for m in re.finditer(
            r"(?is)<\s*(?:answer|response)\b[^>]*>(.*?)<\s*/\s*(?:answer|response)\s*>",
            post_think_text,
        )
        if m.group(1).strip()
    ]
    if len(set(tag_blocks)) > 1:
        return True

    label_matches = list(re.finditer(r"(?is)(?:Gene\s*Names?|Genes?|基因名)\s*[:：]\s*", post_think_text))
    if len(label_matches) > 1:
        values = set()
        for idx, match in enumerate(label_matches):
            end = label_matches[idx + 1].start() if idx + 1 < len(label_matches) else len(post_think_text)
            segment = post_think_text[match.end() : end]
            segment = _EXPLANATION_SPLIT_RE.split(segment, maxsplit=1)[0]
            first_line = segment.strip().splitlines()[0].strip().strip('"\'{}[]`') if segment.strip() else ""
            if first_line:
                values.add(re.sub(r"\s+", " ", first_line).lower())
        if len(values) > 1:
            return True
    return False


def _extract_final_answer(post_think_text: str) -> str:
    if not post_think_text.strip():
        return ""
    text = extract_tag_block(post_think_text)
    text = re.split(
        r"(?is)<\s*(?:citation\s+sources?|reference\s+(?:documentation|list|citations|sources)|citation\s+index)\b[^>]*>",
        text,
        maxsplit=1,
    )[0]
    text = strip_wrappers(text)
    answer_lines = list(_ANSWER_LINE_RE.finditer(text))
    if answer_lines:
        text = text[answer_lines[-1].end() :].strip()
    parsed = parse_gene_json(text)
    if parsed:
        text = parsed
    else:
        has_gene_label = bool(_GENE_LABEL_RE.search(text))
        labelled = extract_label(text)
        if has_gene_label:
            text = labelled
        elif _EXPLANATION_LEADING_RE.match(text):
            text = ""
        else:
            stripped_explanation = _EXPLANATION_SPLIT_RE.split(text, maxsplit=1)[0].strip()
            text = last_gene_like_line(stripped_explanation) if stripped_explanation else ""
    text = re.sub(r"(?is)<[^>]+>", "", text)
    if _EXPLANATION_LEADING_RE.match(text):
        return ""
    text = re.sub(r"(?is)\s+(?:Reference|Reason|Explanation|Note|分析|理由)\s*[:：].*$", "", text).strip()
    text = re.sub(r"\s+", " ", text).strip().strip('"\'{}[]`')
    return text


def parse_gene_answer(value: Any) -> ParsedGeneAnswer:
    raw_text = "" if value is None else str(value)
    raw_sha = _sha256_text(raw_text)
    decoded = decode_tokens(value)
    unclosed_think = _has_unclosed_think_tag(decoded)
    post_think = strip_think(decoded)
    post_think_sha = _sha256_text(post_think)
    cleaned = clean_gene_answer(value)
    final_answer = _extract_final_answer(post_think)
    has_conflicts = _detect_conflicting_blocks(post_think)

    if not decoded.strip():
        reason = "empty_raw"
    elif not post_think.strip():
        reason = "unclosed_think_tag" if unclosed_think else "empty_after_strip_think"
    elif not final_answer.strip():
        reason = "empty_after_clean"
    else:
        reason = ""

    return ParsedGeneAnswer(
        raw_text=raw_text,
        raw_answer_sha256=raw_sha,
        post_think_text=post_think,
        post_think_sha256=post_think_sha,
        cleaned_answer=cleaned,
        final_answer=final_answer,
        unparseable_reason=reason,
        has_conflicting_blocks=has_conflicts,
    )


def clean_gene_answer(value: Any) -> str:
    text = decode_tokens(value)
    text = strip_think(text)
    if not text.strip():
        return ""
    text = extract_tag_block(text)
    text = re.split(
        r"(?is)<\s*(?:citation\s+sources?|reference\s+(?:documentation|list|citations|sources)|citation\s+index)\b[^>]*>",
        text,
        maxsplit=1,
    )[0]
    text = strip_wrappers(text)
    parsed = parse_gene_json(text)
    if parsed:
        text = parsed
    else:
        labelled = extract_label(text)
        text = labelled if labelled else last_gene_like_line(text)
    text = re.sub(r"(?is)<[^>]+>", "", text)
    text = re.sub(r"(?is)\s+(?:Reference|Reason|Explanation|Note|分析|理由)\s*[:：].*$", "", text).strip()
    text = re.sub(r"\s+", " ", text).strip().strip('"\'{}[]`')
    return text


def read_table(path: Path, sheet: str | int | None = None):
    ensure_dependencies()
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, engine="openpyxl").fillna("")
    if suffix == ".csv":
        return pd.read_csv(path).fillna("")
    raise ValueError(f"Unsupported input extension: {path.suffix}")


def split_gold(answer: Any) -> list[str]:
    parts = re.split(r"\|", "" if answer is None else str(answer))
    return [p.strip() for p in parts if p and p.strip()]


def normalize_species(value: Any) -> str:
    text = str(value).strip()
    lookup = {x.lower(): x for x in MAIN_SPECIES}
    return lookup.get(text.lower(), text)


def species_group(value: Any, main_species: list[str]) -> str:
    species = normalize_species(value)
    lookup = {x.lower(): x for x in main_species}
    return lookup.get(species.lower(), "Mix")


def species_prefixes(species: Any) -> list[str]:
    sp = normalize_species(species)
    if sp == "Arabidopsis thaliana":
        return ["AT"]
    if sp == "Oryza sativa":
        return ["Os"]
    if sp == "Triticum Aestivum":
        return ["Ta"]
    if sp == "Zea mays":
        return ["Zm"]
    return []


def candidate_aliases(gene: str, species: Any) -> list[str]:
    gene = gene.strip()
    if not gene:
        return []
    out = {gene}
    for prefix in species_prefixes(species):
        out.add(re.sub(rf"^{prefix}", "", gene, flags=re.I))
        out.add(gene if re.match(rf"^{prefix}", gene, flags=re.I) else prefix + gene)
    return sorted((x for x in out if x), key=lambda s: (-len(s), s.lower(), s))


def _compile_entity_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias.strip())
    return re.compile(
        rf"(?<![A-Za-z0-9_])(?<![A-Za-z0-9][.-]){escaped}(?![A-Za-z0-9_])(?![.-][A-Za-z0-9])",
        flags=re.I,
    )


def entity_pattern_search(alias: str, text: str) -> re.Match[str] | None:
    if not alias or not alias.strip() or not str(text).strip():
        return None
    return _compile_entity_pattern(alias).search(str(text))


def _is_negated_occurrence(text: str, start: int) -> bool:
    window = text[max(0, start - 40) : start]
    clause = re.split(r"[,;.:|\n]", window)[-1]
    return bool(_NEGATION_PREFIX_RE.search(clause))


def _is_gene_like_token(token: str) -> bool:
    cleaned = token.strip(".-_")
    if len(cleaned) < 2:
        return False
    lowered = cleaned.lower()
    if lowered in _SPECIES_WORDS or cleaned.upper() in _NON_GENE_ACRONYMS or _CHR_TOKEN_RE.fullmatch(lowered):
        return False
    has_letter = any(ch.isascii() and ch.isalpha() for ch in cleaned)
    has_digit = any(ch.isascii() and ch.isdigit() for ch in cleaned)
    if has_letter and has_digit:
        return True
    if cleaned.isupper() and len(cleaned) >= 2:
        return True
    if re.match(r"^(?:Os|Zm|Ta|At|Gm)[A-Z]", cleaned):
        return True
    return False


def _gold_target_groups(gold_answer: Any, multi_answer_mode: str) -> list[list[str]]:
    decoded = decode_tokens(gold_answer).strip()
    if not decoded:
        return []
    if ";" in decoded:
        groups: list[list[str]] = []
        for raw_group in decoded.split(";"):
            aliases = split_gold(raw_group)
            if aliases:
                groups.append(aliases)
        return groups
    aliases = split_gold(decoded)
    if not aliases:
        return []
    if multi_answer_mode == "all":
        return [[alias] for alias in aliases]
    return [aliases]


def match_entity(
    gold_answer: Any,
    prediction: Any,
    species: Any,
    *,
    multi_answer_mode: str = "any",
) -> EntityMatchResult:
    if multi_answer_mode not in {"any", "all"}:
        raise ValueError(f"Unsupported multi_answer_mode: {multi_answer_mode!r}")
    pred = "" if prediction is None else str(prediction)
    groups = _gold_target_groups(gold_answer, multi_answer_mode)
    required_groups = len(groups)
    if not pred.strip() or required_groups == 0:
        return EntityMatchResult(
            matched=False,
            matched_snippet="",
            matched_alias="",
            negated_match=False,
            conflicting_candidates=False,
            matched_groups=0,
            required_groups=required_groups,
        )

    all_permitted_aliases: list[str] = []
    matched_snippets: list[str] = []
    matched_aliases: list[str] = []
    affirmative_spans: list[tuple[int, int]] = []
    matched_groups = 0
    saw_negated = False
    self_contradiction = False

    for group in groups:
        group_aliases: list[str] = []
        seen_lower: set[str] = set()
        for gene in group:
            for alias in candidate_aliases(gene, species):
                if alias.lower() not in seen_lower:
                    seen_lower.add(alias.lower())
                    group_aliases.append(alias)
        group_aliases.sort(key=lambda s: (-len(s), s.lower(), s))
        all_permitted_aliases.extend(group_aliases)

        group_affirmative_snippet = ""
        group_affirmative_alias = ""
        group_negated = False
        for alias in group_aliases:
            pattern = _compile_entity_pattern(alias)
            for match in pattern.finditer(pred):
                if _is_negated_occurrence(pred, match.start()):
                    group_negated = True
                    saw_negated = True
                else:
                    affirmative_spans.append((match.start(), match.end()))
                    if not group_affirmative_snippet:
                        group_affirmative_snippet = match.group(0)
                        group_affirmative_alias = alias
        if group_affirmative_snippet:
            matched_groups += 1
            matched_snippets.append(group_affirmative_snippet)
            matched_aliases.append(group_affirmative_alias)
            if group_negated:
                self_contradiction = True

    base_matched = (
        matched_groups == required_groups
        if multi_answer_mode == "all"
        else matched_groups >= 1
    )

    conflicting_candidates = self_contradiction
    if base_matched and not conflicting_candidates:
        permitted_lower = {a.lower() for a in all_permitted_aliases}
        for match in _GENE_TOKEN_RE.finditer(pred):
            if any(start <= match.start() and match.end() <= end for start, end in affirmative_spans):
                continue
            token = match.group(0).strip(".-_")
            if not _is_gene_like_token(token):
                continue
            if _is_negated_occurrence(pred, match.start()):
                continue
            if token.lower() not in permitted_lower:
                conflicting_candidates = True
                break

    final_matched = base_matched and not conflicting_candidates
    return EntityMatchResult(
        matched=final_matched,
        matched_snippet=" | ".join(matched_snippets),
        matched_alias=" | ".join(matched_aliases),
        negated_match=saw_negated and not base_matched,
        conflicting_candidates=conflicting_candidates,
        matched_groups=matched_groups,
        required_groups=required_groups,
    )


def pattern_match(pattern: str, text: str, mode: str) -> bool:
    if not pattern or not str(text).strip():
        return False
    if mode == "literal":
        return pattern.lower() in str(text).lower()
    if mode == "entity":
        return entity_pattern_search(pattern, str(text)) is not None
    if mode != "regex":
        raise ValueError(f"Unsupported match mode: {mode!r}")
    try:
        return bool(re.search(pattern, str(text), flags=re.I))
    except re.error:
        return bool(re.search(re.escape(pattern), str(text), flags=re.I))


def check_match(
    gold_answer: Any,
    prediction: Any,
    species: Any,
    mode: str = "regex",
    multi_answer_mode: str = "any",
) -> bool:
    if mode == "entity":
        return match_entity(
            gold_answer,
            prediction,
            species,
            multi_answer_mode=multi_answer_mode,
        ).matched
    pred = "" if prediction is None else str(prediction)
    if not pred.strip():
        return False
    for gene in split_gold(gold_answer):
        for candidate in candidate_aliases(gene, species):
            if pattern_match(candidate, pred, mode=mode):
                return True
    return False


def infer_model_columns(columns: list[str]) -> list[str]:
    answer_cols = [c for c in columns if c.endswith("__answer")]
    if answer_cols:
        return answer_cols
    return [
        c
        for c in columns
        if c not in CORE_COLUMNS
        and not c.endswith("__correct")
        and not c.endswith("_check")
        and not c.startswith("Unnamed:")
    ]


def summarize_accuracy(df, model_columns: list[str], species_col: str, main_species: list[str]):
    rows = []
    species_rows = []
    for model in model_columns:
        check_col = f"{model}__correct"
        total = len(df)
        correct = int(df[check_col].sum())
        rows.append({"model": model, "correct": correct, "total": total, "accuracy": correct / total if total else 0.0})
        for species, sub in df.groupby("species_group", dropna=False):
            t = len(sub)
            c = int(sub[check_col].sum())
            species_rows.append({"model": model, "species": species, "correct": c, "total": t, "accuracy": c / t if t else 0.0})
    by_model = pd.DataFrame(rows, columns=["model", "correct", "total", "accuracy"]).sort_values(
        "accuracy", ascending=False
    ).reset_index(drop=True)
    by_species_model = pd.DataFrame(species_rows, columns=["model", "species", "correct", "total", "accuracy"])
    order = main_species + ["Mix"]
    by_species_model["species"] = pd.Categorical(by_species_model["species"], categories=order, ordered=True)
    by_species_model = by_species_model.sort_values(["species", "model"]).reset_index(drop=True)
    by_species_model["species"] = by_species_model["species"].astype(str)
    by_species_rows = []
    for species, sub in df.groupby("species_group", dropna=False):
        total = len(sub) * len(model_columns)
        correct = int(sum(sub[f"{m}__correct"].sum() for m in model_columns))
        by_species_rows.append({"species": species, "correct": correct, "total": total, "accuracy": correct / total if total else 0.0})
    by_species = pd.DataFrame(by_species_rows, columns=["species", "correct", "total", "accuracy"])
    by_species["species"] = pd.Categorical(by_species["species"], categories=order, ordered=True)
    by_species = by_species.sort_values("species").reset_index(drop=True)
    by_species["species"] = by_species["species"].astype(str)
    overall_correct = int(sum(df[f"{m}__correct"].sum() for m in model_columns))
    overall_total = len(df) * len(model_columns)
    overall = pd.DataFrame(
        [{"correct": overall_correct, "total": overall_total, "accuracy": overall_correct / overall_total if overall_total else 0.0}]
    )
    return overall, by_model, by_species, by_species_model


def plot_accuracy(by_model, by_species_model, output_dir: Path) -> None:
    if by_model.empty:
        return
    plt.figure(figsize=(max(8, len(by_model) * 0.55), 5))
    by_model.set_index("model")["accuracy"].sort_values(ascending=False).plot(kind="bar")
    plt.ylabel("accuracy")
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_by_model.png", dpi=300)
    plt.close()

    if not by_species_model.empty:
        pivot = by_species_model.pivot(index="species", columns="model", values="accuracy")
        plt.figure(figsize=(max(10, len(pivot.columns) * 0.55), max(5, len(pivot.index) * 0.45)))
        plt.imshow(pivot.fillna(0).to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(label="accuracy")
        plt.yticks(range(len(pivot.index)), pivot.index)
        plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "accuracy_by_species_model_heatmap.png", dpi=300)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ID benchmark gene-name answers with species-aware alias matching.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .xlsx or .csv file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for output tables and plots.")
    parser.add_argument("--models", nargs="+", default=None, help="Model answer columns. Defaults to columns ending with __answer.")
    parser.add_argument("--answer-column", default="Answer", help="Gold pipe-separated answer column.")
    parser.add_argument("--species-column", default="Species", help="Species column.")
    parser.add_argument("--id-column", default="ID", help="Question ID column.")
    parser.add_argument("--sheet", default=None, help="Excel sheet name or index. Defaults to first sheet.")
    parser.add_argument("--main-species", default=",".join(MAIN_SPECIES), help="Comma-separated species kept separate; all others become Mix.")
    parser.add_argument(
        "--match-mode",
        choices=["regex", "literal", "entity"],
        default="regex",
        help="Gold alias matching mode. 'entity' writes isolated outputs under <output-dir>/entity_eval.",
    )
    parser.add_argument(
        "--multi-answer-mode",
        choices=["any", "all"],
        default="any",
        help="Multi-target gold matching policy used in entity mode.",
    )
    parser.add_argument(
        "--export-cell-diff",
        action="store_true",
        help="Also export cell-level diff tables under <output-dir>/entity_eval without changing legacy outputs.",
    )
    parser.add_argument("--empty-answer-fill", default="", help="Optional text used only in output for empty cleaned answers.")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG plots.")
    return parser.parse_args()


def _build_detail_dataframe(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    model_slots: Sequence[ModelSlot],
):
    slot_by_idx = {slot.col_index: slot.slot_id for slot in model_slots}
    seen: Counter[str] = Counter()
    col_names: list[str] = []
    for idx, header in enumerate(headers):
        if idx in slot_by_idx:
            name = slot_by_idx[idx]
        else:
            seen[header] += 1
            name = header if seen[header] == 1 else f"{header}__col{idx}_{excel_column_letter(idx)}"
        col_names.append(name)
    return pd.DataFrame(rows, columns=col_names)


def _export_entity_outputs(
    *,
    entity_dir: Path,
    cell_diff_df,
    counts_df,
    audit_df,
    detail_df,
    model_slots: Sequence[ModelSlot],
    species_column: str,
    main_species: list[str],
    empty_answer_fill: str,
    write_full_summary: bool,
    no_plots: bool,
) -> None:
    entity_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_tsv(cell_diff_df, entity_dir / "cell_diff.tsv")
    _atomic_write_tsv(counts_df, entity_dir / "cell_diff_category_counts.tsv")
    _atomic_write_tsv(audit_df, entity_dir / "answer_audit.tsv")
    if not write_full_summary:
        return

    entity_detail = detail_df.copy()
    entity_detail["species_group"] = [species_group(x, main_species) for x in entity_detail[species_column]]
    slot_ids = [slot.slot_id for slot in model_slots]
    cleaning_rows = []
    for slot in model_slots:
        sub = cell_diff_df.loc[cell_diff_df["original_col_index"] == slot.col_index].sort_values("row_index")
        finals = sub["final_answer"].tolist()
        if empty_answer_fill:
            finals_out = [x if str(x).strip() else empty_answer_fill for x in finals]
        else:
            finals_out = finals
        entity_detail[f"{slot.slot_id}__clean"] = finals_out
        entity_detail[f"{slot.slot_id}__correct"] = sub["entity_correct"].tolist()
        cleaning_rows.append(
            {
                "model": slot.slot_id,
                "model_column": slot.header,
                "original_col_index": slot.col_index,
                "original_col_letter": slot.col_letter,
                "total": len(finals),
                "empty_after_clean": int((sub["unparseable_reason"] != "").sum()),
                "needs_adjudication": int(sub["needs_adjudication"].sum()),
            }
        )

    overall, by_model, by_species, by_species_model = summarize_accuracy(
        entity_detail, model_columns=slot_ids, species_col=species_column, main_species=main_species
    )
    _atomic_write_tsv(entity_detail, entity_dir / "entity_evaluation_detail.tsv")
    entity_detail.to_excel(entity_dir / "entity_evaluation_detail.xlsx", index=False)
    with pd.ExcelWriter(entity_dir / "entity_accuracy_summary.xlsx", engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="overall", index=False)
        by_model.to_excel(writer, sheet_name="by_model", index=False)
        by_species.to_excel(writer, sheet_name="by_species", index=False)
        by_species_model.to_excel(writer, sheet_name="by_species_model", index=False)
        counts_df.to_excel(writer, sheet_name="diff_categories", index=False)
        pd.DataFrame(cleaning_rows).to_excel(writer, sheet_name="cleaning", index=False)
    if not no_plots:
        plot_accuracy(by_model, by_species_model, entity_dir)


def main() -> None:
    args = parse_args()
    ensure_dependencies()
    sheet: str | int | None = args.sheet
    if isinstance(sheet, str) and sheet.isdigit():
        sheet = int(sheet)
    headers, rows = read_raw_table(args.input, sheet=sheet)
    base_indices, model_slots = resolve_model_slots(
        headers,
        requested_models=args.models,
        id_column=args.id_column,
        species_column=args.species_column,
        answer_column=args.answer_column,
    )
    main_species = [x.strip() for x in args.main_species.split(",") if x.strip()]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_base = _build_detail_dataframe(headers, rows, model_slots)

    if args.match_mode == "entity":
        cell_diff_df, counts_df, audit_df = evaluate_cells(
            rows,
            base_indices=base_indices,
            id_column=args.id_column,
            species_column=args.species_column,
            answer_column=args.answer_column,
            model_slots=model_slots,
            main_species=main_species,
            multi_answer_mode=args.multi_answer_mode,
        )
        entity_dir = output_dir / "entity_eval"
        _export_entity_outputs(
            entity_dir=entity_dir,
            cell_diff_df=cell_diff_df,
            counts_df=counts_df,
            audit_df=audit_df,
            detail_df=detail_base,
            model_slots=model_slots,
            species_column=args.species_column,
            main_species=main_species,
            empty_answer_fill=args.empty_answer_fill,
            write_full_summary=True,
            no_plots=args.no_plots,
        )
        print(f"Done. Evaluated {len(model_slots)} model columns and {len(rows)} rows in entity mode.")
        print(f"Results written to: {entity_dir}")
        return

    if len(set(headers)) == len(headers):
        detail = read_table(args.input, sheet=sheet).copy()
    else:
        detail = detail_base.copy()
    detail["species_group"] = [species_group(x, main_species) for x in detail[args.species_column]]
    model_columns = [slot.slot_id for slot in model_slots]
    cleaning_rows = []
    for model in model_columns:
        cleaned_col = f"{model}__clean"
        check_col = f"{model}__correct"
        cleaned = [clean_gene_answer(x) for x in detail[model]]
        if args.empty_answer_fill:
            cleaned_out = [x if x.strip() else args.empty_answer_fill for x in cleaned]
        else:
            cleaned_out = cleaned
        detail[cleaned_col] = cleaned_out
        detail[check_col] = [
            check_match(gold, pred, species, mode=args.match_mode)
            for gold, pred, species in zip(detail[args.answer_column], cleaned, detail[args.species_column])
        ]
        cleaning_rows.append(
            {
                "model": model,
                "total": len(cleaned),
                "empty_after_clean": sum(not x.strip() for x in cleaned),
                "changed_by_cleaning": sum(str(a).strip() != b.strip() for a, b in zip(detail[model], cleaned)),
            }
        )

    overall, by_model, by_species, by_species_model = summarize_accuracy(
        detail, model_columns=model_columns, species_col=args.species_column, main_species=main_species
    )
    detail.to_excel(output_dir / "id_evaluation_detail.xlsx", index=False)
    detail.to_csv(output_dir / "id_evaluation_detail.csv", index=False)
    pd.DataFrame(cleaning_rows).to_csv(output_dir / "answer_cleaning_summary.csv", index=False)
    overall.to_excel(output_dir / "accuracy_overall.xlsx", index=False)
    by_model.to_excel(output_dir / "accuracy_by_model.xlsx", index=False)
    by_species.to_excel(output_dir / "accuracy_by_species.xlsx", index=False)
    by_species_model.to_excel(output_dir / "accuracy_by_species_model.xlsx", index=False)
    with pd.ExcelWriter(output_dir / "id_accuracy_summary.xlsx", engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="overall", index=False)
        by_model.to_excel(writer, sheet_name="by_model", index=False)
        by_species.to_excel(writer, sheet_name="by_species", index=False)
        by_species_model.to_excel(writer, sheet_name="by_species_model", index=False)
        pd.DataFrame(cleaning_rows).to_excel(writer, sheet_name="cleaning", index=False)
    if not args.no_plots:
        plot_accuracy(by_model, by_species_model, output_dir)

    if args.export_cell_diff:
        cell_diff_df, counts_df, audit_df = evaluate_cells(
            rows,
            base_indices=base_indices,
            id_column=args.id_column,
            species_column=args.species_column,
            answer_column=args.answer_column,
            model_slots=model_slots,
            main_species=main_species,
            multi_answer_mode=args.multi_answer_mode,
        )
        _export_entity_outputs(
            entity_dir=output_dir / "entity_eval",
            cell_diff_df=cell_diff_df,
            counts_df=counts_df,
            audit_df=audit_df,
            detail_df=detail_base,
            model_slots=model_slots,
            species_column=args.species_column,
            main_species=main_species,
            empty_answer_fill=args.empty_answer_fill,
            write_full_summary=False,
            no_plots=True,
        )

    print(f"Done. Evaluated {len(model_columns)} model columns and {len(detail)} rows.")
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
