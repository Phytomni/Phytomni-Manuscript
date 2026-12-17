#!/usr/bin/env python3
"""Isolated GeneTuring scorer entrypoint reading frozen answers and external gold keys."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import geneturing_rules

if TYPE_CHECKING:
    import pandas as pd


SCHEMA_VERSION = 1
RULE_VERSION = "geneturing-score-v1"
OUTPUT_TOPIC = "geneturing-score"

OUTPUT_FILENAMES: dict[str, str] = {
    "item_scores": "item_scores.tsv",
    "per_task_summary": "per_task_summary.tsv",
    "historical_conflicts": "historical_conflicts.tsv",
    "provenance": "score_provenance.json",
}


@dataclass(frozen=True)
class GoldRecord:
    """One validated external gold answer-key record."""

    question_id: str
    gold_answer: str
    task_type: str | None = None
    species: str | None = None
    aliases: tuple[str, ...] = ()
    numeric_tolerance: float | None = None

    def __post_init__(self) -> None:
        qid = str(self.question_id).strip()
        if not qid:
            raise ValueError("GoldRecord.question_id must be non-empty.")
        gold = str(self.gold_answer).strip()
        if not gold:
            raise ValueError(f"GoldRecord.gold_answer must be non-empty for {qid!r}.")
        canon_task = (
            geneturing_rules.normalize_task_name(self.task_type)
            if self.task_type is not None and str(self.task_type).strip()
            else None
        )
        species = str(self.species).strip() if self.species is not None and str(self.species).strip() else None
        object.__setattr__(self, "question_id", qid)
        object.__setattr__(self, "gold_answer", gold)
        object.__setattr__(self, "task_type", canon_task)
        object.__setattr__(self, "species", species)


def _extract_gold_field(row: Mapping[str, Any]) -> str:
    for col in ("gold_answer", "gold", "standard_answer", "answer_key", "reference_answer", "expected_answer"):
        if col in row and str(row[col]).strip():
            return str(row[col]).strip()
    return ""


def load_external_gold_key(
    gold_path: Path,
    *,
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, GoldRecord]:
    """Validate an out-of-repo gold answer key and index strictly by unique question_id."""
    lexical = audit_common.validate_external_secret_path(
        Path(gold_path),
        repo_root=repo_root,
        must_exist=True,
    )
    suffix = lexical.suffix.lower()
    raw_rows: list[Mapping[str, Any]]
    if suffix in {".tsv", ".csv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with lexical.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delim)
            if reader.fieldnames is None or "question_id" not in reader.fieldnames:
                raise ValueError("External gold key must include a 'question_id' column.")
            raw_rows = list(reader)
    elif suffix == ".json":
        payload = json.loads(lexical.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON external gold key must be a list of objects.")
        raw_rows = payload
    else:
        raise ValueError(f"Unsupported external gold key format: {lexical.suffix}")

    if not raw_rows:
        raise ValueError("External gold key contains zero records.")

    gold_by_id: dict[str, GoldRecord] = {}
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Gold key row {idx} must be a mapping.")
        qid = str(row.get("question_id", "")).strip()
        if not qid:
            raise ValueError(f"Missing or empty question_id in gold key row {idx}.")
        if qid in gold_by_id:
            raise ValueError(f"Duplicate question_id in gold key: {qid!r}")
        gold_val = _extract_gold_field(row)
        if not gold_val:
            raise ValueError(f"Missing gold answer value for question_id {qid!r}.")
        aliases_raw = str(row.get("aliases", "") or "").strip()
        aliases = tuple(a.strip() for a in aliases_raw.split("|") if a.strip()) if aliases_raw else ()
        tol_raw = row.get("numeric_tolerance")
        tol = (
            float(tol_raw)
            if tol_raw is not None and str(tol_raw).strip() != ""
            else None
        )
        gold_by_id[qid] = GoldRecord(
            question_id=qid,
            gold_answer=gold_val,
            task_type=row.get("task_type") or row.get("task"),
            species=row.get("species"),
            aliases=aliases,
            numeric_tolerance=tol,
        )
    return gold_by_id


def load_frozen_answers(path: Path) -> list[dict[str, str]]:
    """Load frozen answer records while rejecting symlinks and missing question_id."""
    lexical = audit_common.lexical_absolute(Path(path))
    audit_common.reject_symlink_components(lexical)
    if not lexical.is_file():
        raise FileNotFoundError(f"Frozen answers file not found: {lexical}")

    suffix = lexical.suffix.lower()
    rows: list[dict[str, str]]
    if suffix in {".tsv", ".csv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with lexical.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delim)
            if reader.fieldnames is None or "question_id" not in reader.fieldnames:
                raise ValueError("Frozen answers table must include a 'question_id' column.")
            rows = [{str(k): str(v) for k, v in row.items()} for row in reader]
    elif suffix == ".json":
        payload = json.loads(lexical.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON frozen answers input must be a list of objects.")
        rows = []
        for idx, row in enumerate(payload):
            if not isinstance(row, Mapping):
                raise ValueError(f"Frozen answer row {idx} must be a mapping.")
            if "question_id" not in row:
                raise ValueError(f"Frozen answer row {idx} missing 'question_id'.")
            rows.append({str(k): str(v) for k, v in row.items()})
    else:
        raise ValueError(f"Unsupported frozen answers format: {lexical.suffix}")

    if not rows:
        raise ValueError("Frozen answers input contains zero records.")
    for idx, row in enumerate(rows):
        if not str(row.get("question_id", "")).strip():
            raise ValueError(f"Missing or empty question_id in frozen answer row {idx}.")
    return rows


def verify_access_manifest(
    manifest_path: Path | None,
) -> tuple[bool, str | None, str | None]:
    """Verify an access_manifest.json file and return (is_valid, manifest_sha256, source_version)."""
    if manifest_path is None:
        return False, None, None
    lexical = audit_common.lexical_absolute(Path(manifest_path))
    audit_common.reject_symlink_components(lexical)
    if not lexical.is_file():
        return False, None, None
    try:
        payload = json.loads(lexical.read_text(encoding="utf-8"))
    except Exception:
        return False, None, None
    if not isinstance(payload, Mapping):
        return False, None, None
    if payload.get("manifest_valid") is not True:
        return False, None, None
    stored_sha = str(payload.get("access_manifest_sha256", "")).strip()
    if not stored_sha:
        return False, None, None
    try:
        audit_common.validate_sha256_hex(stored_sha)
    except ValueError:
        return False, None, None

    required_body_keys = (
        "schema_version",
        "rule_version",
        "source_version",
        "manifest_valid",
        "whitelisted_question_fields",
        "forbidden_columns_blocked",
        "approved_source_views",
    )
    if not all(k in payload for k in required_body_keys):
        return False, None, None
    body = {k: payload[k] for k in required_body_keys}
    expected_sha = audit_common.canonical_json_digest(body)
    if expected_sha != stored_sha:
        return False, None, None
    source_version = str(payload.get("source_version", "")).strip()
    if not source_version:
        return False, None, None
    return True, stored_sha, source_version


def join_answers_and_gold(
    answer_rows: Sequence[Mapping[str, Any]],
    gold_by_id: Mapping[str, GoldRecord],
    *,
    manifest_valid: bool,
    manifest_sha256: str | None = None,
    manifest_source_version: str | None = None,
    run_mode: str = "fresh",
    default_numeric_tolerance: float | None = None,
    require_complete_gold: bool = True,
    allow_historical_conflicts: bool = False,
) -> list[geneturing_rules.GeneTuringItemInput]:
    """Join frozen answers with external gold key strictly on unique question_id."""
    if run_mode not in {"fresh", "historical"}:
        raise ValueError(f"Unsupported run_mode: {run_mode!r}")

    seen_answer_keys: Counter[tuple[str, str, str]] = Counter()
    answer_qids: set[str] = set()
    items: list[geneturing_rules.GeneTuringItemInput] = []

    for idx, row in enumerate(answer_rows):
        qid = str(row.get("question_id", "")).strip()
        if not qid:
            raise ValueError(f"Missing or empty question_id in answer row {idx}.")
        if qid not in gold_by_id:
            raise ValueError(f"Answer question_id {qid!r} is missing from external gold key.")
        answer_qids.add(qid)

        model = str(row.get("model", "")).strip() or "UnknownModel"
        config_id = str(row.get("config_id", "")).strip() or "default"
        key = (qid, model, config_id)
        seen_answer_keys[key] += 1
        if seen_answer_keys[key] > 1 and not allow_historical_conflicts:
            raise ValueError(
                f"Duplicate question_id {qid!r} for (model={model!r}, config_id={config_id!r})."
            )

        gold = gold_by_id[qid]
        raw_task = str(row.get("task_type") or row.get("task") or "").strip()
        if raw_task:
            norm_task = geneturing_rules.normalize_task_name(raw_task)
            if gold.task_type is not None and norm_task != gold.task_type:
                raise ValueError(
                    f"Task mismatch for question_id {qid!r}: answer={norm_task!r}, gold={gold.task_type!r}."
                )
        elif gold.task_type is not None:
            norm_task = gold.task_type
        else:
            raise ValueError(f"Missing task_type for question_id {qid!r}.")

        species = str(row.get("species", "")).strip() or gold.species or "Homo sapiens"

        row_manifest_sha = str(row.get("access_manifest_sha256", "")).strip()
        row_source_ver = str(row.get("source_version", "")).strip()
        row_manifest_ok = manifest_valid
        if row_manifest_ok and manifest_sha256 is not None and row_manifest_sha:
            if row_manifest_sha != manifest_sha256:
                row_manifest_ok = False
        if row_manifest_ok and manifest_source_version is not None and row_source_ver:
            if row_source_ver != manifest_source_version:
                row_manifest_ok = False

        raw_status = str(row.get("status", "")).strip()
        source_status = (
            raw_status
            if raw_status in audit_common.NON_SCORABLE_STATUSES
            else None
        )

        raw_answer = row.get("raw_answer")
        raw_answer_str = None if raw_answer is None else str(raw_answer)
        raw_sha = str(row.get("raw_answer_sha256", "")).strip() or None
        display_ans = str(row.get("display_answer") or row.get("answer_summary") or "").strip() or None
        final_ans = str(row.get("final_answer", "")).strip() or None
        hist_score = row.get("historical_score")

        tol = gold.numeric_tolerance if gold.numeric_tolerance is not None else default_numeric_tolerance

        items.append(
            geneturing_rules.GeneTuringItemInput(
                question_id=qid,
                task_type=norm_task,
                species=species,
                model=model,
                config_id=config_id,
                gold_answer=gold.gold_answer,
                raw_answer=raw_answer_str,
                raw_answer_sha256=raw_sha,
                final_answer=final_ans,
                display_answer=display_ans,
                historical_score=hist_score,
                source_status=source_status,
                access_manifest_valid=row_manifest_ok,
                verification_mode=run_mode,
                evidence_ref=str(row.get("evidence_ref", "")).strip(),
                numeric_tolerance=tol,
                aliases=gold.aliases,
            )
        )

    if require_complete_gold:
        missing_in_answers = sorted(set(gold_by_id.keys()) - answer_qids)
        if missing_in_answers:
            raise ValueError(
                f"Gold key contains question_id(s) missing from answers: {missing_in_answers}"
            )

    return items


def run_scoring_pipeline(
    *,
    answers_path: Path,
    gold_key_path: Path,
    output_dir: Path,
    access_manifest_path: Path | None = None,
    run_mode: str = "fresh",
    numeric_tolerance: float | None = 0.0,
    require_complete_gold: bool = True,
    allow_historical_conflicts: bool = False,
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Any]:
    """Score frozen GeneTuring answers against an external gold key in an isolated directory."""
    answers_lex = audit_common.lexical_absolute(Path(answers_path))
    gold_lex = audit_common.validate_external_secret_path(
        Path(gold_key_path),
        repo_root=repo_root,
        must_exist=True,
    )
    input_paths: list[Path] = [answers_lex, gold_lex]
    if access_manifest_path is not None:
        manifest_lex = audit_common.lexical_absolute(Path(access_manifest_path))
        audit_common.reject_symlink_components(manifest_lex)
        input_paths.append(manifest_lex)
    else:
        manifest_lex = None

    out_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
        repo_root=repo_root,
    )

    answer_rows = load_frozen_answers(answers_lex)
    gold_by_id = load_external_gold_key(gold_lex, repo_root=repo_root)
    manifest_valid, manifest_sha, manifest_source_ver = verify_access_manifest(manifest_lex)

    items = join_answers_and_gold(
        answer_rows,
        gold_by_id,
        manifest_valid=manifest_valid,
        manifest_sha256=manifest_sha,
        manifest_source_version=manifest_source_ver,
        run_mode=run_mode,
        default_numeric_tolerance=numeric_tolerance,
        require_complete_gold=require_complete_gold,
        allow_historical_conflicts=allow_historical_conflicts,
    )

    scored = [geneturing_rules.evaluate_item(item) for item in items]
    conflicts = geneturing_rules.detect_historical_conflicts(scored)
    summary_rows = geneturing_rules.summarize_per_task(scored)

    import pandas as pd

    item_path = out_dir / OUTPUT_FILENAMES["item_scores"]
    summary_path = out_dir / OUTPUT_FILENAMES["per_task_summary"]
    conflicts_path = out_dir / OUTPUT_FILENAMES["historical_conflicts"]
    provenance_path = out_dir / OUTPUT_FILENAMES["provenance"]

    item_sha = audit_common.write_tsv(
        pd.DataFrame([s.to_row() for s in scored], columns=list(geneturing_rules.ITEM_SCORE_COLUMNS)),
        item_path,
    )
    summary_sha = audit_common.write_tsv(
        pd.DataFrame(summary_rows, columns=list(geneturing_rules.PER_TASK_SUMMARY_COLUMNS)),
        summary_path,
    )
    conflicts_sha = audit_common.write_tsv(
        pd.DataFrame([c.to_row() for c in conflicts], columns=list(geneturing_rules.CONFLICT_COLUMNS)),
        conflicts_path,
    )

    source_sha256: dict[str, Path | str] = {
        "frozen_answers": answers_lex,
        "external_gold_key": gold_lex,
    }
    if manifest_lex is not None and manifest_lex.is_file():
        source_sha256["access_manifest"] = manifest_lex

    denominators = {
        "total_items": len(scored),
        "scorable_items": sum(1 for s in scored if s.scorable),
        "non_scorable_items": sum(1 for s in scored if not s.scorable),
        "verified_historical_items": sum(
            1 for s in scored if s.verification_tier == "verified_historical"
        ),
        "unverified_historical_items": sum(
            1 for s in scored if s.verification_tier == "unverified_historical"
        ),
        "fresh_isolated_items": sum(
            1 for s in scored if s.verification_tier == "fresh_isolated"
        ),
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
        mode=run_mode,
        source_sha256=source_sha256,
        outputs={
            "item_scores": item_sha,
            "per_task_summary": summary_sha,
            "historical_conflicts": conflicts_sha,
        },
        denominators=denominators,
        exclusions=exclusions,
        extra={
            "access_manifest_verified": manifest_valid,
            "rules_version": geneturing_rules.RULE_VERSION,
        },
    )

    return {
        "output_dir": out_dir,
        "scored_items": scored,
        "summary_rows": summary_rows,
        "conflicts": conflicts,
        "manifest_verified": manifest_valid,
        "outputs": {
            "item_scores": item_path,
            "per_task_summary": summary_path,
            "historical_conflicts": conflicts_path,
            "provenance": provenance_path,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score frozen GeneTuring answers against an out-of-repo external gold key."
    )
    parser.add_argument(
        "--answers",
        type=Path,
        required=True,
        help="Frozen answers TSV/CSV/JSON emitted by geneturing_answer.py or historical archive.",
    )
    parser.add_argument(
        "--gold-key",
        type=Path,
        required=True,
        help="External gold answer key path outside the repository.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (outside repo or under local_exports/geneturing-score/<run>).",
    )
    parser.add_argument(
        "--access-manifest",
        type=Path,
        default=None,
        help="Optional access_manifest.json verifying provenance of answer inputs.",
    )
    parser.add_argument(
        "--run-mode",
        default="fresh",
        choices=("fresh", "historical"),
        help="Whether inputs are fresh isolated answers or historical items.",
    )
    parser.add_argument(
        "--numeric-tolerance",
        type=float,
        default=0.0,
        help="Default numeric tolerance for coordinate/position tasks (default: 0.0).",
    )
    parser.add_argument(
        "--allow-partial-gold",
        action="store_true",
        help="Allow scoring a subset of gold question_ids without failing on unrequested gold rows.",
    )
    parser.add_argument(
        "--allow-historical-conflicts",
        action="store_true",
        help="Allow duplicate (question_id, model, config_id) rows to detect historical score conflicts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_scoring_pipeline(
        answers_path=args.answers,
        gold_key_path=args.gold_key,
        output_dir=args.output_dir,
        access_manifest_path=args.access_manifest,
        run_mode=args.run_mode,
        numeric_tolerance=args.numeric_tolerance,
        require_complete_gold=not args.allow_partial_gold,
        allow_historical_conflicts=args.allow_historical_conflicts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
