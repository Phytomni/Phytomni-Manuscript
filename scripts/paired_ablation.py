#!/usr/bin/env python3
"""Unified C5 research audit and paired-ablation CLI entry point.

Stdlib-only (plus local ``scripts.*`` modules) so both ``import`` and
``--help`` execute cleanly under ``python3 -S``. Accepts ONLY the five C5
contract arguments (``--manifest``, ``--deliveries``, ``--evidence``,
``--judgments``, ``--output-dir``) and explicitly rejects legacy single-file
``ablation_manifest`` inputs and legacy ambiguous field names.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_report

SCHEMA_VERSION = c5_report.SCHEMA_VERSION
RULE_VERSION = "c5-paired-ablation-v2"
OUTPUT_TOPIC = c5_report.OUTPUT_TOPIC

MAIN_SPECIES = c5_report.MAIN_SPECIES
SPECIES_GROUPS = c5_report.SPECIES_GROUPS
_RERANK_ORDER = c5_report._RERANK_ORDER

DEFAULT_BOOTSTRAP_SEED = c5_report.DEFAULT_BOOTSTRAP_SEED
DEFAULT_BOOTSTRAP_REPS = c5_report.DEFAULT_BOOTSTRAP_REPS
OUTPUT_FILES = c5_report.OUTPUT_FILES

ReportError = c5_report.ReportError
CohortSummary = c5_report.CohortSummary
CellStatus = c5_report.CellStatus
BaselineSelection = c5_report.BaselineSelection
RoutingReport = c5_report.RoutingReport
Report = c5_report.Report
ExportReceipt = c5_report.ExportReceipt

normalize_species_group = c5_report.normalize_species_group
paired_bootstrap_ci = c5_report.paired_bootstrap_ci
summarize_cohort = c5_report.summarize_cohort
evaluate_blind_routing = c5_report.evaluate_blind_routing
select_best_baseline = c5_report.select_best_baseline
validate_plan_input = c5_report.validate_plan_input
build_report = c5_report.build_report
export_report = c5_report.export_report
verify_published_outputs = c5_report.verify_published_outputs
run_pipeline = c5_report.run_pipeline


def _non_empty_path(raw: str) -> Path:
    """Reject empty or whitespace-only CLI path arguments before Path('')."""
    if not isinstance(raw, str) or not raw.strip():
        raise argparse.ArgumentTypeError(
            "path argument must be non-empty"
        ) from None
    return Path(raw)


def build_parser() -> argparse.ArgumentParser:
    """Build the strict 5-argument C5 CLI parser."""
    parser = argparse.ArgumentParser(
        prog="paired_ablation.py",
        description=(
            "Run C5 offline research verification, cohort denominator "
            "accounting, strict paired attribution, and atomic 6-file "
            "publication with an externalized analysis lock."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=_non_empty_path,
        required=True,
        help="Path to the frozen C5 research manifest JSON file.",
    )
    parser.add_argument(
        "--deliveries",
        type=_non_empty_path,
        required=True,
        help=(
            "Path to the two-party delivery registry and explicit revision "
            "selection JSON file."
        ),
    )
    parser.add_argument(
        "--evidence",
        type=_non_empty_path,
        required=True,
        help=(
            "Path to the independent evidence, cell facts, and material "
            "digests JSON file."
        ),
    )
    parser.add_argument(
        "--judgments",
        type=_non_empty_path,
        required=True,
        help=(
            "Path to the Manuscript-private judgments and blind label-custody "
            "JSON file."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=_non_empty_path,
        required=True,
        help=(
            "Fresh or empty isolated output directory for atomic 6-file "
            "publication."
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments strictly limited to the five C5 contract flags."""
    parser = build_parser()
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the C5 offline audit pipeline and publish six files atomically."""
    args = parse_args(argv)
    receipt = run_pipeline(
        manifest_path=args.manifest,
        deliveries_path=args.deliveries,
        evidence_path=args.evidence,
        judgments_path=args.judgments,
        output_dir=args.output_dir,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "analysis_lock_sha256": receipt.analysis_lock_sha256,
        "report_digest": receipt.report_digest,
        "outputs": list(OUTPUT_FILES),
    }
    sys.stdout.write(
        audit_common.canonical_json_bytes(summary).decode("utf-8") + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main()) from None
