"""Unified GeneTuring scoring rule, boundary, conflict diff, and SF21 compatibility tests."""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

from scripts import audit_common
from scripts import geneturing_rules


ROOT = Path(__file__).resolve().parents[1]
SF21_NOTEBOOK = ROOT / "Supplementary Fig. 21" / "supplementary_fig. 21.ipynb"


def _make_item(
    *,
    question_id: str = "Q1",
    task_type: str,
    gold_answer: str | list[str] | None,
    raw_answer: str | None,
    species: str = "Homo sapiens",
    model: str = "TestModel",
    config_id: str = "cfg-1",
    display_answer: str | None = None,
    historical_score: float | str | None = None,
    source_status: str | None = None,
    access_manifest_valid: bool = True,
    verification_mode: str = "fresh",
    numeric_tolerance: float | None = None,
    aliases: tuple[str, ...] = (),
) -> geneturing_rules.GeneTuringItemInput:
    return geneturing_rules.GeneTuringItemInput(
        question_id=question_id,
        task_type=task_type,
        species=species,
        model=model,
        config_id=config_id,
        gold_answer=gold_answer,
        raw_answer=raw_answer,
        display_answer=display_answer,
        historical_score=historical_score,
        source_status=source_status,
        access_manifest_valid=access_manifest_valid,
        verification_mode=verification_mode,
        numeric_tolerance=numeric_tolerance,
        aliases=aliases,
    )


@pytest.mark.parametrize(
    "task",
    [
        "Gene location",
        "SNP location",
        "Human genome DNA aligment",
        "Human genome DNA alignment",
    ],
)
def test_chr1_does_not_match_chr11(task: str) -> None:
    wrong_11 = geneturing_rules.evaluate_item(
        _make_item(task_type=task, gold_answer="chr1", raw_answer="Final Answer: chr11")
    )
    assert wrong_11.new_score == 0.0
    assert wrong_11.status == "measured_zero"

    wrong_15 = geneturing_rules.evaluate_item(
        _make_item(task_type=task, gold_answer="chr1", raw_answer="Final Answer: chromosome 15")
    )
    assert wrong_15.new_score == 0.0
    assert wrong_15.status == "measured_zero"

    wrong_reverse = geneturing_rules.evaluate_item(
        _make_item(task_type=task, gold_answer="chr11", raw_answer="Final Answer: chr1")
    )
    assert wrong_reverse.new_score == 0.0
    assert wrong_reverse.status == "measured_zero"

    conflicting_both = geneturing_rules.evaluate_item(
        _make_item(task_type=task, gold_answer="chr1", raw_answer="Final Answer: chr1 or chr11")
    )
    assert conflicting_both.new_score == 0.0
    assert conflicting_both.status == "measured_zero"

    exact_match = geneturing_rules.evaluate_item(
        _make_item(
            task_type=task,
            gold_answer="chr1",
            raw_answer="Final Answer: Chromosome 1 (not chr11)",
        )
    )
    assert exact_match.new_score == 1.0
    assert exact_match.status == "measured"


def test_bare_numeric_one_without_raw_answer_is_unverified_and_never_matches_chr1() -> None:
    bare_display_only = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene location",
            gold_answer="chr1",
            raw_answer=None,
            display_answer="1",
            historical_score=1.0,
        )
    )
    assert bare_display_only.status == "unverified"
    assert "ambiguous" in bare_display_only.reason
    assert bare_display_only.new_score is None
    assert bare_display_only.scorable is False

    bare_raw = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Human genome DNA aligment",
            gold_answer="chr1",
            raw_answer="1",
        )
    )
    assert bare_raw.new_score == 0.0
    assert bare_raw.status == "measured_zero"


def test_all_eight_task_types_and_boundary_rules() -> None:
    # 1. Gene alias with species prefixes and symbol boundary check
    alias_rice_ok = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            species="Oryza sativa",
            gold_answer="OsNAC1",
            raw_answer="Final Answer: NAC1",
        )
    )
    assert alias_rice_ok.new_score == 1.0

    alias_boundary_fail = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            species="Homo sapiens",
            gold_answer="TP53",
            raw_answer="Final Answer: TP53BP1",
        )
    )
    assert alias_boundary_fail.new_score == 0.0

    # 2. Gene name conversion with ID boundaries
    conv_ok = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene name conversion",
            gold_answer="ENSG00000141510.18",
            raw_answer="Final Answer: ENSG00000141510",
        )
    )
    assert conv_ok.new_score == 1.0

    conv_boundary_fail = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene name conversion",
            gold_answer="ENSG00000141510",
            raw_answer="Final Answer: ENSG000001415101",
        )
    )
    assert conv_boundary_fail.new_score == 0.0

    # 3. Gene location cytoband precision
    loc_band_ok = geneturing_rules.evaluate_item(
        _make_item(task_type="Gene location", gold_answer="chr17p13.1", raw_answer="chr17p13.1")
    )
    loc_band_fail = geneturing_rules.evaluate_item(
        _make_item(task_type="Gene location", gold_answer="chr17p13.1", raw_answer="chr17p13.2")
    )
    assert loc_band_ok.new_score == 1.0
    assert loc_band_fail.new_score == 0.0

    # 4. SNP location numeric coordinate tolerance
    snp_tol_ok = geneturing_rules.evaluate_item(
        _make_item(
            task_type="SNP location",
            gold_answer="chr1:100000",
            raw_answer="chr1:100050",
            numeric_tolerance=100.0,
        )
    )
    snp_tol_fail = geneturing_rules.evaluate_item(
        _make_item(
            task_type="SNP location",
            gold_answer="chr1:100000",
            raw_answer="chr1:100500",
            numeric_tolerance=100.0,
        )
    )
    assert snp_tol_ok.new_score == 1.0
    assert snp_tol_fail.new_score == 0.0

    # 5. Gene SNP association strict set matching
    assoc_ok = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene SNP association",
            gold_answer="BRCA1; BRCA2",
            raw_answer="BRCA1 and BRCA2",
        )
    )
    assoc_incomplete = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene SNP association",
            gold_answer="BRCA1; BRCA2",
            raw_answer="BRCA1",
        )
    )
    assoc_extra_gene = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene SNP association",
            gold_answer="APOE",
            raw_answer="APOE, TP53",
        )
    )
    assert assoc_ok.new_score == 1.0
    assert assoc_incomplete.new_score == 0.0
    assert assoc_extra_gene.new_score == 0.0

    # 6. Protein-coding genes boolean evaluation
    pc_yes = geneturing_rules.evaluate_item(
        _make_item(task_type="Protein-coding genes", gold_answer="TRUE", raw_answer="Yes, protein-coding")
    )
    pc_no = geneturing_rules.evaluate_item(
        _make_item(task_type="Protein-coding genes", gold_answer="TRUE", raw_answer="No, non-coding")
    )
    pc_contra = geneturing_rules.evaluate_item(
        _make_item(task_type="Protein-coding genes", gold_answer="TRUE", raw_answer="Yes and no")
    )
    assert pc_yes.new_score == 1.0
    assert pc_no.new_score == 0.0
    assert pc_contra.new_score == 0.0

    # 7. Human genome DNA aligment (and alignment spelling alias)
    assert geneturing_rules.normalize_task_name("Human genome DNA alignment") == "Human genome DNA aligment"
    hg_ok = geneturing_rules.evaluate_item(
        _make_item(task_type="Human genome DNA alignment", gold_answer="chr2", raw_answer="chr2")
    )
    hg_fail = geneturing_rules.evaluate_item(
        _make_item(task_type="Human genome DNA aligment", gold_answer="chr2", raw_answer="chr20")
    )
    assert hg_ok.new_score == 1.0 and hg_ok.task == "Human genome DNA aligment"
    assert hg_fail.new_score == 0.0

    # 8. Multi-species DNA aligment (species synonyms + word boundary + conflict rejection)
    assert geneturing_rules.normalize_task_name("Multi-species DNA alignment") == "Multi-species DNA aligment"
    ms_ok = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Multi-species DNA alignment",
            gold_answer="Rattus norvegicus",
            raw_answer="Final Answer: rat",
        )
    )
    ms_substr_fail = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Multi-species DNA aligment",
            gold_answer="rat",
            raw_answer="separate",
        )
    )
    ms_conflict_fail = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Multi-species DNA aligment",
            gold_answer="mouse",
            raw_answer="mouse or rat",
        )
    )
    assert ms_ok.new_score == 1.0 and ms_ok.task == "Multi-species DNA aligment"
    assert ms_substr_fail.new_score == 0.0
    assert ms_conflict_fail.new_score == 0.0


def test_conflicting_historical_scores_export_diff_table(tmp_path: Path) -> None:
    raw = "Final Answer: chr1"
    items = [
        _make_item(
            question_id="Q_CONFLICT",
            task_type="Gene location",
            model="ModelA",
            config_id="cfg-shared",
            gold_answer="chr1",
            raw_answer=raw,
            historical_score=1.0,
            verification_mode="historical",
        ),
        _make_item(
            question_id="Q_CONFLICT",
            task_type="Gene location",
            model="ModelA",
            config_id="cfg-shared",
            gold_answer="chr1",
            raw_answer=raw,
            historical_score=0.0,
            verification_mode="historical",
        ),
    ]
    res = geneturing_rules.evaluate_and_export(
        items, output_dir=tmp_path / "rules_out", mode="historical_audit"
    )
    conflicts = res["conflicts"]
    assert len(conflicts) == 1
    assert conflicts[0].question_id == "Q_CONFLICT"
    assert conflicts[0].config_id == "cfg-shared"
    assert conflicts[0].raw_answer_sha256 == audit_common.sha256_bytes(raw.encode("utf-8"))
    assert conflicts[0].historical_scores == "0|1"
    assert conflicts[0].new_scores == "1"
    assert res["outputs"]["historical_conflicts"].is_file()
    conflict_text = res["outputs"]["historical_conflicts"].read_text(encoding="utf-8")
    assert "Q_CONFLICT" in conflict_text
    assert "0|1" in conflict_text


def test_non_scorable_statuses_and_missing_raw_answer_preservation() -> None:
    missing_raw = geneturing_rules.evaluate_item(
        _make_item(task_type="Gene alias", gold_answer="TP53", raw_answer=None)
    )
    missing_with_history = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            gold_answer="TP53",
            raw_answer=None,
            historical_score=1.0,
            display_answer="TP53",
        )
    )
    refusal = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            gold_answer="TP53",
            raw_answer="I cannot determine the official gene symbol from this prompt.",
        )
    )
    truncated = geneturing_rules.evaluate_item(
        _make_item(task_type="Gene alias", gold_answer="TP53", raw_answer="TP53 [truncated]")
    )
    unadjudicated = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            gold_answer="TP53",
            raw_answer="TP53",
            source_status="unadjudicated",
        )
    )
    unverified_external = geneturing_rules.evaluate_item(
        _make_item(
            task_type="Gene alias",
            model="ExternalBaseline",
            gold_answer="TP53",
            raw_answer="TP53",
            access_manifest_valid=False,
            verification_mode="historical",
        )
    )

    for item in (
        missing_raw,
        missing_with_history,
        refusal,
        truncated,
        unadjudicated,
        unverified_external,
    ):
        assert item.new_score is None
        assert item.scorable is False

    assert missing_raw.status == "not_measured"
    assert missing_with_history.status == "unverified"
    assert refusal.status == "not_measured" and refusal.reason == "refusal"
    assert truncated.status == "truncated"
    assert unadjudicated.status == "unadjudicated"
    assert unverified_external.status == "unverified"


def test_per_task_summary_schema_directly_consumable_by_sf21(
    tmp_path: Path, monkeypatch
) -> None:
    items = [
        _make_item(
            question_id="Q1",
            task_type="Gene alias",
            model="ModelX",
            gold_answer="TP53",
            raw_answer="TP53",
        ),
        _make_item(
            question_id="Q2",
            task_type="Gene location",
            model="ModelX",
            gold_answer="chr1",
            raw_answer="chr11",
        ),
        _make_item(
            question_id="Q3",
            task_type="SNP location",
            model="ModelX",
            gold_answer="chr2",
            raw_answer=None,
        ),
        _make_item(
            question_id="Q4",
            task_type="Protein-coding genes",
            model="ModelX",
            gold_answer="TRUE",
            raw_answer="TRUE",
            access_manifest_valid=False,
            verification_mode="historical",
        ),
    ]
    res = geneturing_rules.evaluate_and_export(items, output_dir=tmp_path / "sf21_compat")
    summary_tsv = res["outputs"]["per_task_summary"]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHYTOMNI_SAVE", "0")
    nb = nbformat.read(SF21_NOTEBOOK, as_version=4)
    ns: dict = {}
    for cell in nb.cells[:-1]:
        if cell.cell_type == "code":
            exec(compile(cell.source, str(SF21_NOTEBOOK), "exec"), ns)

    df = ns["load_geneturing_scores"](summary_tsv)
    data, status_matrix, annot = ns["build_geneturing_matrices"](df)
    coverage = ns["summarize_measured_coverage"](data, status_matrix)

    assert list(annot.loc["ModelX"]) == ["1.00", "0.00", "NA", "NA"]
    assert coverage["total_cells"] == 4
    assert coverage["measured_count"] == 2
    assert coverage["measured_zero_count"] == 1
    assert coverage["not_measured_count"] == 2
    assert coverage["measured_mean"] == pytest.approx(0.5)
