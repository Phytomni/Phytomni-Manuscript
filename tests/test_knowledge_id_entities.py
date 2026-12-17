"""Offline tests for Knowledge-ID entity boundary scoring and cell-level diffs."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import openpyxl
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL_ID_PATH = ROOT / "Knowledge&ReviewAgent Evaluation" / "evaluation_id.py"


def _load_eval_id():
    spec = importlib.util.spec_from_file_location("evaluation_id_mod", EVAL_ID_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_complete_gene_id_not_substring():
    mod = _load_eval_id()
    check = mod.check_match

    # Legacy modes keep historical behavior
    assert check("D18", "D180", "Oryza sativa", mode="regex") is True
    assert check("D18", "D180", "Oryza sativa", mode="literal") is True
    assert check("ABC.1", "ABCX1", "Oryza sativa", mode="regex") is True
    assert check("ABC.1", "ABCX1", "Oryza sativa", mode="literal") is False

    # Entity mode rejects substrings, suffixes, and regex metacharacter wildcards
    assert check("D18", "OsD18", "Oryza sativa", mode="entity") is True
    assert check("D18", "D18", "Oryza sativa", mode="entity") is True
    assert check("D18", "D180", "Oryza sativa", mode="entity") is False
    assert check("D18", "OsD180", "Oryza sativa", mode="entity") is False
    assert check("D18", "OsD18.2", "Oryza sativa", mode="entity") is False
    assert check("D18", "D18-like", "Oryza sativa", mode="entity") is False
    assert check("D18", "D18_1", "Oryza sativa", mode="entity") is False
    assert check("ABC.1", "ABCX1", "Oryza sativa", mode="entity") is False
    assert check("ABC.1", "ABC.10", "Oryza sativa", mode="entity") is False
    assert check("ABC.1", "ABC.1", "Oryza sativa", mode="entity") is True

    # Sentence punctuation and Chinese prose boundaries still match cleanly
    assert check("D18", "The gene is OsD18.", "Oryza sativa", mode="entity") is True
    assert check("D18", "基因OsD18调控株高", "Oryza sativa", mode="entity") is True

    # Matched snippet is recorded deterministically
    res = mod.match_entity("D18", "The candidate is OsD18.", "Oryza sativa")
    assert res.matched is True
    assert res.matched_snippet == "OsD18"
    assert res.matched_alias == "OsD18"


def test_multi_answer_any_and_all_modes():
    mod = _load_eval_id()
    assert mod.check_match("D18 | SD1", "OsD18", "Oryza sativa", mode="entity", multi_answer_mode="any") is True
    assert mod.check_match("D18 | SD1", "OsD18", "Oryza sativa", mode="entity", multi_answer_mode="all") is False
    assert mod.check_match("D18 | SD1", "OsD18 and OsSD1", "Oryza sativa", mode="entity", multi_answer_mode="all") is True

    gold_grouped = "D18 | GA3ox2; SD1 | GA20ox2"
    assert mod.check_match(gold_grouped, "OsD18, GA20ox2", "Oryza sativa", mode="entity", multi_answer_mode="all") is True
    assert mod.check_match(gold_grouped, "OsD18, GA3ox2", "Oryza sativa", mode="entity", multi_answer_mode="all") is False


def test_parse_gene_answer_stages_and_negation_or_conflict_detection():
    mod = _load_eval_id()

    raw = "<think>Maybe D18 or SD1</think>\nFinal Answer: SD1\nExplanation: Unlike D18, SD1 is GA20ox2."
    parsed = mod.parse_gene_answer(raw)
    assert parsed.raw_answer_sha256 == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert parsed.post_think_sha256 != parsed.raw_answer_sha256
    assert parsed.final_answer == "SD1"
    assert parsed.unparseable_reason == ""
    assert parsed.has_conflicting_blocks is False

    assert mod.parse_gene_answer("").unparseable_reason == "empty_raw"
    assert mod.parse_gene_answer("<think>OsD18</think>").unparseable_reason == "empty_after_strip_think"
    assert mod.parse_gene_answer("<think>OsD18").unparseable_reason == "unclosed_think_tag"

    disagree = "<answer>OsD18</answer>\n<answer>SD1</answer>"
    assert mod.parse_gene_answer(disagree).has_conflicting_blocks is True

    neg_res = mod.match_entity("D18", "SD1 (not OsD18)", "Oryza sativa")
    assert neg_res.matched is False
    assert neg_res.negated_match is True

    conflict_res = mod.match_entity("D18", "OsD18 | SD1", "Oryza sativa")
    assert conflict_res.matched is False
    assert conflict_res.conflicting_candidates is True

    synonym_res = mod.match_entity("D18 | GA3ox2", "OsD18 | D18", "Oryza sativa")
    assert synonym_res.matched is True
    assert synonym_res.conflicting_candidates is False


def test_runpy_run_path_compatibility():
    check = run_path(str(EVAL_ID_PATH))["check_match"]
    assert [check("D18", "D180", "Oryza sativa", mode=m) for m in ("regex", "literal", "entity")] == [
        True,
        True,
        False,
    ]


def _write_duplicate_header_xlsx(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["ID", "Species", "Answer", "ModelA", "ModelA__correct", "ModelA", "ModelA__correct"])
    ws.append(["Q1", "Oryza sativa", "D18", "OsD18", 1, "OsD180", 1])
    ws.append(["Q2", "Oryza sativa", "ABC.1", "ABCX1", 1, "ABC.1", 1])
    ws.append(
        ["Q3", "Oryza sativa", "D18", "", 0, "Final Answer: SD1\nExplanation: Unlike D18, SD1 acts elsewhere.", 0]
    )
    ws.append(["Q4", "Oryza sativa", "D18", "SD1 (not OsD18)", 1, "OsD18 | SD1", 1])
    wb.save(path)


def test_duplicate_columns_preserved_cell_diff_counts_sum_to_total_and_legacy_untouched(tmp_path):
    xlsx = tmp_path / "dup_models.xlsx"
    _write_duplicate_header_xlsx(xlsx)
    out_dir = tmp_path / "out"

    unique_xlsx = tmp_path / "unique.xlsx"
    pd.DataFrame(
        {
            "ID": ["Q1", "Q2"],
            "Species": ["Oryza sativa", "Oryza sativa"],
            "Answer": ["D18", "ABC.1"],
            "ModelA": ["OsD180", "ABCX1"],
        }
    ).to_excel(unique_xlsx, index=False)
    legacy_run = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(unique_xlsx), "--output-dir", str(out_dir), "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert legacy_run.returncode == 0, legacy_run.stderr
    legacy_detail = pd.read_csv(out_dir / "id_evaluation_detail.csv")
    assert legacy_detail["ModelA__correct"].tolist() == [True, True]
    legacy_summary_bytes = (out_dir / "id_accuracy_summary.xlsx").read_bytes()

    entity_run = subprocess.run(
        [
            sys.executable,
            str(EVAL_ID_PATH),
            "--input",
            str(xlsx),
            "--output-dir",
            str(out_dir),
            "--match-mode",
            "entity",
            "--no-plots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert entity_run.returncode == 0, entity_run.stderr
    assert (out_dir / "id_accuracy_summary.xlsx").read_bytes() == legacy_summary_bytes

    entity_dir = out_dir / "entity_eval"
    diff = pd.read_csv(entity_dir / "cell_diff.tsv", sep="\t", keep_default_na=False)
    counts = pd.read_csv(entity_dir / "cell_diff_category_counts.tsv", sep="\t")

    assert len(diff) == 8
    assert sorted(diff["original_col_index"].unique().tolist()) == [3, 5]
    assert sorted(diff["original_col_letter"].unique().tolist()) == ["D", "F"]
    assert int(counts["count"].sum()) == len(diff) == 8

    by_key = {(r["question_id"], int(r["original_col_index"])): r for _, r in diff.iterrows()}
    assert bool(by_key[("Q1", 3)]["entity_correct"]) is True and by_key[("Q1", 3)]["diff_category"] == "agree_true"
    assert (
        bool(by_key[("Q1", 5)]["entity_correct"]) is False
        and by_key[("Q1", 5)]["diff_category"] == "substring_or_regex_false_positive"
    )
    assert (
        bool(by_key[("Q2", 3)]["entity_correct"]) is False
        and by_key[("Q2", 3)]["diff_category"] == "substring_or_regex_false_positive"
    )
    assert bool(by_key[("Q2", 5)]["entity_correct"]) is True and by_key[("Q2", 5)]["diff_category"] == "agree_true"
    assert by_key[("Q3", 3)]["diff_category"] == "empty_answer" and by_key[("Q3", 3)]["unparseable_reason"] == "empty_raw"
    assert (
        by_key[("Q3", 5)]["diff_category"] == "explanation_mention_only"
        and bool(by_key[("Q3", 5)]["needs_adjudication"]) is True
    )
    assert (
        by_key[("Q4", 3)]["diff_category"] == "conflicting_answer"
        and bool(by_key[("Q4", 3)]["entity_correct"]) is False
    )
    assert (
        by_key[("Q4", 5)]["diff_category"] == "conflicting_answer"
        and bool(by_key[("Q4", 5)]["entity_correct"]) is False
        and bool(by_key[("Q4", 5)]["needs_adjudication"]) is True
    )

    csv_path = tmp_path / "dup.csv"
    csv_path.write_text(
        "ID,Species,Answer,ModelA,ModelA\nQ1,Oryza sativa,D18,OsD18,OsD180\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "csv_out"
    csv_run = subprocess.run(
        [
            sys.executable,
            str(EVAL_ID_PATH),
            "--input",
            str(csv_path),
            "--output-dir",
            str(csv_out),
            "--export-cell-diff",
            "--no-plots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert csv_run.returncode == 0, csv_run.stderr
    csv_diff = pd.read_csv(csv_out / "entity_eval" / "cell_diff.tsv", sep="\t", keep_default_na=False)
    assert len(csv_diff) == 2 and sorted(csv_diff["original_col_index"].tolist()) == [3, 4]


def test_review_fixes_affirmative_explanation_leading_note_prose_tokens_and_all_mode_divergence(tmp_path):
    mod = _load_eval_id()

    # 1. Leading Explanation-only answer must NOT leak into final_answer or score True
    exp_only = mod.parse_gene_answer("Final Answer:\nExplanation: OsD18 regulates plant height.")
    assert exp_only.final_answer == ""
    assert exp_only.unparseable_reason == "empty_after_clean"

    exp_bare = mod.parse_gene_answer("Explanation: OsD18 regulates plant height.")
    assert exp_bare.final_answer == ""
    assert exp_bare.unparseable_reason == "empty_after_clean"

    # Leading Note before Final Answer must extract Final Answer ("SD1"), not the Note line
    lead_note = mod.parse_gene_answer("Note: OsD18 is NOT the answer.\nFinal Answer: SD1")
    assert lead_note.final_answer == "SD1"

    # Empty trailing Gene Name label must be empty_after_clean
    empty_label = mod.parse_gene_answer("Gene Name: ")
    assert empty_label.final_answer == ""
    assert empty_label.unparseable_reason == "empty_after_clean"

    # 2. Uppercase prose, metadata tokens (PMID/DOI/GA/Chr1), and multi-token gold self-match must NOT false-conflict
    for text in (
        "THE GENE IS OSD18",
        "The gene is OsD18 (GA 3-oxidase).",
        "OsD18 (PMID: 12345)",
        "OsD18 (Chr1)",
    ):
        res = mod.match_entity("D18", text, "Oryza sativa")
        assert res.matched is True and res.conflicting_candidates is False, text

    multi_tok = mod.match_entity("D18 (GA3ox2)", "OsD18 (GA3ox2)", "Oryza sativa")
    assert multi_tok.matched is True and multi_tok.conflicting_candidates is False

    # Chinese negation still rejected
    zh_neg = mod.match_entity("D18", "并非OsD18", "Oryza sativa")
    assert zh_neg.matched is False and zh_neg.negated_match is True

    # Excel column letter helper for multi-letter columns
    assert mod.excel_column_letter(10) == "K"
    assert mod.excel_column_letter(26) == "AA"
    assert mod.excel_column_letter(58) == "BG"

    # 3. Affirmative explanation mention alongside wrong Final Answer must be explanation_mention_only
    headers = ["ID", "Species", "Answer", "ModelA"]
    rows = [
        ["Q1", "Oryza sativa", "D18", "Final Answer: SD1\nExplanation: Similar to OsD18, SD1 is GA20ox2."],
        ["Q2", "Oryza sativa", "D18", "Final Answer: SD1\nExplanation: Similar to D18, SD1 controls height."],
        ["Q3", "Oryza sativa", "D18 | SD1", "OsD18"],
    ]
    base_indices, slots = mod.resolve_model_slots(
        headers,
        requested_models=None,
        id_column="ID",
        species_column="Species",
        answer_column="Answer",
    )
    diff_any, counts_any, _ = mod.evaluate_cells(
        rows[:2],
        base_indices=base_indices,
        id_column="ID",
        species_column="Species",
        answer_column="Answer",
        model_slots=slots,
        main_species=mod.MAIN_SPECIES,
        multi_answer_mode="any",
    )
    assert diff_any["diff_category"].tolist() == ["explanation_mention_only", "explanation_mention_only"]
    assert diff_any["needs_adjudication"].tolist() == [True, True]
    assert int(counts_any["count"].sum()) == 2

    # 4. multi_answer_mode="all" partial entity hit must be mode_divergence (not substring_or_regex_false_positive)
    diff_all, _, _ = mod.evaluate_cells(
        rows[2:],
        base_indices=base_indices,
        id_column="ID",
        species_column="Species",
        answer_column="Answer",
        model_slots=slots,
        main_species=mod.MAIN_SPECIES,
        multi_answer_mode="all",
    )
    assert diff_all.iloc[0]["diff_category"] == "mode_divergence"
    assert bool(diff_all.iloc[0]["needs_adjudication"]) is True


def test_read_raw_table_uses_first_sheet_trims_blank_rows_and_handles_empty_table(tmp_path):
    mod = _load_eval_id()

    # Multi-sheet workbook where active tab is sheet 2 ("Notes"), plus trailing empty row on sheet 0
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "DataSheet"
    ws0.append(["ID", "Species", "Answer", "ModelA"])
    ws0.append(["Q1", "Oryza sativa", "D18", "OsD18"])
    ws0.append([None, None, None, None])
    ws1 = wb.create_sheet("Notes")
    ws1.append(["unrelated"])
    wb.active = 1
    xlsx = tmp_path / "multisheet.xlsx"
    wb.save(xlsx)

    headers, rows = mod.read_raw_table(xlsx)
    assert headers == ["ID", "Species", "Answer", "ModelA"]
    assert len(rows) == 1 and rows[0][0] == "Q1"

    # CSV with blank lines skipped
    csv_blank = tmp_path / "blanks.csv"
    csv_blank.write_text("ID,Species,Answer,ModelA\n\nQ1,Oryza sativa,D18,OsD18\n\n", encoding="utf-8")
    _, csv_rows = mod.read_raw_table(csv_blank)
    assert len(csv_rows) == 1

    # Header-only empty table runs cleanly in entity mode without KeyError
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("ID,Species,Answer,ModelA\n", encoding="utf-8")
    empty_out = tmp_path / "empty_out"
    res = subprocess.run(
        [
            sys.executable,
            str(EVAL_ID_PATH),
            "--input",
            str(empty_csv),
            "--output-dir",
            str(empty_out),
            "--match-mode",
            "entity",
            "--no-plots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert len(pd.read_csv(empty_out / "entity_eval" / "cell_diff.tsv", sep="\t")) == 0

    # Legacy unique-header mode preserves pandas NA normalization (literal "NA" -> empty_after_clean)
    na_csv = tmp_path / "legacy_na.csv"
    na_csv.write_text("ID,Species,Answer,ModelA\n001,Oryza sativa,D18,NA\n", encoding="utf-8")
    na_out = tmp_path / "na_out"
    res_na = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(na_csv), "--output-dir", str(na_out), "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_na.returncode == 0, res_na.stderr
    cleaning = pd.read_csv(na_out / "answer_cleaning_summary.csv")
    assert int(cleaning.iloc[0]["empty_after_clean"]) == 1


def test_non_negated_explanation_mention_is_classified_as_explanation_mention_only(tmp_path):
    mod = _load_eval_id()
    headers = ["ID", "Species", "Answer", "ModelA"]
    rows = [
        ["Q1", "Oryza sativa", "D18", "Final Answer: SD1\nExplanation: Similar to D18, SD1 is a gibberellin gene."],
        ["Q2", "Oryza sativa", "D18", "Final Answer: SD1\nExplanation: Similar to OsD18, SD1 is GA20ox2."],
    ]
    base_indices, slots = mod.resolve_model_slots(
        headers, requested_models=None, id_column="ID", species_column="Species", answer_column="Answer"
    )
    diff, counts, _ = mod.evaluate_cells(
        rows,
        base_indices=base_indices,
        id_column="ID",
        species_column="Species",
        answer_column="Answer",
        model_slots=slots,
        main_species=mod.MAIN_SPECIES,
    )
    assert diff["diff_category"].tolist() == ["explanation_mention_only", "explanation_mention_only"]
    assert diff["needs_adjudication"].tolist() == [True, True]
    assert int(counts["count"].sum()) == 2


def test_default_excel_sheet_reads_first_sheet_not_active_tab(tmp_path):
    xlsx = tmp_path / "multisheet.xlsx"
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "DataSheet"
    ws0.append(["ID", "Species", "Answer", "ModelA"])
    ws0.append(["Q1", "Oryza sativa", "D18", "OsD18"])
    ws1 = wb.create_sheet("Notes")
    ws1.append(["Comment"])
    ws1.append(["This active tab should not be read by default"])
    wb.active = 1
    wb.save(xlsx)

    out_dir = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(xlsx), "--output-dir", str(out_dir), "--match-mode", "entity", "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    diff = pd.read_csv(out_dir / "entity_eval" / "cell_diff.tsv", sep="\t", keep_default_na=False)
    assert len(diff) == 1 and bool(diff.iloc[0]["entity_correct"]) is True


def test_trailing_blank_xlsx_rows_and_empty_csv_lines_are_skipped(tmp_path):
    xlsx = tmp_path / "trailing_blank.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["ID", "Species", "Answer", "ModelA"])
    ws.append(["Q1", "Oryza sativa", "D18", "OsD18"])
    ws.append([None, None, None, None])
    ws.append([None, None, None, None])
    wb.save(xlsx)

    out_dir = tmp_path / "xlsx_out"
    res = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(xlsx), "--output-dir", str(out_dir), "--export-cell-diff", "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    legacy_detail = pd.read_csv(out_dir / "id_evaluation_detail.csv")
    assert len(legacy_detail) == 1
    diff = pd.read_csv(out_dir / "entity_eval" / "cell_diff.tsv", sep="\t", keep_default_na=False)
    assert len(diff) == 1

    csv_path = tmp_path / "blank_lines.csv"
    csv_path.write_text("ID,Species,Answer,ModelA\nQ1,Oryza sativa,D18,OsD18\n\n\n", encoding="utf-8")
    csv_out = tmp_path / "csv_out"
    csv_res = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(csv_path), "--output-dir", str(csv_out), "--match-mode", "entity", "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert csv_res.returncode == 0, csv_res.stderr
    csv_diff = pd.read_csv(csv_out / "entity_eval" / "cell_diff.tsv", sep="\t", keep_default_na=False)
    assert len(csv_diff) == 1


def test_leading_note_before_final_answer_and_uppercase_or_biology_prose():
    mod = _load_eval_id()

    parsed = mod.parse_gene_answer("Note: OsD18 is NOT the answer.\nFinal Answer: SD1")
    assert parsed.final_answer == "SD1"

    # Leading explanation-only and empty label must NOT leak into final_answer or score True
    for empty_case in (
        "Final Answer:\nExplanation: OsD18 regulates plant height.",
        "Explanation: OsD18 regulates plant height.",
        "Gene Name: ",
    ):
        p = mod.parse_gene_answer(empty_case)
        assert p.final_answer == "", empty_case
        assert p.unparseable_reason == "empty_after_clean", empty_case

    for prose in (
        "THE GENE IS OsD18",
        "The gene is OsD18 (GA 3-oxidase).",
        "The gene is OsD18 (chr1).",
        "The gene is OsD18 (PMID: 12345).",
        "The gene is OsD18 (DOI: 10.1000/xyz).",
    ):
        res = mod.match_entity("D18", prose, "Oryza sativa")
        assert res.matched is True, prose
        assert res.conflicting_candidates is False, prose

    # Multi-token gold names must self-match without sub-token false conflict
    assert mod.match_entity("D18 (GA3ox2)", "OsD18 (GA3ox2)", "Oryza sativa").matched is True
    assert mod.match_entity("GA 3ox2", "GA 3ox2", "Oryza sativa").matched is True
    assert mod.excel_column_letter(26) == "AA" and mod.excel_column_letter(58) == "BG"


def test_header_only_input_and_multi_answer_all_partial_match_category(tmp_path):
    csv_empty = tmp_path / "empty.csv"
    csv_empty.write_text("ID,Species,Answer,ModelA\n", encoding="utf-8")
    empty_out = tmp_path / "empty_out"
    res = subprocess.run(
        [sys.executable, str(EVAL_ID_PATH), "--input", str(csv_empty), "--output-dir", str(empty_out), "--match-mode", "entity", "--no-plots"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    empty_diff = pd.read_csv(empty_out / "entity_eval" / "cell_diff.tsv", sep="\t")
    empty_counts = pd.read_csv(empty_out / "entity_eval" / "cell_diff_category_counts.tsv", sep="\t")
    assert len(empty_diff) == 0 and "original_col_index" in empty_diff.columns
    assert int(empty_counts["count"].sum()) == 0

    csv_all = tmp_path / "multi_all.csv"
    csv_all.write_text('ID,Species,Answer,ModelA\nQ1,Oryza sativa,"D18 | SD1",OsD18\n', encoding="utf-8")
    all_out = tmp_path / "all_out"
    all_res = subprocess.run(
        [
            sys.executable,
            str(EVAL_ID_PATH),
            "--input",
            str(csv_all),
            "--output-dir",
            str(all_out),
            "--match-mode",
            "entity",
            "--multi-answer-mode",
            "all",
            "--no-plots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert all_res.returncode == 0, all_res.stderr
    all_diff = pd.read_csv(all_out / "entity_eval" / "cell_diff.tsv", sep="\t", keep_default_na=False)
    assert bool(all_diff.iloc[0]["entity_correct"]) is False
    assert all_diff.iloc[0]["diff_category"] == "mode_divergence"
    assert bool(all_diff.iloc[0]["needs_adjudication"]) is True
