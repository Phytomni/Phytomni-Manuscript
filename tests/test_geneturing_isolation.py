"""Isolation and security boundary tests for GeneTuring answer generation and scoring."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import audit_common
from scripts import geneturing_answer
from scripts import geneturing_score


ROOT = Path(__file__).resolve().parents[1]
ANSWER_SCRIPT = ROOT / "scripts" / "geneturing_answer.py"
SCORE_SCRIPT = ROOT / "scripts" / "geneturing_score.py"
RULES_SCRIPT = ROOT / "scripts" / "geneturing_rules.py"


def _write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _make_heldout_fixture(
    base_dir: Path,
    *,
    gold_overrides: dict[str, str] | None = None,
    gold_marker: str = "SENTINEL_GOLD_MARKER_847291",
) -> dict[str, Path]:
    overrides = gold_overrides or {}
    heldout_rows = [
        {
            "question_id": "GT-Q1",
            "task_type": "Gene alias",
            "species": "Homo sapiens",
            "question_text": "What is the official gene symbol for alias p53?",
            "gold": overrides.get("GT-Q1", f"TP53|{gold_marker}"),
        },
        {
            "question_id": "GT-Q2",
            "task_type": "Gene location",
            "species": "Homo sapiens",
            "question_text": "Which chromosome is BRCA1 located on?",
            "gold": overrides.get("GT-Q2", "chr17"),
        },
        {
            "question_id": "GT-Q3",
            "task_type": "Gene SNP association",
            "species": "Homo sapiens",
            "question_text": "Which gene is associated with rs429358?",
            "gold": overrides.get("GT-Q3", "APOE"),
        },
    ]
    heldout_path = base_dir / "heldout_master_table.tsv"
    _write_tsv(
        heldout_path,
        ["question_id", "task_type", "species", "question_text", "gold"],
        heldout_rows,
    )

    question_only_path = base_dir / "questions_whitelisted.tsv"
    _write_tsv(
        question_only_path,
        ["question_id", "task_type", "species", "question_text"],
        [
            {
                "question_id": row["question_id"],
                "task_type": row["task_type"],
                "species": row["species"],
                "question_text": row["question_text"],
            }
            for row in heldout_rows
        ],
    )

    gold_key_path = base_dir / "external_gold_key.tsv"
    _write_tsv(
        gold_key_path,
        ["question_id", "task_type", "species", "gold"],
        [
            {
                "question_id": row["question_id"],
                "task_type": row["task_type"],
                "species": row["species"],
                "gold": row["gold"],
            }
            for row in heldout_rows
        ],
    )

    bio_view_path = base_dir / "bio_source_records.tsv"
    _write_tsv(
        bio_view_path,
        ["entity", "record_type", "value"],
        [
            {"entity": "p53", "record_type": "gene_alias", "value": "TP53"},
            {"entity": "BRCA1", "record_type": "gene_location", "value": "chr17"},
            {"entity": "rs429358", "record_type": "snp_gene", "value": "APOE"},
        ],
    )
    view_sha = audit_common.sha256_file(bio_view_path)
    manifest_path = base_dir / "source_view_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "views": [
                    {
                        "view_id": "bio_records_v1",
                        "path": str(bio_view_path),
                        "view_type": "biological_source",
                        "sha256": view_sha,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    responses_path = base_dir / "model_responses.tsv"
    _write_tsv(
        responses_path,
        ["question_id", "model", "config_id", "raw_answer"],
        [
            {
                "question_id": "GT-Q1",
                "model": "AuditModel",
                "config_id": "cfg-1",
                "raw_answer": "Final Answer: TP53",
            },
            {
                "question_id": "GT-Q2",
                "model": "AuditModel",
                "config_id": "cfg-1",
                "raw_answer": "Final Answer: chr17",
            },
            {
                "question_id": "GT-Q3",
                "model": "AuditModel",
                "config_id": "cfg-1",
                "raw_answer": "Final Answer: APOE",
            },
        ],
    )
    return {
        "heldout": heldout_path,
        "questions": question_only_path,
        "gold_key": gold_key_path,
        "bio_view": bio_view_path,
        "source_manifest": manifest_path,
        "responses": responses_path,
    }


def test_answer_context_excludes_gold_marker(tmp_path: Path) -> None:
    marker = "SENTINEL_GOLD_MARKER_847291"
    paths = _make_heldout_fixture(tmp_path / "ext", gold_marker=marker)
    questions = geneturing_answer.load_question_table(
        paths["questions"], forbidden_gold_paths=(paths["gold_key"],)
    )
    _, bio_records = geneturing_answer.load_biological_source_views(
        [paths["bio_view"]],
        source_view_manifest=paths["source_manifest"],
        forbidden_gold_paths=(paths["gold_key"],),
    )

    for q in questions:
        retrieved = geneturing_answer.retrieve_biological_context(q, bio_records)
        prompt_text, _ = geneturing_answer.build_answer_prompt(q, retrieved_records=retrieved)
        req_payload, _ = geneturing_answer.build_retrieval_request(
            q, source_version="bio-v1", view_ids=["bio_records_v1"]
        )
        assert marker not in prompt_text
        assert marker not in json.dumps(req_payload)

    out_dir = tmp_path / "answer_out"
    res = geneturing_answer.run_answer_pipeline(
        questions,
        output_dir=out_dir,
        source_views=[paths["bio_view"]],
        source_view_manifest=paths["source_manifest"],
        forbidden_gold_paths=(paths["gold_key"],),
        source_version="bio-v1",
        input_paths=[paths["questions"]],
    )
    for artifact in res["outputs"].values():
        assert marker not in artifact.read_text(encoding="utf-8")


def test_heldout_gold_mutation_leaves_answer_artifacts_byte_identical(tmp_path: Path) -> None:
    paths_a = _make_heldout_fixture(tmp_path / "case_a", gold_overrides={"GT-Q2": "chr17"})
    paths_b = _make_heldout_fixture(tmp_path / "case_b", gold_overrides={"GT-Q2": "chr11"})

    q_a = geneturing_answer.load_question_table(paths_a["questions"])
    q_b = geneturing_answer.load_question_table(paths_b["questions"])
    resp_a = geneturing_answer.load_response_records(paths_a["responses"])
    resp_b = geneturing_answer.load_response_records(paths_b["responses"])

    out_a = tmp_path / "ans_a"
    out_b = tmp_path / "ans_b"
    res_a = geneturing_answer.run_answer_pipeline(
        q_a,
        output_dir=out_a,
        source_views=[paths_a["bio_view"]],
        source_view_manifest=paths_a["source_manifest"],
        source_version="bio-v1",
        responses=resp_a,
        input_paths=[paths_a["questions"], paths_a["responses"]],
    )
    res_b = geneturing_answer.run_answer_pipeline(
        q_b,
        output_dir=out_b,
        source_views=[paths_b["bio_view"]],
        source_view_manifest=paths_b["source_manifest"],
        source_version="bio-v1",
        responses=resp_b,
        input_paths=[paths_b["questions"], paths_b["responses"]],
    )

    for key in ("frozen_answers", "access_manifest", "provenance"):
        assert res_a["outputs"][key].read_bytes() == res_b["outputs"][key].read_bytes()

    rows_a = res_a["frozen_answers"]
    rows_b = res_b["frozen_answers"]
    assert [r["retrieval_request_digest"] for r in rows_a] == [
        r["retrieval_request_digest"] for r in rows_b
    ]
    assert [r["prompt_digest"] for r in rows_a] == [r["prompt_digest"] for r in rows_b]
    assert [r["question_sha256"] for r in rows_a] == [r["question_sha256"] for r in rows_b]

    # Scoring with mutated external gold key updates scores as expected.
    score_a = geneturing_score.run_scoring_pipeline(
        answers_path=res_a["outputs"]["frozen_answers"],
        gold_key_path=paths_a["gold_key"],
        access_manifest_path=res_a["outputs"]["access_manifest"],
        output_dir=tmp_path / "score_a",
        run_mode="fresh",
    )
    score_b = geneturing_score.run_scoring_pipeline(
        answers_path=res_a["outputs"]["frozen_answers"],
        gold_key_path=paths_b["gold_key"],
        access_manifest_path=res_a["outputs"]["access_manifest"],
        output_dir=tmp_path / "score_b",
        run_mode="fresh",
    )
    q2_a = next(s for s in score_a["scored_items"] if s.question_id == "GT-Q2")
    q2_b = next(s for s in score_b["scored_items"] if s.question_id == "GT-Q2")
    assert q2_a.new_score == 1.0 and q2_a.status == "measured"
    assert q2_b.new_score == 0.0 and q2_b.status == "measured_zero"


@pytest.mark.parametrize(
    "forbidden_col",
    ["gold", "standard_answer", "answer_key", "reference_answer", "expected_answer", "score"],
)
def test_answer_side_rejects_forbidden_gold_columns(tmp_path: Path, forbidden_col: str) -> None:
    bad_q = tmp_path / "bad_questions.tsv"
    _write_tsv(
        bad_q,
        ["question_id", "task_type", "species", "question_text", forbidden_col],
        [
            {
                "question_id": "Q1",
                "task_type": "Gene alias",
                "species": "Homo sapiens",
                "question_text": "Alias for p53?",
                forbidden_col: "TP53",
            }
        ],
    )
    with pytest.raises(ValueError, match="Forbidden gold/answer-key column"):
        geneturing_answer.load_question_table(bad_q)


def test_answer_side_rejects_non_whitelisted_columns_and_forbidden_paths(tmp_path: Path) -> None:
    extra_col_q = tmp_path / "extra_col.tsv"
    _write_tsv(
        extra_col_q,
        ["question_id", "task_type", "species", "question_text", "annotator_note"],
        [
            {
                "question_id": "Q1",
                "task_type": "Gene alias",
                "species": "Homo sapiens",
                "question_text": "Alias for p53?",
                "annotator_note": "extra",
            }
        ],
    )
    with pytest.raises(ValueError, match="Non-whitelisted fields"):
        geneturing_answer.load_question_table(extra_col_q)

    bad_source_name = tmp_path / "answer_key_lookup.tsv"
    _write_tsv(bad_source_name, ["entity", "value"], [{"entity": "p53", "value": "TP53"}])
    with pytest.raises(ValueError, match="forbidden answer-key/scoring token"):
        geneturing_answer.load_biological_source_views([bad_source_name])

    nested_scoring_dir = tmp_path / "scoring" / "view.tsv"
    _write_tsv(nested_scoring_dir, ["entity", "value"], [{"entity": "p53", "value": "TP53"}])
    with pytest.raises(ValueError, match="forbidden answer-key/scoring token"):
        geneturing_answer.load_biological_source_views([nested_scoring_dir])

    normal_view = tmp_path / "bio_view.tsv"
    _write_tsv(normal_view, ["entity", "value"], [{"entity": "p53", "value": "TP53"}])
    with pytest.raises(ValueError, match="overlaps explicitly forbidden gold path"):
        geneturing_answer.load_biological_source_views(
            [normal_view], forbidden_gold_paths=[normal_view]
        )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"views": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="not listed in approved source-view manifest"):
        geneturing_answer.load_biological_source_views(
            [normal_view], source_view_manifest=manifest
        )


def test_scorer_fails_loudly_on_missing_or_duplicate_question_ids_and_inrepo_gold(
    tmp_path: Path,
) -> None:
    paths = _make_heldout_fixture(tmp_path / "ext")
    questions = geneturing_answer.load_question_table(paths["questions"])
    responses = geneturing_answer.load_response_records(paths["responses"])
    ans_res = geneturing_answer.run_answer_pipeline(
        questions,
        output_dir=tmp_path / "ans",
        source_views=[paths["bio_view"]],
        source_view_manifest=paths["source_manifest"],
        responses=responses,
        input_paths=[paths["questions"], paths["responses"]],
    )
    frozen_path = ans_res["outputs"]["frozen_answers"]
    manifest_path = ans_res["outputs"]["access_manifest"]

    # 1. In-repo gold path rejected.
    with pytest.raises(ValueError, match="inside the repository"):
        geneturing_score.run_scoring_pipeline(
            answers_path=frozen_path,
            gold_key_path=ROOT / "Supplementary Fig. 21" / "geneturing_scores.tsv",
            output_dir=tmp_path / "score_bad_repo",
        )

    # 2. Duplicate question_id in gold key fails loudly.
    dup_gold = tmp_path / "ext" / "dup_gold.tsv"
    _write_tsv(
        dup_gold,
        ["question_id", "gold"],
        [
            {"question_id": "GT-Q1", "gold": "TP53"},
            {"question_id": "GT-Q1", "gold": "TP53"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate question_id in gold key"):
        geneturing_score.run_scoring_pipeline(
            answers_path=frozen_path,
            gold_key_path=dup_gold,
            access_manifest_path=manifest_path,
            output_dir=tmp_path / "score_dup_gold",
        )

    # 3. Missing question_id in gold key fails loudly.
    partial_gold = tmp_path / "ext" / "partial_gold.tsv"
    _write_tsv(
        partial_gold,
        ["question_id", "gold"],
        [{"question_id": "GT-Q1", "gold": "TP53"}],
    )
    with pytest.raises(ValueError, match="missing from external gold key"):
        geneturing_score.run_scoring_pipeline(
            answers_path=frozen_path,
            gold_key_path=partial_gold,
            access_manifest_path=manifest_path,
            output_dir=tmp_path / "score_missing_in_gold",
        )

    # 4. Extra unrequested question_id in gold key fails loudly by default.
    extra_gold = tmp_path / "ext" / "extra_gold.tsv"
    _write_tsv(
        extra_gold,
        ["question_id", "gold"],
        [
            {"question_id": "GT-Q1", "gold": "TP53"},
            {"question_id": "GT-Q2", "gold": "chr17"},
            {"question_id": "GT-Q3", "gold": "APOE"},
            {"question_id": "GT-Q4", "gold": "chr1"},
        ],
    )
    with pytest.raises(ValueError, match="missing from answers"):
        geneturing_score.run_scoring_pipeline(
            answers_path=frozen_path,
            gold_key_path=extra_gold,
            access_manifest_path=manifest_path,
            output_dir=tmp_path / "score_missing_in_ans",
        )

    # 5. Duplicate question_id in frozen answers fails loudly.
    dup_ans = tmp_path / "dup_answers.tsv"
    with frozen_path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    dup_ans.write_text("\n".join([lines[0], lines[1], lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate question_id"):
        geneturing_score.run_scoring_pipeline(
            answers_path=dup_ans,
            gold_key_path=paths["gold_key"],
            access_manifest_path=manifest_path,
            output_dir=tmp_path / "score_dup_ans",
        )


def test_missing_historical_access_manifest_marks_unverified_and_separates_verified(
    tmp_path: Path,
) -> None:
    paths = _make_heldout_fixture(tmp_path / "ext")
    questions = geneturing_answer.load_question_table(paths["questions"])
    responses = geneturing_answer.load_response_records(paths["responses"])
    ans_res = geneturing_answer.run_answer_pipeline(
        questions,
        output_dir=tmp_path / "ans",
        source_views=[paths["bio_view"]],
        source_view_manifest=paths["source_manifest"],
        responses=responses,
        input_paths=[paths["questions"], paths["responses"]],
    )
    frozen_path = ans_res["outputs"]["frozen_answers"]
    manifest_path = ans_res["outputs"]["access_manifest"]

    # Historical run WITHOUT access manifest -> every item is unverified (never 0, never verified).
    unverified_res = geneturing_score.run_scoring_pipeline(
        answers_path=frozen_path,
        gold_key_path=paths["gold_key"],
        access_manifest_path=None,
        output_dir=tmp_path / "score_unverified",
        run_mode="historical",
    )
    assert unverified_res["manifest_verified"] is False
    for item in unverified_res["scored_items"]:
        assert item.status == "unverified"
        assert item.new_score is None
        assert item.scorable is False
        assert item.verification_tier == "unverified_historical"
    for row in unverified_res["summary_rows"]:
        assert row["status"] == "unverified"
        assert row["accuracy"] == ""
        assert row["measured_n"] == 0

    # Historical run WITH valid access manifest -> verified historical items.
    verified_res = geneturing_score.run_scoring_pipeline(
        answers_path=frozen_path,
        gold_key_path=paths["gold_key"],
        access_manifest_path=manifest_path,
        output_dir=tmp_path / "score_verified",
        run_mode="historical",
    )
    assert verified_res["manifest_verified"] is True
    for item in verified_res["scored_items"]:
        assert item.status == "verified"
        assert item.new_score == 1.0
        assert item.scorable is True
        assert item.verification_tier == "verified_historical"


def test_python_dash_s_cli_and_zero_dataagent_imports(tmp_path: Path) -> None:
    for script in (ANSWER_SCRIPT, SCORE_SCRIPT, RULES_SCRIPT):
        proc = subprocess.run(
            [sys.executable, "-S", str(script), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"{script.name} failed python -S --help: {proc.stderr}"

        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        source_text = script.read_text(encoding="utf-8")
        assert "DataAgent Evaluation" not in source_text
        assert "langchain_core" not in source_text
        assert "openai" not in source_text
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("pandas", "numpy", "scipy", "openpyxl"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("pandas", "numpy", "scipy", "openpyxl"))

    # End-to-end CLI execution and provenance sanitization check.
    paths = _make_heldout_fixture(tmp_path / "cli_ext")
    ans_dir = tmp_path / "cli_ans"
    score_dir = tmp_path / "cli_score"
    ans_proc = subprocess.run(
        [
            sys.executable,
            str(ANSWER_SCRIPT),
            "--questions",
            str(paths["questions"]),
            "--source-view",
            str(paths["bio_view"]),
            "--source-view-manifest",
            str(paths["source_manifest"]),
            "--forbidden-gold-path",
            str(paths["gold_key"]),
            "--responses",
            str(paths["responses"]),
            "--output-dir",
            str(ans_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ans_proc.returncode == 0, ans_proc.stderr

    score_proc = subprocess.run(
        [
            sys.executable,
            str(SCORE_SCRIPT),
            "--answers",
            str(ans_dir / "frozen_answers.tsv"),
            "--gold-key",
            str(paths["gold_key"]),
            "--access-manifest",
            str(ans_dir / "access_manifest.json"),
            "--output-dir",
            str(score_dir),
            "--run-mode",
            "fresh",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert score_proc.returncode == 0, score_proc.stderr

    score_prov_text = (score_dir / "score_provenance.json").read_text(encoding="utf-8")
    score_prov = json.loads(score_prov_text)
    assert score_prov["denominators"]["fresh_isolated_items"] == 3
    assert str(tmp_path) not in score_prov_text
    assert Path.home().as_posix() not in score_prov_text
