import ast
import asyncio
import hashlib
import json
import os
import re
import shlex
import subprocess
import zipfile
from itertools import permutations
from pathlib import Path
import tomllib

import nbformat
import numpy as np
import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "DeepGenomeAgent Evaluation"
HALLUCINATION_NOTEBOOK = EVAL_DIR / "score_hallucination.ipynb"
PL_NOTEBOOK = EVAL_DIR / "score_plackett_luce.ipynb"
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
RESPONSE_IDS = ["rep_1", "rep_2", "rep_3"]


def load_notebook(path: Path) -> nbformat.NotebookNode:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    return notebook


def notebook_text(notebook: nbformat.NotebookNode) -> str:
    return json.dumps(notebook, ensure_ascii=False, sort_keys=True)


def tagged_source(notebook: nbformat.NotebookNode, tag: str) -> str:
    sources = [
        cell.source
        for cell in notebook.cells
        if cell.cell_type == "code" and tag in cell.metadata.get("tags", [])
    ]
    assert sources, f"No code cell tagged {tag}"
    return "\n\n".join(sources)


def code_cell_source(path: Path, cell_id: str) -> str:
    notebook = load_notebook(path)
    sources = [
        cell.source
        for cell in notebook.cells
        if cell.cell_type == "code" and cell.id == cell_id
    ]
    assert len(sources) == 1, f"Expected one code cell with ID {cell_id}"
    return sources[0]


def execute_tagged_source(path: Path, tag: str) -> dict[str, object]:
    notebook = load_notebook(path)
    namespace: dict[str, object] = {"__name__": "notebook_contract_test"}
    source = tagged_source(notebook, tag)
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


def metadata_record(response_ids: list[str] | None = None) -> dict[str, object]:
    return {
        "type": "metadata",
        "response_ids": response_ids or RESPONSE_IDS.copy(),
    }


def complete_summary_records(
    contradiction_ratios: list[float] | None = None,
) -> list[dict[str, object]]:
    pairs = list(permutations(range(3), 2))
    ratios = contradiction_ratios or [0.2] * len(pairs)
    assert len(ratios) == len(pairs)
    return [
        {
            "type": "version_pair_summary",
            "version_pair": list(pair),
            "support_ratio": 0.0,
            "contra_ratio": ratio,
            "entailment_established": False,
        }
        for pair, ratio in zip(pairs, ratios, strict=True)
    ]


def complete_primary_log(
    contradiction_ratios: list[float] | None = None,
) -> list[dict[str, object]]:
    return [metadata_record(), *complete_summary_records(contradiction_ratios)]


def assert_clean_notebook(path: Path, required_headings: list[str]) -> None:
    notebook = load_notebook(path)
    serialized = notebook_text(notebook)
    assert not CJK_PATTERN.search(serialized)
    assert not SECRET_PATTERN.search(serialized)
    assert "/mnt/c/Users/" not in serialized
    assert "dmxapi" not in serialized.lower()
    assert all(cell.source.strip() for cell in notebook.cells)
    assert all(
        cell.execution_count is None and not cell.outputs
        for cell in notebook.cells
        if cell.cell_type == "code"
    )
    code = "\n\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    ast.parse(code)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    positions = [markdown.index(heading) for heading in required_headings]
    assert positions == sorted(positions)


def build_three_member_zip(tmp_path: Path, gene_id: str) -> Path:
    archive_path = tmp_path / "claude-responses.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for replicate in range(1, 4):
            archive.writestr(
                f"Claude/Claude-{gene_id}-R{replicate}.md",
                f"response {replicate}",
            )
    return archive_path


def complete_metadata_with_hashes() -> dict[str, object]:
    responses = ["response 1", "response 2", "response 3"]
    return {
        "type": "metadata",
        "model_id": "claude",
        "gene_id": "GENE1",
        "response_ids": RESPONSE_IDS.copy(),
        "response_sha256": [
            hashlib.sha256(response.encode("utf-8")).hexdigest()
            for response in responses
        ],
        "api_base_url": "https://judge.example/v1",
        "judge_model": "judge-model-v1",
        "judge_prompt_sha256": "prompt-hash",
    }


def write_complete_log(
    tmp_path: Path,
    expected_metadata: dict[str, object],
) -> Path:
    path = tmp_path / "claude__GENE1__rep_1-rep_2-rep_3.json"
    records = [expected_metadata, *complete_summary_records()]
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_hallucination_notebook_contract() -> None:
    assert HALLUCINATION_NOTEBOOK.exists()
    assert_clean_notebook(
        HALLUCINATION_NOTEBOOK,
        [
            "# Cross-Response Hallucination Scoring",
            "## Scope and Limitations",
            "## Method",
            "## Reproducibility Configuration",
            "## Load and Validate Inputs",
            "## Pairwise Entailment Judgments",
            "## Semantic-Entropy Diagnostic",
            "## Aggregate Contradiction Scores",
            "## Reproducibility Checks",
            "## Results",
        ],
    )
    text = notebook_text(load_notebook(HALLUCINATION_NOTEBOOK))
    for name in [
        "DEEPGENOME_QUERY_WORKBOOK",
        "DEEPGENOME_RESPONSE_ROOT",
        "DEEPGENOME_JUDGMENT_DIR",
        "DEEPGENOME_API_BASE_URL",
        "DEEPGENOME_API_KEY",
        "DEEPGENOME_JUDGE_MODEL",
    ]:
        assert name in text
    assert "mean_directional_contradiction_ratio" in text
    assert "high_contradiction_gene_fraction" in text

    detector_source = code_cell_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-detector",
    )
    analyze_source = detector_source.split(
        "async def analyze_responses",
        maxsplit=1,
    )[1].split("def ordered_judgment_records", maxsplit=1)[0]
    assert '"hallucination_risk": semantic_entropy' in analyze_source


def test_hallucination_runtime_concurrency_is_environment_backed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPGENOME_MAX_CONCURRENT", "4")
    namespace: dict[str, object] = {"__name__": "notebook_contract_test"}
    source = code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-config")
    exec(compile(source, str(HALLUCINATION_NOTEBOOK), "exec"), namespace)
    assert namespace["MAX_CONCURRENT"] == 4

    core = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    assert core["JUDGE_MAX_CONCURRENT"] == 4


def test_hallucination_detector_retries_rate_limits_with_bounded_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    monkeypatch.delenv("DEEPGENOME_MAX_CONCURRENT", raising=False)
    notebook = load_notebook(HALLUCINATION_NOTEBOOK)
    namespace: dict[str, object] = {"__name__": "notebook_contract_test"}
    source = "\n\n".join(
        [
            tagged_source(notebook, "hallucination-core"),
            code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-detector"),
        ]
    )

    class RateLimitError(Exception):
        status_code = 429

    class _Message:
        content = "entailment"

    class _Choice:
        message = _Message()

    class _Response:
        choices = [_Choice()]

    class _Completions:
        def __init__(self) -> None:
            self.calls = 0

        async def create(self, **_: object) -> _Response:
            self.calls += 1
            if self.calls < 3:
                raise RateLimitError("rate limited")
            return _Response()

    class _Chat:
        def __init__(self) -> None:
            self.completions = _Completions()

    class _Client:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            assert base_url == "https://judge.example/v1"
            assert api_key == "test-key"
            self.chat = _Chat()

    def unexpected_tokenization(*args: object, **kwargs: object) -> None:
        pytest.fail("The retry test must not invoke sentence tokenization")

    delays = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    # Exercise the notebook's retry loop without optional NLP or SDK imports.
    nltk_stub = ModuleType("nltk")
    nltk_stub.sent_tokenize = unexpected_tokenization
    openai_stub = ModuleType("openai")
    openai_stub.AsyncOpenAI = _Client
    monkeypatch.setitem(sys.modules, "nltk", nltk_stub)
    monkeypatch.setitem(sys.modules, "openai", openai_stub)
    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    exec(compile(source, str(HALLUCINATION_NOTEBOOK), "exec"), namespace)

    detector_class = namespace["AsyncLongTextHallucinationDetector"]
    detector = detector_class(
        base_url="https://judge.example/v1",
        openai_api_key="test-key",
        model="judge-model",
        max_concurrent=1,
    )
    result = asyncio.run(
        detector.judge_entailment(
            "hypothesis",
            "context",
            source_index=0,
            target_index=1,
            window_index=0,
        )
    )
    assert result == "entailment"
    assert detector.client.chat.completions.calls == 3
    assert delays == [0.5, 1.0]
    assert "error" not in detector.judgments_log[0]


def test_hallucination_uses_public_gene_categories_and_claude_archive() -> None:
    source = code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-inputs")
    text = notebook_text(load_notebook(HALLUCINATION_NOTEBOOK))
    assert "gene_categories.tsv" in text
    assert "score.uncharacterized.tsv" not in text
    assert '"claude"' in source
    assert "DEEPGENOME_RESPONSE_ARCHIVE" in text
    assert "DEEPGENOME_MODEL_IDS" in text


def test_claude_triplet_loads_directly_from_zip(tmp_path: Path) -> None:
    namespace = execute_tagged_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-input-core",
    )
    archive = build_three_member_zip(tmp_path, "GENE1")
    assert namespace["load_claude_response_triplet"](archive, "GENE1") == [
        "response 1",
        "response 2",
        "response 3",
    ]


def test_hallucination_model_selection_is_configurable() -> None:
    namespace = execute_tagged_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-input-core",
    )
    parse_model_ids = namespace["parse_model_ids"]
    assert parse_model_ids(None) == (
        "phytomni",
        "gemini",
        "claude",
        "openai",
        "grok",
    )
    assert parse_model_ids("claude") == ("claude",)
    with pytest.raises(ValueError, match="duplicate"):
        parse_model_ids("claude,claude")
    with pytest.raises(ValueError, match="Unknown"):
        parse_model_ids("not-a-model")


def test_hallucination_hash_current_log_is_reused_and_stale_log_is_rejected(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    expected = complete_metadata_with_hashes()
    path = write_complete_log(tmp_path, expected)
    assert namespace["load_reusable_judgment_log"](path, expected)
    changed = {**expected, "response_sha256": ["changed", "b", "c"]}
    assert namespace["load_reusable_judgment_log"](path, changed) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", 1),
        ("max_tokens", 11),
        ("max_concurrent", 16),
        ("window_size_sentences", 4),
        ("window_stride_sentences", 1),
    ],
)
def test_hallucination_resume_rejects_stale_active_settings(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    expected = {
        **complete_metadata_with_hashes(),
        "temperature": 0,
        "max_tokens": 10,
        "max_concurrent": 32,
        "window_size_sentences": 3,
        "window_stride_sentences": 2,
    }
    path = write_complete_log(tmp_path, expected)
    changed = {**expected, field: value}
    assert namespace["load_reusable_judgment_log"](path, changed) is None


def test_hallucination_resume_rejects_missing_active_settings(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    observed = complete_metadata_with_hashes()
    path = write_complete_log(tmp_path, observed)
    expected = {
        **observed,
        "temperature": 0,
        "max_tokens": 10,
        "max_concurrent": 32,
        "window_size_sentences": 3,
        "window_stride_sentences": 2,
    }
    assert namespace["load_reusable_judgment_log"](path, expected) is None


def test_hallucination_progress_reports_every_ten_percent() -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    reportable = namespace["progress_is_reportable"]
    assert [i for i in range(1, 101) if reportable(i, 100)] == list(
        range(10, 101, 10)
    )


def test_hallucination_core_equivalence() -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    entropy = namespace["normalized_semantic_entropy"]
    edge = namespace["edge_from_ratios"]
    parse = namespace["parse_judge_label"]
    extract = namespace["extract_gene_contradiction"]
    validate = namespace["validate_judgment_records"]

    assert entropy([[0, 1, 2]], 3) == 0.0
    assert entropy([[0], [1], [2]], 3) == 1.0
    assert np.isclose(entropy([[0, 1], [2]], 3), 0.5793801642856949)
    assert edge(0.6, 0.2)
    assert not edge(np.nextafter(0.6, 0.0), 0.2)
    assert not edge(0.6, np.nextafter(0.2, 1.0))
    assert parse("ENTAILMENT") == "entailment"
    assert parse("contradiction") == "contradiction"
    assert parse("uncertain") == "neutral"

    primary_log = complete_primary_log([0.1, 0.2, 0.3, 0.1, 0.2, 0.3])
    assert not validate(primary_log)
    summary_result = extract(primary_log)
    assert summary_result is not None
    assert np.isclose(summary_result[0], 0.2)
    assert summary_result[1:] == (6, "version_pair_summary")
    fallback_log = [
        metadata_record(),
        {"label": "entailment"},
        {"label": "contradiction"},
        {"label": "neutral"},
        {"label": "contradiction"},
    ]
    assert not validate(fallback_log)
    assert extract(fallback_log) == (0.5, 4, "window_labels")
    assert validate([{"error": "timeout", "label": "neutral"}])


def test_hallucination_rejects_structurally_incomplete_evidence() -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    validate = namespace["validate_judgment_records"]
    extract = namespace["extract_gene_contradiction"]

    missing_metadata = complete_summary_records()
    duplicate_response_ids = [
        metadata_record(["rep_1", "rep_1", "rep_3"]),
        *complete_summary_records(),
    ]
    five_summaries = [metadata_record(), *complete_summary_records()[:5]]
    duplicate_pairs = complete_primary_log()
    duplicate_pairs[-1] = duplicate_pairs[1].copy()
    malformed_pair = complete_primary_log()
    malformed_pair[1] = {**malformed_pair[1], "version_pair": [0, 3]}
    missing_ratio = complete_primary_log()
    missing_ratio[1] = {
        key: value
        for key, value in missing_ratio[1].items()
        if key != "contra_ratio"
    }
    nonnumeric_ratio = complete_primary_log()
    nonnumeric_ratio[1] = {**nonnumeric_ratio[1], "support_ratio": "0.5"}
    nonfinite_ratio = complete_primary_log()
    nonfinite_ratio[1] = {**nonfinite_ratio[1], "contra_ratio": float("nan")}
    out_of_range_ratio = complete_primary_log()
    out_of_range_ratio[1] = {**out_of_range_ratio[1], "contra_ratio": 1.01}
    nonboolean_entailment = complete_primary_log()
    nonboolean_entailment[1] = {
        **nonboolean_entailment[1],
        "entailment_established": 0,
    }
    invalid_fallback_label = [metadata_record(), {"label": "unknown"}]
    empty_fallback = [metadata_record()]

    malformed_logs = {
        "missing metadata": missing_metadata,
        "duplicate response IDs": duplicate_response_ids,
        "one through five summaries": five_summaries,
        "duplicate ordered pairs": duplicate_pairs,
        "malformed ordered pair": malformed_pair,
        "missing numeric ratio": missing_ratio,
        "nonnumeric ratio": nonnumeric_ratio,
        "nonfinite ratio": nonfinite_ratio,
        "out-of-range ratio": out_of_range_ratio,
        "nonboolean entailment": nonboolean_entailment,
        "invalid fallback label": invalid_fallback_label,
        "empty fallback": empty_fallback,
    }
    for case, records in malformed_logs.items():
        assert validate(records), case
        assert extract(records) is None, case


def test_hallucination_sanitizes_and_records_live_provenance() -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    sanitize = namespace["sanitize_api_base_url"]
    build_metadata = namespace["build_judgment_metadata"]

    unsafe_url = (
        "https://private-user:private-password@judge.example:8443/v1"
        "?api_key=private#fragment"
    )
    assert sanitize(unsafe_url) == "https://judge.example:8443/v1"

    metadata = build_metadata(
        model_id="phytomni",
        gene_id="GENE1",
        question="What does this gene do?",
        responses=["first response", "second response", "third response"],
        response_ids=RESPONSE_IDS,
        api_base_url=unsafe_url,
        judge_model="judge-model-v1",
        execution_timestamp_utc="2026-07-13T01:02:03Z",
        package_versions={"networkx": "3.6.1", "openai": "2.0.0"},
    )

    assert metadata["type"] == "metadata"
    assert metadata["api_base_url"] == "https://judge.example:8443/v1"
    assert metadata["judge_model"] == "judge-model-v1"
    assert metadata["execution_timestamp_utc"] == "2026-07-13T01:02:03Z"
    assert metadata["package_versions"] == {
        "networkx": "3.6.1",
        "openai": "2.0.0",
    }
    assert metadata["question_sha256"] == hashlib.sha256(
        b"What does this gene do?"
    ).hexdigest()
    assert metadata["response_sha256"] == [
        hashlib.sha256(response.encode("utf-8")).hexdigest()
        for response in ["first response", "second response", "third response"]
    ]
    assert metadata["response_ids"] == RESPONSE_IDS
    serialized = json.dumps(metadata, sort_keys=True)
    for private_value in [
        "private-user",
        "private-password",
        "api_key=private",
        "What does this gene do?",
        "first response",
    ]:
        assert private_value not in serialized


def test_hallucination_live_preflight_fails_before_client_construction(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    validate_live_configuration = namespace["validate_live_configuration"]

    with pytest.raises(RuntimeError) as error_info:
        validate_live_configuration(
            query_workbook=None,
            response_root=None,
            judgment_dir=None,
            api_base_url=None,
            api_key=None,
            judge_model=None,
            punkt_tab_available=False,
        )
    message = str(error_info.value)
    for name in [
        "DEEPGENOME_QUERY_WORKBOOK",
        "DEEPGENOME_RESPONSE_ROOT",
        "DEEPGENOME_JUDGMENT_DIR",
        "DEEPGENOME_API_BASE_URL",
        "DEEPGENOME_API_KEY",
        "DEEPGENOME_JUDGE_MODEL",
        "punkt_tab",
    ]:
        assert name in message

    workbook = tmp_path / "queries.xlsx"
    workbook.touch()
    response_root = tmp_path / "responses"
    response_root.mkdir()
    judgment_dir = tmp_path / "judgments"
    judgment_dir.mkdir()
    assert (
        validate_live_configuration(
            query_workbook=workbook,
            response_root=response_root,
            judgment_dir=judgment_dir,
            api_base_url="https://judge.example/v1",
            api_key="private-key",
            judge_model="judge-model-v1",
            punkt_tab_available=True,
        )
        is None
    )

    runner_source = code_cell_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-live-runner",
    )
    assert runner_source.index("validate_live_configuration(") < runner_source.index(
        "detector = AsyncLongTextHallucinationDetector("
    )
    assert "SKIPPED: Live judging configuration is incomplete" not in runner_source


def test_hallucination_claude_only_preflight_requires_archive(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    validate_live_configuration = namespace["validate_live_configuration"]
    workbook = tmp_path / "queries.xlsx"
    workbook.touch()
    judgment_dir = tmp_path / "judgments"
    judgment_dir.mkdir()
    with pytest.raises(RuntimeError, match="DEEPGENOME_RESPONSE_ARCHIVE"):
        validate_live_configuration(
            query_workbook=workbook,
            response_root=None,
            judgment_dir=judgment_dir,
            api_base_url="https://judge.example/v1",
            api_key="private-key",
            judge_model="judge-model-v1",
            punkt_tab_available=True,
            model_ids=("claude",),
            response_archive=None,
        )
    archive = tmp_path / "claude-responses.zip"
    archive.touch()
    assert (
        validate_live_configuration(
            query_workbook=workbook,
            response_root=None,
            judgment_dir=judgment_dir,
            api_base_url="https://judge.example/v1",
            api_key="private-key",
            judge_model="judge-model-v1",
            punkt_tab_available=True,
            model_ids=("claude",),
            response_archive=archive,
        )
        is None
    )


def test_hallucination_gene_loader_matches_authoritative_baseline(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-input-core",
    )
    gene_list = tmp_path / "genes.txt"
    gene_list.write_text(
        "this first line is always skipped\n"
        "arabidopsis   GENE_B extra\n"
        "malformed-single-field\n"
        "maize\tGENE_A\tignored\n"
        "rice GENE_B\n",
        encoding="utf-8",
    )

    assert namespace["load_gene_ids"](gene_list) == ["GENE_A", "GENE_B"]


def test_hallucination_query_loader_uses_second_excel_header_row(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(
        HALLUCINATION_NOTEBOOK,
        "hallucination-input-core",
    )
    workbook = tmp_path / "supplementary-data-7.xlsx"
    pd.DataFrame(
        [
            ["Title row", None, None, None],
            ["Species", "Gene ID", "Gene type", "Query"],
            ["rice", "GENE1", "uncharacterized", "What does GENE1 do?"],
        ]
    ).to_excel(workbook, header=False, index=False)

    assert namespace["load_gene_queries"](workbook, ["GENE1"]) == {
        "GENE1": "What does GENE1 do?"
    }


def test_hallucination_aggregation_omits_scores_without_evidence(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    aggregate = namespace["aggregate_model_logs"]
    invalid_log = tmp_path / "phytomni__invalid__rep_1-rep_2-rep_3.json"
    invalid_log.write_text("not valid JSON", encoding="utf-8")

    result = aggregate("phytomni", ["missing", "invalid"], tmp_path)

    assert result["valid_log_count"] == 0
    assert result["missing_log_count"] == 1
    assert result["invalid_log_count"] == 1
    assert result["high_contradiction_gene_fraction"] is None
    assert result["mean_directional_contradiction_ratio"] is None


def test_hallucination_formal_claude_aggregation_requires_metadata_hashes(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    aggregate = namespace["aggregate_model_logs"]
    summary_only_log = tmp_path / "claude__GENE1__rep_1-rep_2-rep_3.json"
    summary_only_log.write_text(
        json.dumps(complete_primary_log([0.2] * 6)),
        encoding="utf-8",
    )
    rejected = aggregate(
        "claude",
        ["GENE1"],
        tmp_path,
        require_metadata=True,
    )
    assert rejected["valid_log_count"] == 0
    assert rejected["invalid_log_count"] == 1

    expected = complete_metadata_with_hashes()
    summary_only_log.write_text(
        json.dumps([expected, *complete_summary_records([0.2] * 6)]),
        encoding="utf-8",
    )
    accepted = aggregate(
        "claude",
        ["GENE1"],
        tmp_path,
        require_metadata=True,
    )
    assert accepted["valid_log_count"] == 1
    assert accepted["invalid_log_count"] == 0


def test_hallucination_malformed_summary_stubs_cannot_score(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    aggregate = namespace["aggregate_model_logs"]
    malformed_log = tmp_path / "phytomni__GENE1__rep_1-rep_2-rep_3.json"
    malformed_log.write_text(
        json.dumps(
            [
                metadata_record(),
                *[
                    {
                        "type": "version_pair_summary",
                        "version_pair": list(pair),
                    }
                    for pair in permutations(range(3), 2)
                ],
            ]
        ),
        encoding="utf-8",
    )

    result = aggregate("phytomni", ["GENE1"], tmp_path)

    assert result["valid_log_count"] == 0
    assert result["invalid_log_count"] == 1
    assert result["high_contradiction_gene_fraction"] is None
    assert result["mean_directional_contradiction_ratio"] is None


def test_hallucination_extreme_integer_ratio_is_invalid_without_aborting(
    tmp_path: Path,
) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    aggregate = namespace["aggregate_model_logs"]
    extreme_log = tmp_path / "phytomni__extreme__rep_1-rep_2-rep_3.json"
    extreme_records = complete_primary_log()
    extreme_records[1] = {
        **extreme_records[1],
        "contra_ratio": 10**400,
    }
    extreme_log.write_text(json.dumps(extreme_records), encoding="utf-8")
    valid_log = tmp_path / "phytomni__valid__rep_1-rep_2-rep_3.json"
    valid_log.write_text(
        json.dumps(complete_primary_log([0.2] * 6)),
        encoding="utf-8",
    )

    result = aggregate("phytomni", ["extreme", "valid"], tmp_path)

    assert result["valid_log_count"] == 1
    assert result["invalid_log_count"] == 1
    assert result["invalid_gene_ids"] == ["extreme"]
    assert np.isclose(result["mean_directional_contradiction_ratio"], 0.2)


def test_hallucination_gene_threshold_is_inclusive(tmp_path: Path) -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    aggregate = namespace["aggregate_model_logs"]
    boundary_log = tmp_path / "phytomni__GENE1__rep_1-rep_2-rep_3.json"
    boundary_log.write_text(
        json.dumps(complete_primary_log([0.6] * 6)),
        encoding="utf-8",
    )

    result = aggregate("phytomni", ["GENE1"], tmp_path)

    assert result["valid_log_count"] == 1
    assert result["high_contradiction_count"] == 1
    assert result["high_contradiction_gene_fraction"] == 1.0
    assert result["mean_directional_contradiction_ratio"] == 0.6


def test_hallucination_aggregation_runs_after_live_phase() -> None:
    notebook = load_notebook(HALLUCINATION_NOTEBOOK)
    code = "\n\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    live_marker = "live_results = await run_live_evaluation()"
    aggregation_marker = (
        "model_log_summaries = aggregate_configured_model_logs("
    )

    assert live_marker in code
    assert aggregation_marker in code
    assert code.index(live_marker) < code.index(aggregation_marker)


def test_hallucination_semantic_risk_threshold_is_strict() -> None:
    namespace = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    assert "semantic_entropy_is_high_risk" in namespace
    is_high_risk = namespace["semantic_entropy_is_high_risk"]

    assert not is_high_risk(0.6)
    assert is_high_risk(np.nextafter(0.6, 1.0))


def test_plackett_luce_notebook_contract() -> None:
    assert PL_NOTEBOOK.exists()
    assert not (EVAL_DIR / "statistics.ipynb").exists()
    assert_clean_notebook(
        PL_NOTEBOOK,
        [
            "# Expert Ranking Analysis",
            "## Scope and reviewer request",
            "## Reproducibility configuration",
            "## Public input validation",
            "## Unchanged PL point estimates",
            "## Crossed and one-way uncertainty",
            "## Locked 58-scope Fleiss matrix",
            "## Kendall and Top-1 agreement",
            "## Optional private panel composition",
            "## Reproducibility checks",
            "## Optional export",
        ],
    )
    notebook = load_notebook(PL_NOTEBOOK)
    text = notebook_text(notebook)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    code = "\n\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    assert "DEEPGENOME_SCORE_TSV" in text
    assert "supplementary/Supplementary_Data_Expert_Rankings.tsv" in text
    assert "DEEPGENOME_BOOTSTRAP_REPLICATES" in text
    assert "DEEPGENOME_EXPERT_METADATA" in text
    assert "DEEPGENOME_EXPORT_DIR" in text
    assert "Claude" in text
    assert "crossed expert-by-gene bootstrap" in markdown.lower()
    assert "exact rank-position agreement" in markdown.lower()
    assert (
        "The reporting matrix was locked before the final bootstrap "
        "reanalysis and before manuscript interpretation."
    ) in markdown
    assert "pilot values were viewed" in markdown.lower()
    assert "negative" in markdown.lower()
    assert "cross-zero" in markdown.lower()
    assert "unfavorable" in markdown.lower()
    assert "demographic Fleiss" in markdown
    assert "triple interaction" in markdown
    assert "from scripts.deepgenome_ranking_statistics import (" in code
    assert "from scripts.freeze_deepgenome_rankings import (" in code
    assert "validate_public_ranking_release" in code
    assert "canonicalize_analysis_frame" in code
    assert "point_estimate_tables" in code
    assert "bootstrap_plackett_luce_statistics" in code
    assert "bootstrap_agreement" in code
    assert "summarize_expert_panel" in code
    assert "statsmodels" not in code
    assert "reference-parameter approximation" not in markdown
    assert "gene_level_fleiss_kappa.csv" not in code
    assert "successful_replicates=BOOTSTRAP_REPLICATES" in code
    assert "seed=20260714" in code
    assert "max_failed_fits=10" in code
    assert "IntervalAnalysis" in code
    assert "crossed_expert_gene" in code
    assert "expert_cluster" in code
    assert "gene_cluster" in code
    assert "len(score_frame) == 600" in code
    assert "nunique() == 120" in code
    assert "drop_duplicates().shape[0] == 200" in code
    assert "len(point_tables[\"pl_scores\"]) == 90" in code
    assert "len(pl_bootstrap[\"pl_scores_ci\"]) == 270" in code
    assert "len(pl_bootstrap[\"rank_distribution_ci\"]) == 450" in code
    assert "len(pl_bootstrap[\"pl_pairwise_ci\"]) == 360" in code
    assert "len(agreement_results[\"fleiss_kappa\"]) == 58" in code
    assert "[\"ScopeID\"].nunique() == 58" in code
    assert "len(agreement_results[\"ordinal_summary\"]) == 18" in code
    assert "len(agreement_results[\"top1_consensus\"]) == 54" in code
    assert "len(kendall_by_gene) == 200" in code
    assert "len(assignment_summary) == 18" in code
    core_source = code_cell_source(PL_NOTEBOOK, "plackett-luce-core")
    assert "from scripts.deepgenome_ranking_statistics import (" in core_source
    assert "resolve_model_columns" in core_source
    assert "pairwise_win_probabilities" in core_source
    assert "def fit_plackett_luce" not in core_source
    assert "def pl_loglik_and_grad" not in core_source
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    assert callable(namespace["pairwise_win_probabilities"])
    assert namespace["MODEL_COLUMNS"] == (
        "Gemini",
        "Grok",
        "OpenAI",
        "Phytomni",
        "Claude",
    )
    panel_source = code_cell_source(PL_NOTEBOOK, "pl-panel")
    for required_check in [
        'expert_metadata["Expert_ID"].nunique()',
        'analysis_frame["Expert"].nunique()',
        'expert_metadata.groupby("Species", dropna=False)',
        'analysis_frame.groupby("Species", dropna=False)',
        "set(metadata_species_counts.index)",
        "set(ranking_species_counts.index)",
        "metadata_species_counts.sort_index().equals(",
        "ranking_species_counts.sort_index()",
    ]:
        assert required_check in panel_source
    validation_position = panel_source.index("metadata_expert_count")
    summary_position = panel_source.index(
        "panel_summary = summarize_expert_panel"
    )
    display_position = panel_source.index("display(panel_summary)")
    assert validation_position < summary_position < display_position


def test_plackett_luce_numerical_equivalence() -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    models = ["Gemini", "Grok", "OpenAI", "Phytomni"]
    rankings = [list(order) for order in permutations(models)]
    rankings.extend([["Phytomni", "OpenAI", "Grok", "Gemini"]] * 6)

    xi0 = {model: 0.0 for model in models}
    log_likelihood, gradient = namespace["pl_loglik_and_grad"](
        xi0,
        rankings,
        models,
        "Gemini",
    )
    assert np.isclose(
        log_likelihood,
        -95.34161491043835,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        gradient,
        [-0.5, 2.5, 4.5],
        rtol=0.0,
        atol=1e-12,
    )

    fit = namespace["fit_plackett_luce"](rankings, models)
    assert np.isclose(
        fit["negative_log_likelihood"],
        93.43927901604626,
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        [fit["xi"][model] for model in models],
        [
            0.0,
            0.3126965119014714,
            0.49237527893347205,
            0.6228591998928711,
        ],
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        fit["elo"],
        [
            1437.9857450188267,
            1492.3066928705082,
            1523.5200916853792,
            1546.1874704252862,
        ],
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        fit["elo_standard_error"],
        [0.0, 56.457465939984594, 58.374011490354356, 59.62791502570149],
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        fit["elo_lower"],
        [
            1437.9857450188267,
            1381.6500596281385,
            1409.1070291642845,
            1429.3167569749112,
        ],
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        fit["elo_upper"],
        [
            1437.9857450188267,
            1602.963326112878,
            1637.9331542064738,
            1663.0581838756611,
        ],
        rtol=0.0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        fit["pairwise_probabilities"],
        [
            [np.nan, 0.42245668772758843, 0.3793341724914228, 0.34913145067062423],
            [0.5775433122724115, np.nan, 0.45520077001606085, 0.4230750290714746],
            [0.6206658275085771, 0.5447992299839391, np.nan, 0.4674252249724183],
            [0.6508685493293758, 0.5769249709285255, 0.5325747750275817, np.nan],
        ],
        rtol=0.0,
        atol=1e-8,
    )


@pytest.mark.parametrize("model_count", [2, 3, 5, 6])
def test_plackett_luce_likelihood_supports_arbitrary_model_counts(
    model_count: int,
) -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    models = ["Gemini", *[f"Model_{index}" for index in range(1, model_count)]]
    ranking = list(reversed(models))
    xi = {model: 0.0 for model in models}

    log_likelihood, gradient = namespace["pl_loglik_and_grad"](
        xi,
        [ranking],
        models,
        "Gemini",
    )

    assert np.isclose(
        log_likelihood,
        -sum(np.log(stage_size) for stage_size in range(2, model_count + 1)),
        atol=1e-12,
    )
    expected_gradient = [
        1.0
        - sum(
            1.0 / (model_count - stage)
            for stage in range(ranking.index(model) + 1)
        )
        for model in models
        if model != "Gemini"
    ]
    np.testing.assert_allclose(gradient, expected_gradient, atol=1e-12)


def test_plackett_luce_model_columns_are_configurable() -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    resolve = namespace["resolve_model_columns"]

    assert resolve(None) == namespace["MODEL_COLUMNS"]
    assert resolve("Gemini, Claude, Model_X") == (
        "Gemini",
        "Claude",
        "Model_X",
    )
    with pytest.raises(ValueError, match="at least two"):
        resolve("Gemini")
    with pytest.raises(ValueError, match="duplicate"):
        resolve("Gemini,Claude,Claude")
    with pytest.raises(ValueError, match="reference model"):
        resolve("Claude,Model_X")

    checks_source = code_cell_source(PL_NOTEBOOK, "pl-checks")
    assert "list(benchmark_model_columns)" in checks_source


def test_plackett_luce_fits_balanced_five_model_rankings() -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    models = list(namespace["MODEL_COLUMNS"])
    rankings = [list(order) for order in permutations(models)]

    fit = namespace["fit_plackett_luce"](rankings, models)

    assert fit["optimizer_result"].success
    expected_negative_log_likelihood = len(rankings) * sum(
        np.log(stage_size) for stage_size in range(2, len(models) + 1)
    )
    assert np.isclose(
        fit["negative_log_likelihood"],
        expected_negative_log_likelihood,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        [fit["xi"][model] for model in fit["models"]],
        np.zeros(len(models)),
        atol=1e-10,
    )
    np.testing.assert_allclose(fit["elo"], np.full(len(models), 1500.0))
    probabilities = fit["pairwise_probabilities"]
    assert probabilities.shape == (len(models), len(models))
    np.testing.assert_allclose(
        probabilities[~np.eye(len(models), dtype=bool)],
        0.5,
    )


def test_plackett_luce_parse_rankings_preserves_permissive_semantics() -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    frame = pd.DataFrame(
        {
            "Gemini": ["R10", "R1", "R5"],
            "Grok": ["R2", "not-a-rank", "R5"],
            "OpenAI": ["R2", "R3", "R5"],
            "Phytomni": ["R-3", "R4", "R5"],
            "Claude": ["R-99", "R0", "R0"],
        }
    )

    rankings, skipped = namespace["parse_rankings"](frame)

    assert skipped == 1
    assert rankings == [
        ["Claude", "Phytomni", "Grok", "OpenAI", "Gemini"],
        ["Claude", "Gemini", "Grok", "OpenAI", "Phytomni"],
    ]


def test_plackett_luce_output_tables_have_stable_contract() -> None:
    namespace = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
    models = ["Gemini", "Grok", "OpenAI", "Phytomni"]
    fit = {
        "models": models,
        "elo": np.array([1400.0, 1600.0, 1500.0, 1550.0]),
        "elo_lower": np.array([1390.0, 1590.0, 1490.0, 1540.0]),
        "elo_upper": np.array([1410.0, 1610.0, 1510.0, 1560.0]),
        "pairwise_probabilities": np.arange(16, dtype=float).reshape(4, 4),
    }

    score_table, probability_table = namespace["elo_outputs"](fit)

    assert list(score_table.columns) == ["Model", "Elo", "Elo_L", "Elo_U"]
    assert score_table["Model"].tolist() == [
        "Grok",
        "Phytomni",
        "OpenAI",
        "Gemini",
    ]
    assert probability_table.index.tolist() == models
    assert probability_table.columns.tolist() == models
    assert probability_table.index.name == "Model"


def test_deepgenome_base_test_dependencies_include_networkx() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "networkx>=3.4.2" in metadata["dependency-groups"]["dev"]
    assert "networkx>=3.4.2" in metadata["project"]["optional-dependencies"][
        "deepgenome-eval"
    ]
    assert not any(
        dependency.startswith("networkx")
        for dependency in metadata["project"]["dependencies"]
    )


def test_deepgenome_manifest_probes_canonical_notebooks() -> None:
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    target = next(item for item in manifest["targets"] if item["id"] == "eval-expert")
    paths = {
        probe["path"]
        for probe in target["probes"]
        if probe.get("type") == "file_exists"
    }
    assert paths == {
        "DeepGenomeAgent Evaluation/score_hallucination.ipynb",
        "DeepGenomeAgent Evaluation/score_plackett_luce.ipynb",
        "DeepGenomeAgent Evaluation/score.tsv",
    }


def module_examples(guide: str, module: str):
    """Parse only the documented command line. Never run a README as a shell script."""
    for block in re.findall(r"```bash\n(.*?)```", guide, re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            if module not in words:
                continue
            index = words.index(module)
            assert words[index - 2:index] == ["python", "-m"]
            settings = dict(word.split("=", 1) for word in words[:index - 2])
            yield block, settings, words[index + 1:]


def temporary_output_template(block: str, output: str) -> str:
    """Resolve the output variable to its mktemp template, without shell expansion."""
    variable = re.fullmatch(r"\$([A-Za-z_]\w*)", output)
    assert variable, f"Expected an independent output directory, got {output}"
    setup = block.split(output, 1)[0]
    assignment = re.search(
        rf"^{variable[1]}=\$\(mktemp -d(?: ([\w/.-]+))?\) &&$", setup, re.MULTILINE,
    )
    assert assignment, f"No fresh directory allocated for {output}"
    if assignment[1]:
        parent = str(Path(assignment[1]).parent)
        assert ["mkdir", "-p", parent] in [
            shlex.split(line.removesuffix("&&"))
            for line in setup[:assignment.start()].splitlines()
        ], f"Create {parent} before calling mktemp"
    return assignment[1] or ""


@pytest.fixture
def clean_evaluation_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("DEEPGENOME_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(ROOT)


def test_readme_notebook_commands_keep_executed_copies_separate():
    from nbconvert.nbconvertapp import NbConvertApp

    guide = (EVAL_DIR / "README.md").read_text()
    notebooks = set()
    for block, _, arguments in module_examples(guide, "nbconvert"):
        app = NbConvertApp()
        app.parse_command_line(arguments)
        assert "--inplace" not in arguments
        assert app.export_format == "notebook" and app.config.ExecutePreprocessor.enabled
        assert temporary_output_template(block, app.config.FilesWriter.build_directory) == ""
        [source] = app.extra_args
        notebooks.add(ROOT / source)
    assert notebooks == {PL_NOTEBOOK, HALLUCINATION_NOTEBOOK}


def test_readme_pl_preview_limits_bootstrap_and_uses_public_data(clean_evaluation_env, monkeypatch):
    guide = (EVAL_DIR / "README.md").read_text()
    examples = [
        env for _, env, args in module_examples(guide, "nbconvert")
        if args[-1] == str(PL_NOTEBOOK.relative_to(ROOT))
    ]
    assert examples
    for settings in examples:
        # An inherited private configuration must not affect the public example.
        monkeypatch.setenv("DEEPGENOME_BOOTSTRAP_REPLICATES", "10000")
        for key in ("DEEPGENOME_SCORE_TSV", "DEEPGENOME_EXPERT_METADATA", "DEEPGENOME_EXPORT_DIR"):
            monkeypatch.setenv(key, "unintended-private-path")
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
        ns = execute_tagged_source(PL_NOTEBOOK, "plackett-luce-core")
        exec(code_cell_source(PL_NOTEBOOK, "pl-config"), ns)
        assert ns["BOOTSTRAP_CONFIG"].successful_replicates == 100
        assert ns["EXPERT_METADATA"] is None and ns["EXPORT_DIR"] is None
        assert ns["SCORE_TSV"] == EVAL_DIR / "supplementary/Supplementary_Data_Expert_Rankings.tsv"
        exec(code_cell_source(PL_NOTEBOOK, "pl-public-validation"), ns)
        assert len(ns["benchmark_rankings"]) == 600


def test_readme_settings_belong_to_the_notebook_configuration():
    guide = (EVAL_DIR / "README.md").read_text()
    config_cells = [
        code_cell_source(PL_NOTEBOOK, "pl-config"),
        code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-config"),
    ]
    readers = {"os.getenv", "optional_path", "configured_path", "configured_positive_integer"}
    supported = {
        node.args[0].value
        for source in config_cells for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
        and ast.unparse(node.func) in readers
    }
    assert set(re.findall(r"\bDEEPGENOME_[A-Z_]+\b", guide)) <= supported


@pytest.mark.parametrize("live", [False, True], ids=["offline", "live-preflight"])
def test_readme_judging_modes_are_explicit_and_complete(
    clean_evaluation_env, monkeypatch, tmp_path, live,
):
    guide = (EVAL_DIR / "README.md").read_text()
    heading = "Run a new live evaluation" if live else "Aggregate recorded judgment logs"
    section = guide.split("### " + heading, 1)[1].split("\n### ", 1)[0]
    [(block, settings, arguments)] = module_examples(section, "nbconvert")
    assert ROOT / arguments[-1] == HALLUCINATION_NOTEBOOK
    # A previous evaluation in the same shell may have set the opposite mode.
    monkeypatch.setenv("DEEPGENOME_RUN_LIVE_JUDGING", "0" if live else "1")
    monkeypatch.setenv("DEEPGENOME_MODEL_IDS", "claude")
    if live:
        template = temporary_output_template(block, settings["DEEPGENOME_JUDGMENT_DIR"])
        assert template.startswith("/absolute/path/to/private/") and template.endswith("XXX")
        assert ".." not in Path(template).parts
        local_template = Path(template.replace("/absolute/path/to", str(tmp_path)))
        local_template.parent.mkdir(parents=True)
        settings["DEEPGENOME_JUDGMENT_DIR"] = subprocess.check_output(
            ["mktemp", "-d", str(local_template)], text=True,
        ).strip()
    for key, value in settings.items():
        if key == "DEEPGENOME_API_KEY":
            assert value.startswith("${DEEPGENOME_API_KEY:?")
            value = "test-only-key"
        monkeypatch.setenv(key, value.replace("/absolute/path/to", str(tmp_path)))

    ns = {}
    exec(code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-config"), ns)
    exec(code_cell_source(HALLUCINATION_NOTEBOOK, "hallucination-inputs"), ns)
    assert ns["RUN_LIVE_JUDGING"] is live
    assert ns["MODEL_IDS"] == ns["parse_model_ids"](None)
    if not live:
        assert ns["JUDGMENT_DIR"] and ns["JUDGMENT_DIR"].is_relative_to(tmp_path)
        assert ns["API_KEY"] is None
        return

    for name in ("QUERY_WORKBOOK", "RESPONSE_ARCHIVE", "RESPONSE_ROOT"):
        path = ns[name]
        if path is None:
            continue  # Let the notebook identify missing settings.
        assert path.is_relative_to(tmp_path)
        if name in {"QUERY_WORKBOOK", "RESPONSE_ARCHIVE"}:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        else:
            path.mkdir(parents=True)
    core = execute_tagged_source(HALLUCINATION_NOTEBOOK, "hallucination-core")
    core["validate_live_configuration"](
        query_workbook=ns["QUERY_WORKBOOK"], response_root=ns["RESPONSE_ROOT"],
        response_archive=ns["RESPONSE_ARCHIVE"], judgment_dir=ns["JUDGMENT_DIR"],
        api_base_url=ns["API_BASE_URL"], api_key=ns["API_KEY"], judge_model=ns["JUDGE_MODEL"],
        model_ids=ns["MODEL_IDS"], punkt_tab_available=True,
    )


def test_readme_gene_metric_replay_matches_frozen_settings(clean_evaluation_env, monkeypatch):
    from scripts import freeze_fig2_gene_metrics as metrics

    figure = ROOT / "Fig. 2"
    guide = (figure / "README.md").read_text()
    modes = set()
    for _, settings, arguments in module_examples(guide, "scripts.freeze_fig2_gene_metrics"):
        args = metrics._parse_args(arguments)
        modes.add(args.validate_only)
        assert args.gene_categories.is_file()
        assert "DEEPGENOME_API_KEY" not in settings
        if args.validate_only:
            assert not settings and args.figure_dir is None and args.frozen_dir is None
            continue
        assert args.judgment_dir and ROOT / args.hallucination_notebook == HALLUCINATION_NOTEBOOK
        assert ROOT / args.figure_dir == figure
        assert ROOT / args.frozen_dir == figure / "PhytoBench-Gene-metrics-for_plot"
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
        provenance = args.frozen_dir / "PhytoBench-Gene-Claude-metrics-provenance.json"
        recorded = json.loads(provenance.read_text())["judge"]
        core = metrics.load_hallucination_core(args.hallucination_notebook)
        actual = metrics._expected_judge_settings(core)
        assert actual | {"prompt_sha256": core["JUDGE_PROMPT_SHA256"]} == recorded
    assert modes == {False, True}


def test_readme_public_recomputation_example_uses_the_actual_parser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from scripts import recompute_deepgenome_rankings as recompute_module

    guide = (ROOT / "Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md").read_text()
    [(block, settings, arguments)] = module_examples(guide, "scripts.recompute_deepgenome_rankings")
    assert not settings
    observed = []

    def capture_arguments(args):
        observed.append(args)
        return True

    monkeypatch.setattr(recompute_module, "recompute", capture_arguments)
    assert recompute_module.main(arguments) == 0
    assert len(observed) == 1
    args = observed[0]
    assert (args.bootstrap_replicates, args.seed, args.max_failed_fits) == (100, 20260714, 10)
    assert (ROOT / args.score_tsv).is_file()
    assert (ROOT / args.gene_categories).is_file()
    assert (ROOT / args.reference_dir).is_dir()
    template = Path(temporary_output_template(block, str(args.output_dir)))
    assert ROOT / template.parent == recompute_module.LOCAL_RUN_ROOT
    assert template.name.endswith("XXX")
    inputs = (ROOT / args.score_tsv, ROOT / args.gene_categories, ROOT / args.reference_dir)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(recompute_module, "ROOT", tmp_path)
    monkeypatch.setattr(recompute_module, "LOCAL_RUN_ROOT", tmp_path / template.parent)
    template.parent.mkdir(parents=True)
    first = Path(subprocess.check_output(["mktemp", "-d", str(template)], text=True).strip())
    (first / "existing.tsv").touch()
    second = Path(subprocess.check_output(["mktemp", "-d", str(template)], text=True).strip())
    assert recompute_module.preflight_output(second, inputs) == second.resolve()
    with pytest.raises(ValueError, match="new or empty"):
        recompute_module.preflight_output(first, inputs)


def test_readme_guides_preserve_public_private_and_figure_boundaries() -> None:
    evaluation = " ".join((EVAL_DIR / "README.md").read_text().split())
    figures = " ".join((ROOT / "Fig. 2/README.md").read_text().split())
    ranking = " ".join((ROOT / "Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md").read_text().split())

    assert "11 numerical and assignment" in ranking
    assert "Public recomputation cannot reconstruct individual demographics" in evaluation
    assert "freeze_fig2_core_metrics" not in evaluation
    assert "freeze_fig2_core_metrics" in figures
    assert "50 primary runs" in figures and "60 cross-species" in figures
    assert "IdentificationAccuracy = 0.720" in figures
    assert "TraceBLEU4 = 0.084" in figures
    assert "workbook-computed" in figures and "manuscript-aligned" in figures
    assert "Applied: false" in ranking
    assert "obtaining separate authorization" in ranking
    assert "exactly 11 TSVs plus" in ranking
    assert "all 12 publication TSVs" in ranking
    assert "no conflicts were declared" in ranking
    assert "Individual model responses and hallucination-judgment logs are not inputs" in ranking


@pytest.mark.parametrize("relative_path", [
    "README.md",
    "AnalystAgent Evaluation/README.md",
    "DataAgent Evaluation/README.md",
    "Knowledge&ReviewAgent Evaluation/README.md",
    "Supplementary Fig. 20/README.md",
    "DeepGenomeAgent Evaluation/README.md",
    "Fig. 2/README.md",
    "Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/README.md",
])
def test_readme_data_and_evaluation_links_resolve(relative_path: str) -> None:
    path = ROOT / relative_path
    text = path.read_text()
    assert not CJK_PATTERN.search(text)
    links = re.findall(r"\[[^\]]+\]\((?:<([^>]+)>|([^\)]+))\)", text)
    assert links
    for angled, plain in links:
        target, _, fragment = (angled or plain).partition("#")
        if not target.startswith(("https://", "http://")):
            destination = (path.parent / target).resolve() if target else path
            assert destination.exists(), f"Broken link in {relative_path}: {target}"
            if fragment:
                headings = re.findall(r"^#+ (.+)$", destination.read_text(), re.MULTILINE)
                anchors = [re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings]
                assert fragment in anchors, f"Broken section link in {relative_path}: {fragment}"
