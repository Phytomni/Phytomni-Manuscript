"""Offline tests for content-addressed RAG caching and prompt retention."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
from unittest.mock import Mock, patch

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(autouse=True)
def add_src(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC))
    for name in list(os.environ):
        if name.startswith(("DATAAGENT_", "LANGCHAIN_", "LANGSMITH_", "OPENAI_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("Unexpected network access"))


def _fake_post_factory(prefix=""):
    def fake_post(url, body, config):
        response = Mock()
        response.raise_for_status = Mock()
        response.json.return_value = {
            "result": f"{prefix}{body['repo_id']}-{body['content']}-p{body['page_num']}x{body['page_size']}"
        }
        return response

    return fake_post


def test_cache_uses_question_and_snapshot_not_row(tmp_path):
    from rag import rag_run

    def run(row, question, repo, snapshot="snap-1"):
        cfg = {
            "RAG_REPO_ID": repo,
            "RAG_URL": "https://rag.invalid/private-endpoint",
            "RAG_INDEX_SNAPSHOT": snapshot,
        }
        return rag_run.get_rag({row: question}, tmp_path, cfg)[0]

    with patch.object(rag_run, "post", side_effect=_fake_post_factory()) as transport, patch.object(
        rag_run, "format_search_result", lambda m: m["result"]
    ):
        cases = [(0, "Q1", "R1"), (0, "Q2", "R1"), (0, "Q2", "R2"), (1, "Q2", "R2")]
        outputs = [run(*case) for case in cases]
        assert outputs == ["R1-Q1-p1x30", "R1-Q2-p1x30", "R2-Q2-p1x30", "R2-Q2-p1x30"]
        assert transport.call_count == 3

        switched = run(1, "Q2", "R2", snapshot="snap-2")
        assert switched == "R2-Q2-p1x30"
        assert transport.call_count == 4

    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 4
    for path in cache_files:
        text = path.read_text(encoding="utf-8")
        assert "rag.invalid" not in text and "private-endpoint" not in text


def test_legacy_row_file_and_corrupt_or_mismatched_cache_are_misses(tmp_path):
    from rag import rag_run

    legacy = tmp_path / "0.txt"
    legacy.write_text(json.dumps({"result": "LEGACY-STALE"}), encoding="utf-8-sig")

    cfg = {"RAG_REPO_ID": "R1", "RAG_URL": "https://rag.invalid/q", "RAG_INDEX_SNAPSHOT": "snap-1"}
    with patch.object(rag_run, "post", side_effect=_fake_post_factory()) as transport, patch.object(
        rag_run, "format_search_result", lambda m: m["result"]
    ):
        contexts, records = rag_run.get_rag_with_records({0: "Q1"}, tmp_path, cfg)
        assert contexts == ["R1-Q1-p1x30"]
        assert records[0]["cache_status"] == "miss"
        assert transport.call_count == 1
        assert json.loads(legacy.read_text(encoding="utf-8-sig")) == {"result": "LEGACY-STALE"}

        cache_path = tmp_path / f"{records[0]['cache_key']}.json"
        cache_path.write_text("{corrupt", encoding="utf-8")
        contexts2, records2 = rag_run.get_rag_with_records({0: "Q1"}, tmp_path, cfg)
        assert contexts2 == ["R1-Q1-p1x30"]
        assert records2[0]["cache_status"] == "corrupt_miss"
        assert transport.call_count == 2

        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        payload["metadata"]["repo_id"] = "WRONG"
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        contexts3, records3 = rag_run.get_rag_with_records({0: "Q1"}, tmp_path, cfg)
        assert contexts3 == ["R1-Q1-p1x30"]
        assert records3[0]["cache_status"] == "corrupt_miss"
        assert transport.call_count == 3


def test_unsnapshotted_cache_reuses_within_run_id_and_isolates_across_runs(tmp_path):
    from rag import rag_run

    base = {"RAG_REPO_ID": "R1", "RAG_URL": "https://rag.invalid/q"}
    with patch.object(rag_run, "post", side_effect=_fake_post_factory()) as transport, patch.object(
        rag_run, "format_search_result", lambda m: m["result"]
    ):
        rag_run.get_rag({0: "Q1"}, tmp_path, base | {"RUN_ID": "run-a"})
        rag_run.get_rag({1: "Q1"}, tmp_path, base | {"RUN_ID": "run-a"})
        assert transport.call_count == 1

        rag_run.get_rag({1: "Q1"}, tmp_path, base | {"RUN_ID": "run-b"})
        assert transport.call_count == 2

        rag_run.get_rag({0: "Q1"}, tmp_path, base)
        rag_run.get_rag({0: "Q1"}, tmp_path, base)
        assert transport.call_count == 4


def test_service_alias_and_pagination_affect_cache_key_and_invalid_response_not_cached(tmp_path):
    from rag import rag_run
    from utils import EvaluationError

    cfg = {
        "RAG_REPO_ID": "R1",
        "RAG_URL": "https://rag.invalid/q",
        "RAG_INDEX_SNAPSHOT": "snap-1",
        "RAG_SERVICE_ALIAS": "svc-a",
        "RAG_PAGE_NUM": 1,
        "RAG_PAGE_SIZE": 30,
    }
    with patch.object(rag_run, "post", side_effect=_fake_post_factory()) as transport, patch.object(
        rag_run, "format_search_result", lambda m: m["result"]
    ):
        rag_run.get_rag({0: "Q1"}, tmp_path, cfg)
        rag_run.get_rag({0: "Q1"}, tmp_path, cfg | {"RAG_SERVICE_ALIAS": "svc-b"})
        rag_run.get_rag({0: "Q1"}, tmp_path, cfg | {"RAG_PAGE_SIZE": 10})
        rag_run.get_rag({0: "Q1"}, tmp_path, cfg | {"RAG_PAGE_NUM": 2})
        no_alias = {k: v for k, v in cfg.items() if k != "RAG_SERVICE_ALIAS"}
        rag_run.get_rag({0: "Q1"}, tmp_path, no_alias | {"RAG_URL": "https://rag-a.invalid/q"})
        rag_run.get_rag({0: "Q1"}, tmp_path, no_alias | {"RAG_URL": "https://rag-b.invalid/q"})
        assert transport.call_count == 6

    bad_dir = tmp_path / "bad_resp"
    bad_response = Mock()
    bad_response.raise_for_status = Mock()
    bad_response.json.return_value = {"unexpected": True}
    with patch.object(rag_run, "post", return_value=bad_response):
        contexts, records = rag_run.get_rag_with_records({0: "Q1"}, bad_dir, cfg)
        assert contexts == ["Failure"]
        assert records[0]["cache_status"] == "failure"
        assert list(bad_dir.glob("*.json")) == []

    with patch.object(rag_run, "post", side_effect=EvaluationError("Service denied")):
        with pytest.raises(EvaluationError, match="Service denied"):
            rag_run.get_rag({0: "Q1"}, bad_dir, cfg)


def test_rewrite_preserves_50_plus_1_prompt_batches_manifest_and_legacy_file(tmp_path):
    from langchain_core.prompts import PromptTemplate
    from rag import rag_run
    import rewrite as rewrite_mod

    folder = tmp_path / "output" / "Sheet1" / "Optimized"
    folder.mkdir(parents=True)
    legacy_prompt = folder / "prompt-with-rag.xlsx"
    legacy_prompt.write_text("legacy-preserved", encoding="utf-8")

    data = pd.DataFrame({"Number": list(range(51)), "Question": [f"Q{i}" for i in range(51)]})
    template = PromptTemplate.from_template("ask {{question}} {{rag_info}}", template_format="jinja2")
    cfg = {
        "LLM_MODEL": "example",
        "RAG_REPO_ID": "R1",
        "RAG_URL": "https://rag.invalid/q",
        "RAG_INDEX_SNAPSHOT": "snap-1",
        "RUN_ID": "run-51",
    }

    with patch.object(rag_run, "post", side_effect=_fake_post_factory()), patch.object(
        rag_run, "format_search_result", lambda m: m["result"]
    ), patch.object(
        rewrite_mod, "fetch_content", side_effect=lambda client, model, prompt: "ans " + prompt.split()[1]
    ):
        out = rewrite_mod.rewrite(data, template, Mock(), cfg, folder, "with-rag")

    assert len(out) == 51
    assert list(out.columns) == ["Number", "Question", "Response", "prompt", "Rewrite_Result"]
    assert legacy_prompt.read_text(encoding="utf-8") == "legacy-preserved"

    prompt_dir = folder / "prompts" / "run-51" / "with-rag"
    batch_files = sorted(p.name for p in prompt_dir.glob("prompt-*.xlsx"))
    assert batch_files == ["prompt-0~50.xlsx", "prompt-50~51.xlsx"]
    combined = pd.concat([pd.read_excel(prompt_dir / name) for name in batch_files], ignore_index=True)
    assert combined["Number"].tolist() == list(range(51))
    assert combined["prompt"].tolist() == out["prompt"].tolist()

    manifest = pd.read_csv(prompt_dir / "manifest.tsv", sep="\t", dtype=str)
    assert list(manifest.columns) == [
        "row_order",
        "question_id",
        "batch_start",
        "prompt_file",
        "question_sha256",
        "rag_cache_key",
        "rag_status",
        "prompt_sha256",
        "rewrite_status",
        "rewrite_sha256",
    ]
    assert len(manifest) == 51
    assert manifest["row_order"].astype(int).tolist() == list(range(51))
    assert manifest["question_id"].astype(int).tolist() == list(range(51))
    assert manifest["batch_start"].astype(int).tolist() == [0] * 50 + [50]
    assert manifest["prompt_file"].tolist() == ["prompt-0~50.xlsx"] * 50 + ["prompt-50~51.xlsx"]
    assert manifest["rag_status"].tolist() == ["miss"] * 51
    assert manifest["rewrite_status"].tolist() == ["ok"] * 51
    assert manifest["rag_cache_key"].str.fullmatch(r"[0-9a-f]{64}").all()

    no_rag_template = PromptTemplate.from_template("ask {{question}}", template_format="jinja2")
    with patch.object(
        rewrite_mod, "fetch_content", side_effect=lambda client, model, prompt: "ans " + prompt.split()[1]
    ):
        rewrite_mod.rewrite(data.iloc[:2].copy(), no_rag_template, Mock(), cfg, folder, "no-rag")
    no_rag_manifest = pd.read_csv(
        folder / "prompts" / "run-51" / "no-rag" / "manifest.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    assert no_rag_manifest["rag_status"].tolist() == ["disabled", "disabled"]
    assert no_rag_manifest["rag_cache_key"].tolist() == ["", ""]


@pytest.mark.parametrize(
    "env_key,env_val",
    [
        ("DATAAGENT_RUN_ID", "../escape"),
        ("DATAAGENT_RUN_ID", "bad/run"),
        ("DATAAGENT_RAG_PAGE_NUM", "0"),
        ("DATAAGENT_RAG_PAGE_SIZE", "-5"),
        ("DATAAGENT_RAG_PAGE_SIZE", "abc"),
        ("DATAAGENT_RAG_INDEX_SNAPSHOT", "null"),
    ],
)
def test_invalid_optional_rewrite_settings_fail_check_config_offline(tmp_path, monkeypatch, env_key, env_val):
    import exp_rewrite

    (tmp_path / "src").mkdir()
    monkeypatch.chdir(tmp_path / "src")
    Path("prompt_template.yaml").write_text(
        "Optimized:\n  with-rag: '{{question}} {{rag_info}}'\nRaw:\n  with-rag: '{{question}} {{rag_info}}'\n"
    )
    for k, v in {
        "DATAAGENT_LLM_API_KEY": "private-example",
        "DATAAGENT_LLM_BASE_URL": "https://model.invalid/v1",
        "DATAAGENT_LLM_MODEL": "example",
        "DATAAGENT_RAG_URL": "https://rag.invalid/q",
        "DATAAGENT_RAG_REPO_ID": "repo",
        env_key: env_val,
    }.items():
        monkeypatch.setenv(k, v)
    assert exp_rewrite.main(["--with-rag", "--check-config"]) == 1
    assert not (tmp_path / "output").exists()


def test_rewrite_rejects_reusing_nonempty_prompt_dir_for_same_run_id_and_mode(tmp_path):
    from langchain_core.prompts import PromptTemplate
    import rewrite as rewrite_mod
    from utils import EvaluationError

    folder = tmp_path / "output" / "Sheet1" / "Optimized"
    folder.mkdir(parents=True)
    data = pd.DataFrame({"Number": [0, 1], "Question": ["Q0", "Q1"]})
    template = PromptTemplate.from_template("ask {{question}}", template_format="jinja2")
    cfg = {"LLM_MODEL": "example", "RUN_ID": "dup-run"}

    with patch.object(
        rewrite_mod, "fetch_content", side_effect=lambda client, model, prompt: "ans " + prompt.split()[1]
    ):
        rewrite_mod.rewrite(data, template, Mock(), cfg, folder, "no-rag")
        manifest_path = folder / "prompts" / "dup-run" / "no-rag" / "manifest.tsv"
        original_manifest = manifest_path.read_text(encoding="utf-8")

        with pytest.raises(EvaluationError, match="already exists"):
            rewrite_mod.rewrite(data.iloc[:1].copy(), template, Mock(), cfg, folder, "no-rag")
        assert manifest_path.read_text(encoding="utf-8") == original_manifest
