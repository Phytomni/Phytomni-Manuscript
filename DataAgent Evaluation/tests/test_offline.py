"""Exercise both entry points, replacing only the network boundary."""

import json
import os
from pathlib import Path
import socket

import httpx
import pandas as pd
import pytest
import requests

SRC = Path(__file__).resolve().parents[1] / "src"
LLM = dict(LLM_API_KEY="private-example", LLM_BASE_URL="https://model.invalid/v1", LLM_MODEL="example")
SQL = dict(IAM_URL="https://iam.invalid/token", IAM_USERNAME="tester", IAM_PASSWORD="password-example",
           IAM_DOMAIN="team", IAM_PROJECT="trial", NL2SQL_URL="https://sql.invalid/run",
           WORKSPACE_ID="work", SUBJECT_ID="subject")
RAG = dict(RAG_URL="https://rag.invalid/query", RAG_REPO_ID="repo")
TEMPLATE = """Optimized:
  no-rag: 'optimized {{question}}'
  with-rag: 'optimized {{question}} {{rag_info}}'
Raw:
  no-rag: 'raw {{question}}'
  with-rag: 'raw {{question}} {{rag_info}}'
"""


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SRC))
    (tmp_path / "src").mkdir()
    monkeypatch.chdir(tmp_path / "src")
    for name in list(os.environ):
        if name.startswith(("DATAAGENT_", "LANGCHAIN_", "LANGSMITH_", "OPENAI_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("Unexpected network access"))


def configure(monkeypatch, **items):
    for key, value in items.items():
        monkeypatch.setenv("DATAAGENT_" + key, value)


def test_import_and_preflight_are_offline_and_stage_specific(monkeypatch, capsys):
    import exp_nl2sql
    import exp_rewrite

    configure(monkeypatch, **SQL)
    assert exp_nl2sql.main(["--check-config"]) == 0
    assert exp_rewrite.main(["--check-config"]) == 1
    Path("prompt_template.yaml").write_text(TEMPLATE)
    configure(monkeypatch, **LLM)
    monkeypatch.delenv("DATAAGENT_IAM_PASSWORD")
    assert exp_rewrite.main(["--check-config"]) == 0
    assert exp_nl2sql.main(["--check-config"]) == 1
    assert exp_rewrite.main(["--with-rag", "--check-config"]) == 1
    configure(monkeypatch, **RAG)
    assert exp_rewrite.main(["--with-rag", "--check-config"]) == 0
    assert not Path("../output").exists() and not Path("../result").exists()
    captured = capsys.readouterr()
    assert "private-example" not in captured.out + captured.err


@pytest.mark.parametrize("bad", [dict(LLM_API_KEY=" "), dict(LLM_API_KEY="null"),
                                 dict(LLM_BASE_URL="http://model.invalid"),
                                 dict(LLM_BASE_URL="https://private-example@model.invalid"),
                                 dict(CA_BUNDLE="not-a-cert")])
def test_invalid_configuration_never_reaches_a_service(monkeypatch, bad, capsys):
    import exp_rewrite

    configure(monkeypatch, **(LLM | bad))
    Path("prompt_template.yaml").write_text(TEMPLATE)
    Path("not-a-cert").write_text("private-example")
    assert exp_rewrite.main(["--check-config"]) == 1
    out = capsys.readouterr()
    assert "private-example" not in out.out + out.err


@pytest.mark.parametrize("template", ["", "private-example: [", TEMPLATE.replace("{{question}}", "{{other}}"),
                                      TEMPLATE.replace("{{rag_info}}", ""), TEMPLATE.split("Raw:")[0]])
def test_templates_must_accept_the_selected_inputs(monkeypatch, template, capsys):
    import exp_rewrite

    configure(monkeypatch, **LLM, **RAG)
    Path("prompt_template.yaml").write_text(template)
    assert exp_rewrite.main(["--check-config", "--with-rag"]) == 1
    out = capsys.readouterr()
    assert "private-example" not in out.out + out.err


def workbook(n):
    Path("../data").mkdir()
    pd.DataFrame({"Number": range(n), "Question": [f"Q{i}" for i in range(n)],
                  "Standard_Answer": ["example"] * n}).to_excel("../data/PhytoBench-Data.xlsx", index=False)
    Path("prompt_template.yaml").write_text(TEMPLATE)


@pytest.mark.parametrize("rag", [False, True])
def test_rewrite_then_sql_preserve_order_chunks_and_missing_judgments(monkeypatch, rag):
    import exp_nl2sql
    import exp_rewrite

    configure(monkeypatch, **LLM, **SQL, **(RAG if rag else {}))
    monkeypatch.setattr(requests.sessions, "get_netrc_auth", lambda url: ("foreign", "unexpected"))
    workbook(51)
    args = ["--with-rag"] if rag else []
    mode = "with-rag" if rag else "no-rag"
    retrieved = []

    def model(transport, request):
        assert str(request.url) == LLM["LLM_BASE_URL"] + "/chat/completions"
        assert request.headers["Authorization"] == "Bearer private-example"
        body = json.loads(request.content)
        assert body["model"] == "example"
        prompt = body["messages"][0]["content"]
        assert body["messages"] == [{"role": "user", "content": prompt}]
        if rag:
            assert prompt.index("best") < prompt.index("later")
        else:
            assert "best" not in prompt
        return httpx.Response(200, json={"id": "offline", "object": "chat.completion", "created": 1,
            "model": "example", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "rewritten " + prompt.split()[1]}}]})

    def service(session, request, **kwargs):
        assert "Authorization" not in request.headers
        assert kwargs["verify"] is True and not kwargs["allow_redirects"]
        response = requests.Response()
        response.status_code = 200
        body = json.loads(request.body)
        if request.url == SQL["IAM_URL"]:
            assert body["auth"]["identity"]["password"]["user"]["password"] == "password-example"
            response.headers["X-Subject-Token"] = "token-example"
            response.status_code = 201
        elif request.url == RAG["RAG_URL"]:
            assert rag and body["repo_id"] == "repo" and body["page_size"] == 30
            retrieved.append(body["content"])
            response._content = json.dumps({"doc_list": [
                {"score": "0.2", "subtitle": "later", "content": "low"},
                {"score": "0.9", "subtitle": "best", "content": "high"}]}).encode()
        else:
            assert request.url == SQL["NL2SQL_URL"]
            assert request.headers["X-Auth-Token"] == "token-example"
            assert request.headers["X-Workspace-Id"] == "work"
            index = body["dialog_id"]
            assert body == {"message_content": "rewritten Q" + index, "dialog_id": index, "subject_id": "subject"}
            response._content = json.dumps({"query_data": [[], [{"cell_value": "a" + index}]],
                                             "sql_text": "example query"}).encode()
        return response

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", model)
    monkeypatch.setattr(requests.Session, "send", service)
    assert exp_rewrite.main(args) == 0
    assert retrieved == ([f"Q{i}" for i in range(51)] if rag else [])
    assert exp_nl2sql.main(args) == 0
    for version in ("Raw", "Optimized"):
        folder = Path("../output/Sheet1") / version
        assert sorted(p.name for p in (folder / "temp").glob("*.xlsx")) == [
            f"MODEL-rewrite-{mode}-0~50.xlsx", f"MODEL-rewrite-{mode}-50~100.xlsx"]
        assert sorted(len(pd.read_excel(p)) for p in (folder / "temp").glob("*.xlsx")) == [1, 50]
        rows = pd.read_excel(Path("../result/Sheet1") / version / f"MODEL-{mode}-eval.xlsx")
        assert rows["Number"].tolist() == list(range(51))
        assert rows.columns.tolist() == [
            "Unnamed: 0", "Number", "Question", "Standard_Answer", *(["Response"] if rag else []),
            "prompt", "Rewrite_Result", "insight_sql", "insight_answer", "ans_in_query_data", "cell_value"]
        assert rows["cell_value"].tolist() == [f"a{i}" for i in range(51)]
        assert rows["ans_in_query_data"].isna().all()
        assert rows["prompt"].str.startswith(version.lower()).all()


@pytest.mark.parametrize("failure", [302, 401, 403, 500, "missing-token", "certificate"])
def test_iam_failures_stop_before_sql_and_do_not_disclose(monkeypatch, capsys, failure):
    import exp_nl2sql

    configure(monkeypatch, **SQL)
    folder = Path("../output/Sheet1/Optimized")
    folder.mkdir(parents=True)
    pd.DataFrame({"Rewrite_Result": ["demo"]}).to_excel(folder / "MODEL-rewrite-no-rag.xlsx")

    def denied(session, request, **kwargs):
        assert request.url == SQL["IAM_URL"]
        if failure == "certificate":
            raise requests.exceptions.SSLError("password-example")
        response = requests.Response()
        response.status_code = 201 if failure == "missing-token" else failure
        response._content = b"password-example"
        if failure != "missing-token":
            response.headers["X-Subject-Token"] = "private-example"
        return response

    monkeypatch.setattr(requests.Session, "send", denied)
    assert exp_nl2sql.main([]) == 1
    out = capsys.readouterr()
    expected = ("TLS verification failed" if failure == "certificate" else
                "denied" if failure in [302, 401, 403] else "IAM authentication failed")
    assert expected in out.err
    for marker in ("password-example", "private-example"):
        assert marker not in out.out + out.err
    assert not Path("../result").exists()


def test_model_denial_does_not_produce_fallback_rewrites(monkeypatch, capsys):
    import exp_rewrite

    configure(monkeypatch, **LLM)
    workbook(1)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda *_: httpx.Response(401, text="private-example"))
    assert exp_rewrite.main([]) == 1
    out = capsys.readouterr()
    assert "Model denied" in out.err
    assert "private-example" not in out.out + out.err
    assert not list(Path("../output").rglob("MODEL-*.xlsx"))


def test_row_failure_keeps_na_and_false_without_diagnostic_content(monkeypatch):
    from exp_nl2sql import eval_nl2sql
    from nl2sql import NL2SQLAgent

    def denied(*args, **kwargs):
        response = requests.Response()
        response.status_code = 400
        response._content = b"private-example"
        return response

    monkeypatch.setattr(requests.Session, "send", denied)
    agent = NL2SQLAgent(dict(SQL, CA_BUNDLE=None), "fake")
    row = eval_nl2sql(pd.DataFrame({"Rewrite_Result": ["test"]}), agent).iloc[0]
    assert row["insight_answer"] == row["cell_value"] == "NA"
    assert not row["ans_in_query_data"] and "private-example" not in row["insight_sql"]


@pytest.mark.parametrize("key,value", [
    ("WORKSPACE_ID", " leading"), ("WORKSPACE_ID", "trailing "), ("WORKSPACE_ID", "bad\tvalue"),
    ("LLM_API_KEY", "non-ascii-é"), ("LLM_API_KEY", "blank key"),
])
def test_invalid_request_headers_fail_locally(monkeypatch, key, value):
    import exp_nl2sql
    import exp_rewrite

    configure(monkeypatch, **(SQL | LLM | {key: value}))
    Path("prompt_template.yaml").write_text(TEMPLATE)
    script = exp_rewrite if key.startswith("LLM") else exp_nl2sql
    assert script.main(["--check-config"]) == 1


@pytest.mark.parametrize("name", ["OPENAI_CUSTOM_HEADERS", "OPENAI_LOG", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"])
def test_ambient_model_overrides_fail_closed(monkeypatch, name, capsys):
    import exp_rewrite

    configure(monkeypatch, **LLM)
    workbook(1)
    monkeypatch.setenv(name, "debug" if name == "OPENAI_LOG" else "Authorization: unexpected")
    assert exp_rewrite.main(["--check-config"]) == 1
    assert exp_rewrite.main([]) == 1
    out = capsys.readouterr()
    assert name in out.err and "unexpected" not in out.err
    assert not Path("../output").exists()


def test_malformed_model_result_affects_only_one_row(monkeypatch, caplog):
    import exp_rewrite

    configure(monkeypatch, **LLM)
    workbook(2)
    caplog.set_level("DEBUG")

    def invalid_first(transport, request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        choices = [] if prompt.endswith("Q0") else [{"message": {"content": "ok", "role": "assistant"}}]
        return httpx.Response(200, json={"choices": choices}, headers={"X-Private": "token-example"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", invalid_first)
    assert exp_rewrite.main([]) == 0
    assert "optimized Q0" not in caplog.text and "token-example" not in caplog.text
    result = pd.read_excel("../output/Sheet1/Raw/MODEL-rewrite-no-rag.xlsx")
    assert result["Rewrite_Result"].tolist() == ["Failure", "ok"]


def test_nl2sql_v2_cli_preserves_status_isolation_and_full_row_scoring(monkeypatch):
    import exp_nl2sql

    configure(monkeypatch, **SQL)
    assert exp_nl2sql.main(["--check-config", "--result-version", "v2"]) == 0

    for version in ("Optimized", "Raw"):
        folder = Path("../output/Sheet1") / version
        folder.mkdir(parents=True)
        pd.DataFrame({
            "Number": [0, 1],
            "Question": ["Q0", "Q1"],
            "Standard_Answer": ["OsNAC1", "OsNAC2"],
            "Rewrite_Result": ["rewritten Q0", "rewritten Q1"],
        }).to_excel(folder / "MODEL-rewrite-no-rag.xlsx", index=False)

    def service(session, request, **kwargs):
        response = requests.Response()
        if request.url == SQL["IAM_URL"]:
            response.status_code = 201
            response.headers["X-Subject-Token"] = "token-example"
            return response
        assert request.url == SQL["NL2SQL_URL"]
        body = json.loads(request.body)
        if body["dialog_id"] == "0":
            response.status_code = 200
            response._content = json.dumps({
                "sql_text": "SELECT gene FROM t",
                "query_data": [[{"column_name": "gene"}], [{"cell_value": "OTHER"}], [{"cell_value": "OsNAC1"}]],
            }).encode()
        else:
            response.status_code = 500
            response._content = b"password-example"
        return response

    monkeypatch.setattr(requests.Session, "send", service)
    assert exp_nl2sql.main(["--result-version", "v2"]) == 0
    for version in ("Optimized", "Raw"):
        rows = pd.read_excel(Path("../result/Sheet1") / version / "MODEL-no-rag-eval.xlsx")
        assert rows.columns.tolist() == [
            "Number", "Question", "Standard_Answer", "Rewrite_Result",
            "insight_sql", "insight_answer", "ans_in_query_data", "cell_value",
            "sql_valid", "executed", "result_correct", "answer_correct", "execution_status",
        ]
        assert rows["execution_status"].tolist() == ["ok", "service_failure"]
        assert rows["sql_valid"].tolist() == [True, False]
        assert rows["executed"].tolist() == [True, False]
        assert rows["result_correct"].tolist() == [True, False]
        assert rows["answer_correct"].isna().all()
        assert rows.iloc[0]["cell_value"] == "OTHER"
        assert pd.isna(rows.iloc[1]["cell_value"])
        raw_rows = pd.read_excel(Path("../result/Sheet1") / version / "MODEL-no-rag-eval.xlsx", keep_default_na=False)
        assert raw_rows.iloc[1]["cell_value"] == "NA"
        assert "password-example" not in rows.to_string()
