"""Offline tests for NL2SQL full-table parsing, judge_saved, & hooks."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import types

import pandas as pd
import pytest
import requests

SRC = Path(__file__).resolve().parents[1] / "src"
SQL_CFG = dict(
    IAM_URL="https://iam.invalid/token",
    IAM_USERNAME="tester",
    IAM_PASSWORD="password-example",
    IAM_DOMAIN="team",
    IAM_PROJECT="trial",
    NL2SQL_URL="https://sql.invalid/run",
    WORKSPACE_ID="work",
    SUBJECT_ID="subject",
    CA_BUNDLE=None,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sql_evidence(
    sql_text: str,
    *,
    verdict: str = "valid",
    method: str = "static_sql_parser_v1",
    reason: str | None = None,
) -> dict[str, object]:
    sql_dig = _sha256_text(sql_text)
    ev_dig = _sha256_text(f"{method}:{verdict}:{sql_dig}:{reason or ''}")
    return {
        "method": method,
        "verdict": verdict,
        "sql_digest": sql_dig,
        "evidence_digest": ev_dig,
        "reason": reason,
    }


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC))
    for name in list(os.environ):
        if name.startswith(
            ("DATAAGENT_", "LANGCHAIN_", "LANGSMITH_", "OPENAI_")
        ):
            monkeypatch.delenv(name)
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("Unexpected network access"),
    )


class _StubAgent:
    def __init__(self, responses):
        self._responses = list(responses)
        self._idx = 0

    def call_nl2sql(self, message_content, question_index):
        item = self._responses[self._idx]
        self._idx += 1
        return item


def test_correct_entity_in_second_row():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent(
        [
            (
                "SELECT gene FROM t",
                [
                    [{"column_name": "gene"}],
                    [{"cell_value": "WRONG_GENE"}],
                    [{"cell_value": "OsNAC1"}],
                ],
            )
        ]
    )
    df = pd.DataFrame(
        {"Rewrite_Result": ["find gene"], "Standard_Answer": ["OsNAC1"]}
    )

    v1 = eval_nl2sql(df, agent)
    assert list(v1.columns) == [
        "Rewrite_Result",
        "Standard_Answer",
        "insight_sql",
        "insight_answer",
        "ans_in_query_data",
        "cell_value",
    ]
    assert v1.iloc[0]["cell_value"] == "WRONG_GENE"
    assert pd.isna(v1.iloc[0]["ans_in_query_data"])

    agent2 = _StubAgent(
        [
            (
                "SELECT gene FROM t",
                [
                    [{"column_name": "gene"}],
                    [{"cell_value": "WRONG_GENE"}],
                    [{"cell_value": "OsNAC1"}],
                ],
            )
        ]
    )
    v2 = eval_nl2sql(df, agent2, result_version="v2")
    row = v2.iloc[0]
    assert row["cell_value"] == "WRONG_GENE"
    assert row["execution_status"] == "ok"
    assert bool(row["sql_valid"]) is True
    assert bool(row["executed"]) is True
    assert bool(row["result_correct"]) is True
    assert row["answer_correct"] is pd.NA


def test_multicolumn_row_matching_and_cross_row_rejection():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent(
        [
            (
                "SELECT species, gene FROM t",
                [
                    [{"column_name": "species"}, {"column_name": "gene"}],
                    [
                        {"cell_value": "Oryza sativa"},
                        {"cell_value": "OsNAC1"},
                    ],
                ],
            ),
            (
                "SELECT id, chr, start, end FROM loc",
                [
                    [
                        {"column_name": "id"},
                        {"column_name": "chr"},
                        {"column_name": "start"},
                        {"column_name": "end"},
                    ],
                    [
                        {"cell_value": "Os04g0619000"},
                        {"cell_value": "4"},
                        {"cell_value": 31439595},
                        {"cell_value": 31443397},
                    ],
                ],
            ),
            (
                "SELECT chr, start, end FROM loc",
                [
                    [
                        {"column_name": "chr"},
                        {"column_name": "start"},
                        {"column_name": "end"},
                    ],
                    [
                        {"cell_value": "4"},
                        {"cell_value": 100},
                        {"cell_value": 200},
                    ],
                    [
                        {"cell_value": "5"},
                        {"cell_value": 31439595},
                        {"cell_value": 31443397},
                    ],
                ],
            ),
        ]
    )
    df = pd.DataFrame(
        {
            "Rewrite_Result": ["q1", "q2", "q3"],
            "Standard_Answer": [
                "OsNAC1",
                "[('4', 31439595, 31443397)]",
                "[('4', 31439595, 31443397)]",
            ],
        }
    )
    out = eval_nl2sql(df, agent, result_version="v2")
    assert [bool(x) for x in out["result_correct"]] == [True, True, False]
    assert out["execution_status"].tolist() == ["ok", "ok", "ok"]


def test_set_numeric_and_empty_set_matching_rules():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent(
        [
            # 0: Set match in reversed row order
            (
                "SELECT g FROM t",
                [[], [{"cell_value": "Os02g02"}], [{"cell_value": "Os01g01"}]],
            ),
            # 1: Set mismatch (missing one expected item)
            ("SELECT g FROM t", [[], [{"cell_value": "Os01g01"}]]),
            # 2: Set mismatch (extra unexpected row under default exact set)
            (
                "SELECT g FROM t",
                [
                    [],
                    [{"cell_value": "Os01g01"}],
                    [{"cell_value": "Os02g02"}],
                    [{"cell_value": "Os99g99"}],
                ],
            ),
            # 3: Numeric tolerance match against Decimal literal
            ("SELECT val FROM p", [[], [{"cell_value": 144.13}]]),
            # 4: Numeric out of tolerance
            ("SELECT val FROM p", [[], [{"cell_value": 145.0}]]),
            # 5: Empty set expected, header-only returned
            ("SELECT g FROM t WHERE 1=0", [[{"column_name": "g"}]]),
            # 6: Empty set expected, non-empty row returned
            ("SELECT g FROM t", [[], [{"cell_value": "Os01g01"}]]),
        ]
    )
    df = pd.DataFrame(
        {
            "Rewrite_Result": [f"q{i}" for i in range(7)],
            "Standard_Answer": [
                "[('Os01g01',), ('Os02g02',)]",
                "[('Os01g01',), ('Os02g02',)]",
                "[('Os01g01',), ('Os02g02',)]",
                "[(Decimal('144.130004880000000'),)]",
                "[(Decimal('144.130004880000000'),)]",
                "[]",
                "[]",
            ],
        }
    )
    out = eval_nl2sql(df, agent, result_version="v2")
    assert [bool(x) for x in out["result_correct"]] == [
        True,
        False,
        False,
        True,
        False,
        True,
        False,
    ]
    assert out["execution_status"].tolist() == [
        "ok",
        "ok",
        "ok",
        "ok",
        "ok",
        "header_only",
        "ok",
    ]
    assert [bool(x) for x in out["executed"]] == [True] * 7
    assert [bool(x) for x in out["sql_valid"]] == [True] * 7

    # Subset mode via explicit gold_rules
    subset_agent = _StubAgent(
        [
            (
                "SELECT g FROM t",
                [
                    [],
                    [{"cell_value": "Os01g01"}],
                    [{"cell_value": "Os02g02"}],
                    [{"cell_value": "Os99g99"}],
                ],
            ),
        ]
    )
    subset_df = pd.DataFrame(
        {
            "Rewrite_Result": ["q"],
            "Standard_Answer": ["[('Os01g01',), ('Os02g02',)]"],
        }
    )
    subset_out = eval_nl2sql(
        subset_df,
        subset_agent,
        result_version="v2",
        gold_rules={"exact_set": False},
    )
    assert bool(subset_out.iloc[0]["result_correct"]) is True


def test_valid_sql_wrong_entity_and_header_only_nonempty_gold():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent(
        [
            ("SELECT gene FROM t", [[], [{"cell_value": "OsNAC10"}]]),
            ("SELECT gene FROM t WHERE 1=0", [[{"column_name": "gene"}]]),
        ]
    )
    df = pd.DataFrame(
        {
            "Rewrite_Result": ["find OsNAC1", "find OsNAC1"],
            "Standard_Answer": ["OsNAC1", "OsNAC1"],
        }
    )
    out = eval_nl2sql(df, agent, result_version="v2")
    for idx, expected_status in [(0, "ok"), (1, "header_only")]:
        row = out.iloc[idx]
        assert row["execution_status"] == expected_status
        assert bool(row["sql_valid"]) is True
        assert bool(row["executed"]) is True
        assert bool(row["result_correct"]) is False
        assert row["answer_correct"] is pd.NA


@pytest.mark.parametrize(
    "bad_query_data",
    [
        "not-a-list",
        {"rows": []},
        123,
        ["not-a-sequence-header", [{"cell_value": "x"}]],
        [[], "not-a-sequence-row"],
        [[], []],
        [[], [123]],
        [[], [{"wrong_key": "x"}]],
        [[], [{"cell_value": "ok"}], [{"missing": "cell_value"}]],
    ],
)
def test_malformed_query_data_classified_as_parse_error(bad_query_data):
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent([("SELECT gene FROM t", bad_query_data)])
    df = pd.DataFrame({"Rewrite_Result": ["q"], "Standard_Answer": ["OsNAC1"]})
    out = eval_nl2sql(df, agent, result_version="v2")
    row = out.iloc[0]
    assert row["execution_status"] == "parse_error"
    assert bool(row["sql_valid"]) is True
    assert bool(row["executed"]) is False
    assert row["result_correct"] is pd.NA
    assert row["answer_correct"] is pd.NA
    assert row["cell_value"] == "NA"
    assert bool(row["ans_in_query_data"]) is False


def test_nl2sql_agent_structured_statuses_without_secret_leakage(monkeypatch):
    from exp_nl2sql import eval_nl2sql
    from nl2sql import NL2SQLAgent

    responses = []

    def fake_send(session, request, **kwargs):
        spec = responses.pop(0)
        if isinstance(spec, Exception):
            raise spec
        resp = requests.Response()
        resp.status_code = spec["code"]
        resp._content = spec["body"]
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)
    agent = NL2SQLAgent(SQL_CFG, "secret-token-value")

    ok_body = json.dumps(
        {
            "sql_text": "SELECT 1",
            "query_data": [[], [{"cell_value": "OsNAC1"}]],
        }
    ).encode()
    empty_body = json.dumps(
        {"sql_text": "SELECT 1", "query_data": [[{"col": "gene"}]]}
    ).encode()
    bad_shape = json.dumps(
        {"sql_text": "SELECT 1", "query_data": [[], [42]]}
    ).encode()

    responses.extend(
        [
            {"code": 200, "body": ok_body},
            {"code": 200, "body": empty_body},
            {"code": 200, "body": b"{bad-json password-example"},
            {"code": 200, "body": bad_shape},
            {
                "code": 502,
                "body": b"upstream secret-token-value password-example",
            },
            requests.exceptions.Timeout(
                "https://sql.invalid/run?secret=password-example"
            ),
        ]
    )

    ok_res = agent.call_nl2sql_structured("q0", "0")
    assert ok_res["status"] == "ok" and ok_res["error_reason"] is None

    empty_res = agent.call_nl2sql_structured("q1", "1")
    assert empty_res["status"] == "empty_rows"
    assert empty_res["error_reason"] is None

    json_err = agent.call_nl2sql_structured("q2", "2")
    assert json_err["status"] == "parse_error"
    assert json_err["sql_text"] == "Failure" and json_err["query_data"] == "NA"
    assert "password-example" not in str(json_err["error_reason"])

    shape_err = agent.call_nl2sql_structured("q3", "3")
    assert shape_err["status"] == "parse_error"

    http_err = agent.call_nl2sql_structured("q4", "4")
    assert http_err["status"] == "service_error"
    assert http_err["error_reason"] == "http_status_502"
    assert "secret-token-value" not in str(http_err)
    assert "password-example" not in str(http_err)

    net_err = agent.call_nl2sql_structured("q5", "5")
    assert net_err["status"] == "service_error"
    assert net_err["error_reason"] == "request_error:Timeout"
    assert "password-example" not in str(net_err)

    # Legacy call_nl2sql contract remains 2-tuple ("Failure", "NA" on errors)
    responses.extend(
        [
            {"code": 200, "body": ok_body},
            {"code": 500, "body": b"secret-token-value"},
        ]
    )
    assert agent.call_nl2sql("q6", "6") == (
        "SELECT 1",
        [[], [{"cell_value": "OsNAC1"}]],
    )
    assert agent.call_nl2sql("q7", "7") == ("Failure", "NA")

    # End-to-end status separation in eval_nl2sql(v2)
    responses.extend(
        [
            {"code": 200, "body": ok_body},
            {"code": 200, "body": empty_body},
            {"code": 200, "body": b"not-json"},
            {"code": 503, "body": b"secret-token-value"},
        ]
    )
    df = pd.DataFrame(
        {
            "Rewrite_Result": ["q0", "q1", "q2", "q3"],
            "Standard_Answer": ["OsNAC1", "OsNAC1", "OsNAC1", "OsNAC1"],
        }
    )
    out = eval_nl2sql(df, agent, result_version="v2")
    assert out["execution_status"].tolist() == [
        "ok",
        "header_only",
        "parse_error",
        "service_failure",
    ]
    assert [bool(x) for x in out["sql_valid"]] == [True, True, False, False]
    assert [bool(x) for x in out["executed"]] == [True, True, False, False]
    assert bool(out["result_correct"].iloc[0]) is True
    assert bool(out["result_correct"].iloc[1]) is False
    assert out["result_correct"].iloc[2] is pd.NA
    assert bool(out["result_correct"].iloc[3]) is False
    assert all(x is pd.NA for x in out["answer_correct"])


def test_missing_vs_independent_final_answer_and_no_backfill():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent(
        [
            ("SELECT g FROM t", [[], [{"cell_value": "OsNAC1"}]]),
            ("SELECT g FROM t", [[], [{"cell_value": "OsNAC1"}]]),
            ("SELECT g FROM t", [[], [{"cell_value": "WRONG"}]]),
            ("SELECT g FROM t", [[], [{"cell_value": "OsNAC1"}]]),
        ]
    )
    df = pd.DataFrame(
        {
            "Rewrite_Result": ["q0", "q1", "q2", "q3"],
            "Standard_Answer": ["OsNAC1", "OsNAC1", "OsNAC1", "OsNAC1"],
            "Final_Answer": [
                pd.NA,
                "The matched gene is OsNAC10.",
                "OsNAC1",
                "The matched gene is OsNAC1.",
            ],
        }
    )
    out = eval_nl2sql(df, agent, result_version="v2")
    assert [bool(x) for x in out["result_correct"]] == [
        True,
        True,
        False,
        True,
    ]
    assert out["answer_correct"].iloc[0] is pd.NA
    assert bool(out["answer_correct"].iloc[1]) is False
    assert bool(out["answer_correct"].iloc[2]) is True
    assert bool(out["answer_correct"].iloc[3]) is True


def test_judge_saved_four_layers_and_no_io(monkeypatch):
    import exp_nl2sql
    import nl2sql
    import utils

    def _forbid(*args, **kwargs):
        raise AssertionError("judge_saved must be strictly read-only")

    monkeypatch.setattr(exp_nl2sql, "eval_nl2sql", _forbid)
    monkeypatch.setattr(exp_nl2sql, "_call_agent", _forbid)
    monkeypatch.setattr(utils, "get_token", _forbid)
    monkeypatch.setattr(utils, "post", _forbid)
    monkeypatch.setattr(nl2sql.NL2SQLAgent, "call_nl2sql_structured", _forbid)
    monkeypatch.setattr(requests.Session, "send", _forbid)
    monkeypatch.setattr(sqlite3, "connect", _forbid)

    rule = {
        "rule_version": "nl2sql-regrade-v1",
        "sql_validity_method": "static_sql_parser_v1",
        "rule_type": "entity",
        "expected": "OsNAC1",
    }

    sql = "SELECT gene FROM t"
    res = exp_nl2sql.judge_saved(
        {
            "input_variant": "original",
            "sql_text": sql,
            "query_data": [[{"col": "gene"}], [{"cell_value": "OsNAC1"}]],
            "execution_status": "ok",
            "final_answer": "The gene is OsNAC10.",
            "sql_validation": _sql_evidence(sql, verdict="valid"),
            "service_version": "svc-1",
            "data_snapshot_version": "snap-1",
        },
        rule,
    )
    assert (
        res["sql_valid"],
        res["executed"],
        res["result_ok"],
        res["answer_ok"],
    ) == (1, 1, 1, 0)
    assert res["input_variant"] == "original"
    assert res["new_dispatches"] == 0

    not_sql_unknown = exp_nl2sql.judge_saved(
        {
            "input_variant": "rewrite",
            "sql_text": "not SQL",
            "query_data": [[{"col": "gene"}], [{"cell_value": "OsNAC1"}]],
            "execution_status": "ok",
            "final_answer": None,
            "sql_validation": None,
        },
        rule,
    )
    assert not_sql_unknown["sql_valid"] is None
    assert not_sql_unknown["sql_valid_status"] == "unknown"
    assert not_sql_unknown["answer_ok"] is None
    assert not_sql_unknown["input_variant"] == "rewrite"

    not_sql_invalid = exp_nl2sql.judge_saved(
        {
            "input_variant": "rewrite",
            "sql_text": "not SQL",
            "query_data": "NA",
            "execution_status": "parse_error",
            "final_answer": None,
            "sql_validation": _sql_evidence(
                "not SQL", verdict="invalid", reason="non_sql"
            ),
        },
        rule,
    )
    assert not_sql_invalid["sql_valid"] == 0
    assert not_sql_invalid["sql_valid_status"] == "invalid"


def test_nl2sql_agent_authorization_and_observation_callbacks(monkeypatch):
    from nl2sql import NL2SQLAgent
    import utils

    sent_urls: list[str] = []
    auth_calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    def fake_send(session, request, **kwargs):
        sent_urls.append(request.url)
        resp = requests.Response()
        if request.url == SQL_CFG["IAM_URL"]:
            resp.status_code = 201
            resp.headers["X-Subject-Token"] = "tok-secret-val"
            resp._content = b"{}"
            return resp
        resp.status_code = 200
        resp._content = json.dumps(
            {
                "sql_text": "SELECT 1",
                "query_data": [[], [{"cell_value": "OsNAC1"}]],
            }
        ).encode()
        return resp

    monkeypatch.setattr(requests.Session, "send", fake_send)

    # Denied or malformed authorizer decisions all fail closed (0 wire sends)
    for bad_decision in (
        False,
        None,
        {},
        {"authorized": "false"},
        {"authorized": 1},
    ):
        denied_agent = NL2SQLAgent(
            SQL_CFG,
            "tok-secret-val",
            authorize_send=lambda _m, d=bad_decision: d,
            observe_event=lambda ev: events.append(dict(ev)),
            require_authorization=True,
        )
        with pytest.raises(utils.SendNotAuthorizedError):
            denied_agent.call_nl2sql_structured("q", "0")
    assert sent_urls == []
    assert any(ev.get("phase") == "denied" for ev in events)

    # IAM get_token uses request_kind="iam_auth" and does not invoke tool auth
    iam_events: list[dict[str, object]] = []
    tok = utils.get_token(
        SQL_CFG, observe_event=lambda ev: iam_events.append(dict(ev))
    )
    assert tok == "tok-secret-val"
    assert sent_urls == [SQL_CFG["IAM_URL"]]
    assert all(ev.get("request_kind") == "iam_auth" for ev in iam_events)
    assert "password-example" not in str(iam_events)
    assert "tok-secret-val" not in str(iam_events)

    # Allowed authorizer records before/after without leaking secrets
    events.clear()

    def _allow(meta):
        auth_calls.append(dict(meta))
        return {"authorized": True}

    ok_agent = NL2SQLAgent(
        SQL_CFG,
        tok,
        authorize_send=_allow,
        observe_event=lambda ev: events.append(dict(ev)),
        require_authorization=True,
    )
    res = ok_agent.call_nl2sql_structured("find OsNAC1", "q1")
    assert res["status"] == "ok"
    assert len(auth_calls) == 1
    assert auth_calls[0]["request_kind"] == "nl2sql_service"
    assert "tok-secret-val" not in str(auth_calls)
    assert "tok-secret-val" not in str(events)
    assert "password-example" not in str(events)


def test_result_version_validation_and_no_root_scripts_import():
    from exp_nl2sql import eval_nl2sql

    agent = _StubAgent([])
    df = pd.DataFrame({"Rewrite_Result": []})
    with pytest.raises(ValueError, match="Unsupported result_version"):
        eval_nl2sql(df, agent, result_version="v3")

    for py_file in SRC.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "from scripts" not in text
        assert "import scripts" not in text
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "scripts"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "scripts"


def test_exp_nl2sql_handles_optional_tqdm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = ast.parse((SRC / "exp_nl2sql.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "tqdm" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "tqdm"

    monkeypatch.syspath_prepend(str(SRC))
    monkeypatch.delitem(sys.modules, "exp_nl2sql", raising=False)
    monkeypatch.setitem(sys.modules, "tqdm", None)

    import exp_nl2sql

    rows = [
        (
            "SELECT gene FROM t",
            [[{"column_name": "gene"}], [{"cell_value": "OsNAC1"}]],
        )
    ]
    df = pd.DataFrame(
        {"Rewrite_Result": ["find gene"], "Standard_Answer": ["OsNAC1"]}
    )

    no_tqdm = exp_nl2sql.eval_nl2sql(df, _StubAgent(rows), result_version="v2")
    assert no_tqdm.iloc[0]["cell_value"] == "OsNAC1"
    assert no_tqdm.iloc[0]["execution_status"] == "ok"
    assert bool(no_tqdm.iloc[0]["result_correct"]) is True

    calls: list[tuple[int, str]] = []

    def _fake_tqdm(iterable: object, *, total: int, desc: str) -> object:
        calls.append((total, desc))
        return iterable

    monkeypatch.setitem(
        sys.modules, "tqdm", types.SimpleNamespace(tqdm=_fake_tqdm)
    )
    with_tqdm = exp_nl2sql.eval_nl2sql(
        df, _StubAgent(rows), result_version="v2"
    )
    assert with_tqdm.iloc[0]["cell_value"] == "OsNAC1"
    assert with_tqdm.iloc[0]["execution_status"] == "ok"
    assert bool(with_tqdm.iloc[0]["result_correct"]) is True
    assert calls == [(1, "NL2SQL Eval")]
