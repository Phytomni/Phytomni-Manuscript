"""NL2SQL HTTP client with structured execution/parse status classification."""

from __future__ import annotations

from typing import Any

import requests

from utils import post


def _validate_query_data_shape(query_data: Any) -> tuple[str, str | None]:
    """Validate query_data structure and classify ok / empty_rows / parse_error."""
    if not isinstance(query_data, list):
        return "parse_error", "malformed_query_data"
    if len(query_data) == 0:
        return "empty_rows", None
    header = query_data[0]
    if not isinstance(header, (list, tuple)):
        return "parse_error", "malformed_query_data"
    if len(query_data) == 1:
        return "empty_rows", None
    for row in query_data[1:]:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            return "parse_error", "malformed_query_data"
        for cell in row:
            if not isinstance(cell, dict) or "cell_value" not in cell:
                return "parse_error", "malformed_query_data"
    return "ok", None


class NL2SQLAgent:
    def __init__(self, config, token):
        self.config = config
        self.token = token

    def call_nl2sql_structured(self, message_content: str, question_index: str) -> dict[str, Any]:
        headers = {"X-Workspace-Id": self.config["WORKSPACE_ID"], "X-Auth-Token": self.token}
        body = {
            "message_content": message_content,
            "dialog_id": question_index,
            "subject_id": self.config["SUBJECT_ID"],
        }
        try:
            response = post(self.config["NL2SQL_URL"], body, self.config, headers)
        except requests.RequestException as exc:
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": f"request_error:{type(exc).__name__}",
            }

        if response.status_code != 200:
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": f"http_status_{response.status_code}",
            }

        try:
            result = response.json()
        except (ValueError, TypeError):
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "invalid_json",
            }

        if not isinstance(result, dict):
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "non_object_json",
            }

        if "sql_text" not in result or "query_data" not in result:
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "missing_response_fields",
            }

        sql_text = result["sql_text"]
        query_data = result["query_data"]
        if not isinstance(sql_text, str):
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "invalid_sql_text",
            }

        if sql_text == "Failure" and query_data == "NA":
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": "service_reported_failure",
            }

        status, error_reason = _validate_query_data_shape(query_data)
        return {
            "sql_text": sql_text,
            "query_data": query_data,
            "status": status,
            "error_reason": error_reason,
        }

    def call_nl2sql(self, message_content: str, question_index: str):
        structured = self.call_nl2sql_structured(message_content, question_index)
        if structured["status"] in {"ok", "empty_rows"}:
            return structured["sql_text"], structured["query_data"]
        return "Failure", "NA"
