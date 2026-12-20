"""NL2SQL HTTP client with structured status and narrow control callbacks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import requests

from utils import post


def _validate_query_data_shape(query_data: Any) -> tuple[str, str | None]:
    """Validate query_data shape as ok, empty_rows, or parse_error."""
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


def _emit_parsed(
    observe_event: Callable[[dict[str, Any]], Any] | None,
    *,
    dialog_id: str,
    status: str,
    error_reason: str | None,
    service_version: str | None = None,
    data_snapshot_version: str | None = None,
    truncated: bool = False,
) -> None:
    if observe_event is None:
        return
    observe_event(
        {
            "phase": "response_parsed",
            "request_kind": "nl2sql_service",
            "call_category": "nl2sql",
            "counts_against_tool_budget": True,
            "dialog_id": dialog_id,
            "status": status,
            "error_reason": error_reason,
            "service_version": service_version,
            "data_snapshot_version": data_snapshot_version,
            "truncated": truncated,
        }
    )


class NL2SQLAgent:
    """Thin NL2SQL HTTP adapter accepting optional auth/observation hooks."""

    def __init__(
        self,
        config,
        token,
        *,
        authorize_send: Callable[[dict[str, Any]], Any] | None = None,
        observe_event: Callable[[dict[str, Any]], Any] | None = None,
        require_authorization: bool = False,
    ):
        if not isinstance(require_authorization, bool):
            raise ValueError("invalid_require_authorization") from None
        self.config = config
        self.token = token
        self._authorize_send = authorize_send
        self._observe_event = observe_event
        self._require_authorization = require_authorization

    def call_nl2sql_structured(
        self,
        message_content: str,
        question_index: str,
        *,
        authorize_send: Callable[[dict[str, Any]], Any] | None = None,
        observe_event: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        eff_auth = (
            authorize_send
            if authorize_send is not None
            else self._authorize_send
        )
        eff_obs = (
            observe_event
            if observe_event is not None
            else self._observe_event
        )
        headers = {
            "X-Workspace-Id": self.config["WORKSPACE_ID"],
            "X-Auth-Token": self.token,
        }
        body = {
            "message_content": message_content,
            "dialog_id": question_index,
            "subject_id": self.config["SUBJECT_ID"],
        }
        attempt_meta = {
            "call_category": "nl2sql",
            "dialog_id": str(question_index),
        }
        try:
            response = post(
                self.config["NL2SQL_URL"],
                body,
                self.config,
                headers,
                request_kind="nl2sql_service",
                authorize_send=eff_auth,
                observe_event=eff_obs,
                require_authorization=self._require_authorization,
                attempt_meta=attempt_meta,
            )
        except requests.RequestException as exc:
            err = f"request_error:{type(exc).__name__}"
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="service_error",
                error_reason=err,
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": err,
            }

        if response.status_code != 200:
            err = f"http_status_{response.status_code}"
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="service_error",
                error_reason=err,
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": err,
            }

        try:
            result = response.json()
        except (ValueError, TypeError):
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="parse_error",
                error_reason="invalid_json",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "invalid_json",
            }

        if not isinstance(result, dict):
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="parse_error",
                error_reason="non_object_json",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "non_object_json",
            }

        if "sql_text" not in result or "query_data" not in result:
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="parse_error",
                error_reason="missing_response_fields",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "missing_response_fields",
            }

        sql_text = result["sql_text"]
        query_data = result["query_data"]
        if not isinstance(sql_text, str):
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="parse_error",
                error_reason="invalid_sql_text",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "invalid_sql_text",
            }

        if sql_text == "Failure" and query_data == "NA":
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="service_error",
                error_reason="service_reported_failure",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "service_error",
                "error_reason": "service_reported_failure",
            }

        svc_ver = result.get("service_version")
        snap_ver = result.get("data_snapshot_version")
        raw_trunc = result.get("truncated", False)
        if not isinstance(raw_trunc, bool):
            _emit_parsed(
                eff_obs,
                dialog_id=str(question_index),
                status="parse_error",
                error_reason="invalid_truncated_flag",
            )
            return {
                "sql_text": "Failure",
                "query_data": "NA",
                "status": "parse_error",
                "error_reason": "invalid_truncated_flag",
            }
        truncated = raw_trunc
        clean_svc = (
            svc_ver.strip()
            if isinstance(svc_ver, str) and svc_ver.strip()
            else None
        )
        clean_snap = (
            snap_ver.strip()
            if isinstance(snap_ver, str) and snap_ver.strip()
            else None
        )
        status, error_reason = _validate_query_data_shape(query_data)
        _emit_parsed(
            eff_obs,
            dialog_id=str(question_index),
            status=status,
            error_reason=error_reason,
            service_version=clean_svc,
            data_snapshot_version=clean_snap,
            truncated=truncated,
        )
        return {
            "sql_text": sql_text,
            "query_data": query_data,
            "status": status,
            "error_reason": error_reason,
        }

    def call_nl2sql(self, message_content: str, question_index: str):
        structured = self.call_nl2sql_structured(
            message_content, question_index
        )
        if structured["status"] in {"ok", "empty_rows"}:
            return structured["sql_text"], structured["query_data"]
        return "Failure", "NA"
