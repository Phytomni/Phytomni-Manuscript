"""DataAgent service settings and the shared, verified HTTP boundary."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import logging
import os
import re
import ssl
import sys
from urllib.parse import urlsplit

import requests

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class EvaluationError(Exception):
    """Error safe to show without exposing request or service response."""


class SendNotAuthorizedError(EvaluationError):
    """Raised when a controlled outbound send lacks valid authorization."""


def arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate local settings and exit offline.",
    )
    parser.add_argument(
        "--with-rag",
        action="store_true",
        help="Use the retrieval-enabled evaluation files.",
    )
    return parser.parse_args(argv)


def settings(*keys):
    config = {}
    if "LLM_API_KEY" in keys:
        forbidden_env = (
            "OPENAI_CUSTOM_HEADERS",
            "OPENAI_LOG",
            "OPENAI_ORG_ID",
            "OPENAI_PROJECT_ID",
            "OPENAI_ADMIN_KEY",
        )
        for name in forbidden_env:
            if name in os.environ:
                raise EvaluationError(
                    f"Unset {name} before running the private evaluation."
                )
    for key in keys:
        name = "DATAAGENT_" + key
        value = os.getenv(name, "")
        stripped = value.strip()
        if (
            not stripped
            or stripped.lower() in {"none", "null"}
            or value.lower().startswith("change_to_your_")
            or "\n" in value
            or "\r" in value
        ):
            raise EvaluationError(f"Missing or invalid setting: {name}")
        if key in {"WORKSPACE_ID", "LLM_API_KEY"} and not valid_header(value):
            raise EvaluationError(f"Invalid HTTP header setting: {name}")
        if key.endswith("_URL"):
            try:
                url = urlsplit(value)
                if (
                    url.scheme != "https"
                    or not url.hostname
                    or url.username is not None
                    or url.query
                    or url.fragment
                    or url.port == 0
                    or any(c.isspace() for c in value)
                ):
                    raise ValueError
            except ValueError:
                raise EvaluationError(
                    f"Expected an HTTPS endpoint: {name}"
                ) from None
        config[key] = value
    bundle = os.getenv("DATAAGENT_CA_BUNDLE")
    if bundle is not None:
        try:
            ssl.create_default_context(cafile=bundle)
        except (OSError, ValueError):
            raise EvaluationError("Invalid DATAAGENT_CA_BUNDLE") from None
    config["CA_BUNDLE"] = bundle
    return config


def validate_run_id(value: str) -> str:
    if not isinstance(value, str):
        raise EvaluationError("Invalid DATAAGENT_RUN_ID")
    cleaned = value.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "\n" in cleaned
        or "\r" in cleaned
        or not RUN_ID_PATTERN.fullmatch(cleaned)
    ):
        raise EvaluationError("Invalid DATAAGENT_RUN_ID")
    return cleaned


def optional_rewrite_settings(with_rag: bool) -> dict[str, object]:
    """Read and validate optional rewrite and retrieval configuration."""
    extra: dict[str, object] = {}
    if "DATAAGENT_RUN_ID" in os.environ:
        extra["RUN_ID"] = validate_run_id(os.environ["DATAAGENT_RUN_ID"])
    if not with_rag:
        return extra

    for key in ("RAG_INDEX_SNAPSHOT", "RAG_SERVICE_ALIAS"):
        env_name = "DATAAGENT_" + key
        if env_name in os.environ:
            value = os.environ[env_name]
            stripped = value.strip()
            if (
                not stripped
                or stripped.lower() in {"none", "null"}
                or value.lower().startswith("change_to_your_")
                or "\n" in value
                or "\r" in value
            ):
                raise EvaluationError(
                    f"Missing or invalid setting: {env_name}"
                )
            extra[key] = stripped

    for key in ("RAG_PAGE_NUM", "RAG_PAGE_SIZE"):
        env_name = "DATAAGENT_" + key
        if env_name in os.environ:
            raw = os.environ[env_name].strip()
            if not re.fullmatch(r"[0-9]+", raw) or int(raw) < 1:
                raise EvaluationError(
                    f"Invalid positive integer setting: {env_name}"
                )
            extra[key] = int(raw)
    return extra


def valid_header(value):
    return bool(value) and all("!" <= c <= "~" for c in value)


def _safe_request_meta(
    url: object,
    request_kind: str,
    attempt_meta: Mapping[str, object] | None,
) -> dict[str, object]:
    host: str | None = None
    if isinstance(url, str):
        try:
            host = urlsplit(url).hostname
        except ValueError:
            host = None
    meta: dict[str, object] = {
        "request_kind": request_kind,
        "counts_against_tool_budget": request_kind != "iam_auth",
        "target_host": host,
    }
    if isinstance(attempt_meta, Mapping):
        for key in ("call_category", "dialog_id", "input_variant"):
            val = attempt_meta.get(key)
            if isinstance(val, (str, int, bool)) or val is None:
                meta[key] = val
    return meta


def _emit_observation(
    observe_event,
    base_meta: Mapping[str, object],
    **extra: object,
) -> None:
    if observe_event is None:
        return
    payload = dict(base_meta)
    payload.update(extra)
    observe_event(payload)


def post(
    url,
    body,
    config,
    headers=None,
    *,
    request_kind: str = "service",
    authorize_send=None,
    observe_event=None,
    require_authorization: bool = False,
    attempt_meta: Mapping[str, object] | None = None,
):
    if not isinstance(require_authorization, bool):
        raise EvaluationError("Invalid require_authorization flag.")
    meta = _safe_request_meta(url, request_kind, attempt_meta)
    is_auth = request_kind == "iam_auth"

    if not is_auth:
        if require_authorization and authorize_send is None:
            _emit_observation(
                observe_event,
                meta,
                phase="denied",
                dispatch_confirmation="proved_unsent",
                outcome="failed",
                error_reason="authorization_required",
            )
            raise SendNotAuthorizedError("Send authorization is required.")
        if authorize_send is not None:
            try:
                decision = authorize_send(dict(meta))
            except Exception:
                _emit_observation(
                    observe_event,
                    meta,
                    phase="denied",
                    dispatch_confirmation="proved_unsent",
                    outcome="failed",
                    error_reason="send_not_authorized",
                )
                raise SendNotAuthorizedError(
                    "Send not authorized."
                ) from None
            allowed = decision is True or (
                isinstance(decision, Mapping)
                and decision.get("authorized") is True
            )
            if not allowed:
                _emit_observation(
                    observe_event,
                    meta,
                    phase="denied",
                    dispatch_confirmation="proved_unsent",
                    outcome="failed",
                    error_reason="send_not_authorized",
                )
                raise SendNotAuthorizedError("Send not authorized.")

    _emit_observation(observe_event, meta, phase="before_send")
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                url,
                json=body,
                headers=headers,
                timeout=90,
                verify=config["CA_BUNDLE"] or True,
                allow_redirects=False,
            )
    except requests.exceptions.SSLError:
        _emit_observation(
            observe_event,
            meta,
            phase="after_send",
            dispatch_confirmation="proved_unsent",
            outcome="failed",
            error_reason="tls_error",
        )
        raise EvaluationError("TLS verification failed.") from None
    except (
        requests.exceptions.InvalidHeader,
        requests.exceptions.InvalidURL,
        UnicodeError,
    ):
        _emit_observation(
            observe_event,
            meta,
            phase="after_send",
            dispatch_confirmation="proved_unsent",
            outcome="failed",
            error_reason="invalid_request_config",
        )
        raise EvaluationError(
            "Invalid service request configuration."
        ) from None
    except requests.exceptions.Timeout:
        _emit_observation(
            observe_event,
            meta,
            phase="after_send",
            dispatch_confirmation="send_unknown",
            outcome="timed_out",
            error_reason="request_error:Timeout",
        )
        raise
    except requests.RequestException as exc:
        _emit_observation(
            observe_event,
            meta,
            phase="after_send",
            dispatch_confirmation="send_unknown",
            outcome="unknown",
            error_reason=f"request_error:{type(exc).__name__}",
        )
        raise
    except BaseException as exc:
        _emit_observation(
            observe_event,
            meta,
            phase="after_send",
            dispatch_confirmation="send_unknown",
            outcome="unknown",
            error_reason=f"unexpected_error:{type(exc).__name__}",
        )
        raise

    _emit_observation(
        observe_event,
        meta,
        phase="after_send",
        dispatch_confirmation="confirmed_sent",
        status_code=response.status_code,
        outcome="succeeded" if response.status_code == 200 else "failed",
        error_reason=(
            None
            if response.status_code == 200
            else f"http_status_{response.status_code}"
        ),
    )
    if (
        response.status_code in (401, 403)
        or 300 <= response.status_code < 400
    ):
        raise EvaluationError(
            "Service denied the request or attempted a redirect."
        )
    return response


def get_token(config, *, observe_event=None):
    user = {
        "name": config["IAM_USERNAME"],
        "password": config["IAM_PASSWORD"],
        "domain": {"name": config["IAM_DOMAIN"]},
    }
    body = {
        "auth": {
            "identity": {
                "methods": ["password"],
                "password": {"user": user},
            },
            "scope": {"project": {"name": config["IAM_PROJECT"]}},
        }
    }
    try:
        response = post(
            config["IAM_URL"],
            body,
            config,
            request_kind="iam_auth",
            observe_event=observe_event,
        )
        token = response.headers.get("X-Subject-Token", "")
        if response.ok and valid_header(token):
            return token
    except requests.RequestException:
        pass
    raise EvaluationError("IAM authentication failed.")


def run_stage(argv, stage):
    args = arguments(argv)
    # Never let inherited SDK debug logging record prompts or headers.
    clients = (
        "openai",
        "openai._base_client",
        "httpx",
        "httpcore",
        "urllib3",
    )
    levels = {
        logging.getLogger(name): logging.getLogger(name).level
        for name in clients
    }
    try:
        for logger in levels:
            logger.setLevel(logging.WARNING)
        stage(args)
    except EvaluationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print(
            "Evaluation failed. Check private inputs and service "
            "configuration.",
            file=sys.stderr,
        )
        return 1
    finally:
        for logger, level in levels.items():
            logger.setLevel(level)
    if args.check_config:
        print("Local configuration valid; services and data were not checked.")
    return 0
