"""Create one verified client per rewrite run."""

import ssl

import httpx
from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from utils import EvaluationError


def client_for(config):
    context = ssl.create_default_context(cafile=config["CA_BUNDLE"])
    return OpenAI(api_key=config["LLM_API_KEY"], base_url=config["LLM_BASE_URL"],
                  http_client=httpx.Client(verify=context, follow_redirects=False, trust_env=False))


def fetch_content(client, model, query):
    try:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": query}]
        )
        return response.choices[0].message.content
    except APIStatusError as exc:
        if exc.status_code in (401, 403) or 300 <= exc.status_code < 400:
            raise EvaluationError("Model denied the request or attempted a redirect.") from None
        return "Failure"
    except APIConnectionError as exc:
        cause = exc
        while cause is not None:
            if isinstance(cause, ssl.SSLError):
                raise EvaluationError("Model TLS verification failed.") from None
            cause = cause.__cause__ or cause.__context__
        return "Failure"
    except (APIError, AttributeError, IndexError, TypeError, ValueError):
        return "Failure"
