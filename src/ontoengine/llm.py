"""LLM access. Both clients speak the chat-completions format and return plain text.

Output is never trusted: callers parse it and validate it against the ontology.
"""
from __future__ import annotations

import json
import re

from .errors import SemanticError


def _text(response: dict) -> str:
    content = response["choices"][0]["message"]["content"]
    if isinstance(content, list):  # reasoning models return typed blocks
        content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
    return content or ""


class DatabricksLLM:
    """Databricks Model Serving. Auth comes from the notebook, job or app identity."""

    def __init__(self, endpoint: str, client=None, max_tokens: int = 8000):
        if client is None:
            from databricks.sdk import WorkspaceClient
            client = WorkspaceClient()
        self.endpoint, self.client, self.max_tokens = endpoint, client, max_tokens

    def complete(self, system: str, messages: list[dict]) -> str:
        return _text(self.client.api_client.do(
            "POST", f"/serving-endpoints/{self.endpoint}/invocations",
            body={"messages": [{"role": "system", "content": system}, *messages], "max_tokens": self.max_tokens}))


class OpenAICompatibleLLM:
    """Any OpenAI-compatible server, e.g. a local Ollama, for development without a workspace."""

    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: int = 300):
        self.url, self.model, self.key, self.timeout = base_url.rstrip("/") + "/chat/completions", model, api_key, timeout

    def complete(self, system: str, messages: list[dict]) -> str:
        import requests

        r = requests.post(self.url, timeout=self.timeout, headers={"Authorization": f"Bearer {self.key}"},
                          json={"model": self.model, "messages": [{"role": "system", "content": system}, *messages]})
        r.raise_for_status()
        return _text(r.json())


def parse_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = fenced[1] if fenced else text
    start = body.find("{")
    if start < 0:
        raise SemanticError("Reply with one JSON object and nothing else")
    try:
        obj, _ = json.JSONDecoder().raw_decode(body[start:])
    except json.JSONDecodeError as e:
        raise SemanticError(f"The JSON is invalid: {e}") from None
    return obj


def ask_until_valid(llm, system: str, user: str, accept, attempts: int = 3):
    """Ask, validate, and hand the validator's message back until `accept` returns. Raises the last error."""
    messages = [{"role": "user", "content": user}]
    for i in range(attempts):
        reply = llm.complete(system, messages)
        try:
            return accept(parse_json(reply)), i + 1
        except (SemanticError, TypeError, AttributeError, KeyError) as e:
            error = e
            messages += [{"role": "assistant", "content": reply or "(empty)"},
                         {"role": "user", "content": f"That was rejected:\n{e}\n\nFix it and reply with the full corrected JSON."}]
    raise SemanticError(f"No valid answer after {attempts} attempts. Last problem: {error}") from error
