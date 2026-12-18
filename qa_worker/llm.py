"""The two LLM steps. Both get the TRANSCRIPT ONLY - never portal data (blueprint key design rule).

Prompts and JSON schemas come from Laravel (/api/qa/config), so they are edited in one place.
The schema is passed to the model as a structured-output format, so the reply is always JSON
of the right shape; temperature 0 keeps results repeatable.
"""

import json
import logging

import requests

log = logging.getLogger("qa.llm")


class LlmError(Exception):
    pass


def _parse(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LlmError(f"Model returned invalid JSON: {exc}: {text[:300]}") from exc
    if not isinstance(data, dict):
        raise LlmError("Model returned JSON that is not an object")
    return data


class OllamaLlm:
    """Local model through Ollama's HTTP API (127.0.0.1:11434 - never expose that port)."""

    def __init__(self, host: str, model: str, num_ctx: int, num_thread: int | None):
        self.host = host.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_thread = num_thread

    @property
    def version(self) -> str:
        return f"ollama:{self.model}"

    def ask(self, system_prompt: str, transcript: str, schema: dict) -> dict:
        options = {"temperature": 0, "num_ctx": self.num_ctx}
        if self.num_thread:
            options["num_thread"] = self.num_thread
        try:
            res = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": transcript},
                    ],
                    "format": schema,
                    "options": options,
                    "stream": False,
                    "keep_alive": "30m",
                },
                timeout=3600,  # 7B on CPU can take several minutes per step
            )
        except requests.ConnectionError as exc:
            raise LlmError(f"Cannot reach Ollama at {self.host} - is it running? ({exc})") from exc
        if res.status_code >= 400:
            raise LlmError(f"Ollama HTTP {res.status_code}: {res.text[:300]}")
        body = res.json()
        if body.get("done_reason") == "length":
            raise LlmError("Ollama stopped at the context limit - raise QA_NUM_CTX")
        return _parse(body.get("message", {}).get("content", ""))

    def check(self) -> None:
        """Fail fast at start-up if Ollama is down or the model is not pulled."""
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=10).json()
        except Exception as exc:
            raise LlmError(f"Cannot reach Ollama at {self.host}: {exc}") from exc
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LlmError(f"Model {self.model} is not pulled. Run: ollama pull {self.model}")


class OpenAiCompatibleLlm:
    """Cloud LLM (QA_BACKEND=cloud) through any OpenAI-compatible chat-completions API."""

    def __init__(self, url: str, api_key: str, model: str):
        self.url = url
        self.api_key = api_key
        self.model = model

    @property
    def version(self) -> str:
        return f"api:{self.model}"

    def ask(self, system_prompt: str, transcript: str, schema: dict) -> dict:
        res = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": transcript},
                ],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "qa_result", "schema": schema, "strict": False}},
            },
            timeout=600,
        )
        if res.status_code >= 400:
            raise LlmError(f"LLM API HTTP {res.status_code}: {res.text[:300]}")
        return _parse(res.json()["choices"][0]["message"]["content"])

    def check(self) -> None:
        pass
