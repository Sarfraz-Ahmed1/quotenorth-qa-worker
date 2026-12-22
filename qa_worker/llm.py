"""The two LLM steps. Both get the TRANSCRIPT ONLY - never portal data (blueprint key design rule).

Prompts and JSON schemas come from Laravel (/api/qa/config), so they are edited in one place.
The schema is passed to the model as a structured-output format, so the reply is always JSON
of the right shape; temperature 0 keeps results repeatable.
"""

import json
import logging
import time

import requests

log = logging.getLogger("qa.llm")


class LlmError(Exception):
    pass


class LlmBadOutput(LlmError):
    """The model answered, but not with usable JSON. Worth one retry."""


def _parse(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LlmBadOutput(f"Model returned invalid JSON: {exc}: {text[:300]}") from exc
    if not isinstance(data, dict):
        raise LlmBadOutput("Model returned JSON that is not an object")
    return data


SHARED_SYSTEM = ("You analyze transcripts of outbound auto insurance calls. "
                 "The transcript comes first; the task instructions follow after it.")


def build_messages(instructions: str, transcript: str) -> list[dict]:
    """Transcript FIRST, instructions LAST. Both AI steps then start with exactly the same text,
    so the model can reuse what it already read in step 3 instead of reading the whole
    transcript again in step 4 (about 7 minutes saved per call on a laptop CPU)."""
    return [
        {"role": "system", "content": SHARED_SYSTEM},
        {"role": "user", "content": f"CALL TRANSCRIPT:\n{transcript}\n\n=== TASK ===\n{instructions}"},
    ]


class OllamaLlm:
    """Local model through Ollama's HTTP API (127.0.0.1:11434 - never expose that port)."""

    def __init__(self, host: str, model: str, num_ctx: int, num_thread: int | None,
                 max_output_tokens: int = 2048, timeout: int = 1800):
        self.host = host.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_thread = num_thread
        self.max_output_tokens = max_output_tokens  # hard cap: stops a model that keeps repeating itself
        self.timeout = timeout                      # seconds for one AI step

    @property
    def version(self) -> str:
        return f"ollama:{self.model}"

    def ask(self, system_prompt: str, transcript: str, schema: dict) -> dict:
        options = {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_output_tokens}
        if self.num_thread:
            options["num_thread"] = self.num_thread

        # Streamed, so progress can be logged and a stuck model is noticed instead of waiting an hour.
        started = time.monotonic()
        last_log = started
        parts, tokens, final = [], 0, {}
        try:
            with requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": build_messages(system_prompt, transcript),
                    "format": schema,
                    "options": options,
                    "stream": True,
                    "keep_alive": "30m",
                },
                stream=True,
                timeout=(10, self.timeout),  # reading the transcript (before the first word) can take minutes on a CPU
            ) as res:
                if res.status_code >= 400:
                    raise LlmError(f"Ollama HTTP {res.status_code}: {res.text[:300]}")
                for line in res.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise LlmError(f"Ollama error: {chunk['error']}")
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        tokens += 1
                    now = time.monotonic()
                    if tokens == 1 and piece:
                        log.info("  AI read the transcript in %.0fs, now writing the answer ...", now - started)
                    if now - last_log >= 60 and tokens:
                        log.info("  ... %d tokens written so far (%.0fs)", tokens, now - started)
                        last_log = now
                    if now - started > self.timeout:
                        raise LlmError(f"AI step took longer than QA_LLM_TIMEOUT ({self.timeout}s)")
                    if chunk.get("done"):
                        final = chunk
                        break
        except requests.Timeout as exc:
            raise LlmError(f"Ollama gave no answer within {self.timeout}s (QA_LLM_TIMEOUT)") from exc
        except requests.ConnectionError as exc:
            if "timed out" in str(exc).lower():  # a read timeout while streaming arrives as ConnectionError
                raise LlmError(f"Ollama went silent for {self.timeout}s (QA_LLM_TIMEOUT)") from exc
            raise LlmError(f"Cannot reach Ollama at {self.host} - is it running? ({exc})") from exc

        ns = 1e9
        prompt_n, prompt_t = final.get("prompt_eval_count", 0), final.get("prompt_eval_duration", 0) / ns
        out_n, out_t = final.get("eval_count", tokens), final.get("eval_duration", 0) / ns
        log.info("  AI step done: read %s tokens in %.0fs (%.1f/s), wrote %s tokens in %.0fs (%.1f/s)",
                 prompt_n, prompt_t, prompt_n / prompt_t if prompt_t else 0,
                 out_n, out_t, out_n / out_t if out_t else 0)

        if final.get("done_reason") == "length":
            raise LlmError(f"The AI hit the output limit of {self.max_output_tokens} tokens - it was probably "
                           "repeating itself. Raise QA_MAX_OUTPUT_TOKENS only if answers are genuinely that long.")
        return _parse("".join(parts))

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
                "messages": build_messages(system_prompt, transcript),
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
