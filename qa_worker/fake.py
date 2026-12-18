"""QA_BACKEND=fake: no AI models, instant results. Only for testing the Laravel connection
(claiming jobs, downloading audio, posting results). Never use it for real QA."""

from pathlib import Path

from .transcribe import Segment


class FakeTranscriber:
    version = "fake-transcriber"

    def transcribe(self, path: Path) -> list[Segment]:
        if "agent" in path.name.lower():
            return [Segment(0.5, "Hi, this is a test call."), Segment(5.0, "Thanks, goodbye.")]
        return [Segment(2.0, "Hello?"), Segment(6.0, "Bye.")]


def sample_from_schema(schema: dict):
    """Smallest value that matches a JSON schema (first enum value, empty strings, false, null)."""
    if "enum" in schema:
        return schema["enum"][0]
    types = schema.get("type", "object")
    if isinstance(types, list):
        if "null" in types:
            return None
        types = types[0]
    if types == "object":
        return {k: sample_from_schema(v) for k, v in schema.get("properties", {}).items()}
    if types == "array":
        return []
    if types == "boolean":
        return False
    if types in ("integer", "number"):
        return 0
    return ""


class FakeLlm:
    version = "fake-llm"

    def ask(self, system_prompt: str, transcript: str, schema: dict) -> dict:
        data = sample_from_schema(schema)
        if "fields" in data:  # extraction: mark every field as not discussed
            for field in data["fields"].values():
                field["status"] = "not_discussed"
        if "call_outcome" in data:
            data["call_outcome"] = "hung_up"
            data["agent_introduced_clearly"] = True
            data["agent_polite"] = True
            data["client_summary"] = "Fake backend - test result only."
        return data

    def check(self) -> None:
        pass
