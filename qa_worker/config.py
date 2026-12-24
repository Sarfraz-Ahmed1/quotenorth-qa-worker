"""Settings, read from environment variables (or a .env file next to worker.py)."""

import os
from dataclasses import dataclass
from datetime import time
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=value lines. If a key appears twice, the last line wins;
    real environment variables (e.g. set by the service) win over the file."""
    if not path.is_file():
        return
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    for key, value in values.items():
        os.environ.setdefault(key, value)


def _parse_hours(spec: str):
    """'20:00-08:00' -> (time(20,0), time(8,0)); '' -> None (always active)."""
    spec = (spec or "").strip()
    if not spec:
        return None
    start, end = spec.split("-")
    to_time = lambda s: time(*[int(p) for p in s.strip().split(":")])
    return to_time(start), to_time(end)


@dataclass
class Settings:
    api_url: str
    api_token: str
    backend: str              # local | cloud | fake
    device: str               # cpu | cuda
    cpu_threads: int
    whisper_model: str
    whisper_beam_size: int
    llm_model: str
    ollama_host: str
    num_ctx: int
    max_output_tokens: int
    llm_timeout: int
    active_hours: object      # (start, end) or None
    timezone: str
    poll_seconds: int
    client_offset_seconds: float
    transcript_mode: str      # sequential (warm transfer: two different calls) | channels (two mics, same call)
    work_dir: Path
    request_timeout: int
    # cloud backend
    deepgram_api_key: str
    llm_api_url: str
    llm_api_key: str

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        _load_dotenv(env_file or Path(__file__).resolve().parent.parent / ".env")
        e = os.environ.get
        settings = cls(
            api_url=e("QA_API_URL", "").rstrip("/"),
            api_token=e("QA_API_TOKEN", ""),
            backend=e("QA_BACKEND", "local").lower(),
            device=e("QA_DEVICE", "cpu").lower(),
            cpu_threads=int(e("QA_CPU_THREADS", "4")),
            whisper_model=e("QA_WHISPER_MODEL", "large-v3-turbo"),
            whisper_beam_size=int(e("QA_WHISPER_BEAM_SIZE", "5")),
            llm_model=e("QA_LLM_MODEL", "qwen2.5:7b-instruct"),
            ollama_host=e("OLLAMA_HOST", "http://127.0.0.1:11434"),
            num_ctx=int(e("QA_NUM_CTX", "16384")),
            max_output_tokens=int(e("QA_MAX_OUTPUT_TOKENS", "2048")),
            llm_timeout=int(e("QA_LLM_TIMEOUT", "1800")),
            active_hours=_parse_hours(e("QA_ACTIVE_HOURS", "")),
            timezone=e("QA_TIMEZONE", "America/New_York"),
            poll_seconds=int(e("QA_POLL_SECONDS", "60")),
            client_offset_seconds=float(e("QA_CLIENT_OFFSET_SECONDS", "0")),
            transcript_mode=e("QA_TRANSCRIPT_MODE", "sequential").lower(),
            work_dir=Path(e("QA_WORK_DIR", str(Path(__file__).resolve().parent.parent / "tmp"))),
            request_timeout=int(e("QA_REQUEST_TIMEOUT", "60")),
            deepgram_api_key=e("DEEPGRAM_API_KEY", ""),
            llm_api_url=e("QA_LLM_API_URL", "https://api.openai.com/v1/chat/completions"),
            llm_api_key=e("QA_LLM_API_KEY", ""),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.api_url:
            raise SystemExit("QA_API_URL is not set (e.g. https://crm.example.com/api/qa)")
        if len(self.api_token) < 32:
            raise SystemExit("QA_API_TOKEN is missing or too short (must equal QA_WORKER_TOKEN in Laravel .env)")
        if self.backend not in ("local", "cloud", "fake"):
            raise SystemExit("QA_BACKEND must be local, cloud or fake")
        if self.transcript_mode not in ("sequential", "channels"):
            raise SystemExit("QA_TRANSCRIPT_MODE must be sequential or channels")
        if self.device not in ("cpu", "cuda"):
            raise SystemExit("QA_DEVICE must be cpu or cuda")
        if self.backend == "cloud" and not (self.deepgram_api_key and self.llm_api_key):
            raise SystemExit("QA_BACKEND=cloud needs DEEPGRAM_API_KEY and QA_LLM_API_KEY")
