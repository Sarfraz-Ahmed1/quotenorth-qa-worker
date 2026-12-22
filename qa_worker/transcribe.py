"""Speech-to-text for the agent and client files, and merging them into one labeled script.

Each file is transcribed separately (blueprint step 4), every line is tagged [AGENT] or [CLIENT]
with its start time, and the lines are sorted by time into one conversation:

    [AGENT 0003.2s] Hi, this is Sam calling about your auto insurance.
    [CLIENT 0006.8s] Okay.

Never pass portal values (names, DOB...) to the model as a prompt - that biases the transcript.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import requests

log = logging.getLogger("qa.transcribe")


@dataclass
class Segment:
    start: float
    text: str


def merge(agent: list[Segment], client: list[Segment], client_offset: float = 0.0) -> str:
    """One script sorted by start time. client_offset shifts the client file if the dialer
    starts the two recordings at different moments (measure on real calls)."""
    lines = [(s.start, 0, "AGENT", s.text) for s in agent if s.text.strip()]
    lines += [(s.start + client_offset, 1, "CLIENT", s.text) for s in client if s.text.strip()]
    lines.sort(key=lambda x: (x[0], x[1]))
    return "\n".join(f"[{who} {max(start, 0):07.1f}s] {text.strip()}" for start, _, who, text in lines)


class WhisperTranscriber:
    """Local faster-whisper. Model loads once, on first use."""

    def __init__(self, model: str, device: str, cpu_threads: int, beam_size: int = 5):
        self.model_name = model
        self.device = device
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self._model = None

    @property
    def version(self) -> str:
        return f"faster-whisper:{self.model_name}:{self.device}:beam{self.beam_size}"

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # imported here so tests don't need it

            log.info("Loading Whisper %s on %s ...", self.model_name, self.device)
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type="int8" if self.device == "cpu" else "float16",
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe(self, path: Path) -> list[Segment]:
        segments, _info = self._load().transcribe(
            str(path),
            language="en",
            beam_size=self.beam_size,           # 1 = greedy: about 2x faster on CPU, slightly less accurate
            vad_filter=True,                    # skip silence / hold music
            condition_on_previous_text=False,   # fewer repeated / hallucinated lines
        )
        return [Segment(s.start, s.text.strip()) for s in segments]


class DeepgramTranscriber:
    """Cloud speech-to-text (QA_BACKEND=cloud). Check Deepgram's data-retention terms first:
    calls contain DOB and addresses."""

    URL = "https://api.deepgram.com/v1/listen"

    def __init__(self, api_key: str, model: str = "nova-3"):
        self.api_key = api_key
        self.model = model

    @property
    def version(self) -> str:
        return f"deepgram:{self.model}"

    def transcribe(self, path: Path) -> list[Segment]:
        with open(path, "rb") as fh:
            res = requests.post(
                self.URL,
                params={"model": self.model, "language": "en", "smart_format": "true",
                        "utterances": "true", "punctuate": "true"},
                headers={"Authorization": f"Token {self.api_key}", "Content-Type": "application/octet-stream"},
                data=fh,
                timeout=600,
            )
        res.raise_for_status()
        utterances = res.json().get("results", {}).get("utterances", []) or []
        return [Segment(float(u["start"]), u["transcript"]) for u in utterances]
