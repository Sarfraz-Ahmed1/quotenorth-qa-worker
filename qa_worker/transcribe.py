"""Speech-to-text for the two recordings of a call, and joining them into one script for the AI.

Two recording layouts are supported (QA_TRANSCRIPT_MODE):

  sequential (default) - warm transfers, as QuoteNorth's dialer records them:
      *_agent  = call 1, the qualification call: our agent + the customer, mixed in one recording
      *_client = call 2, the warm transfer: licensed agency + our agent's introduction + the customer
      The two are different conversations, so they are written one after the other:

        === CALL 1: QUALIFICATION CALL ... ===
        [00003.2s] Hi, this is Sam calling about your auto insurance. Okay.
        === CALL 2: WARM TRANSFER ... ===
        [00001.0s] Thank you for calling ...

  channels - the two files are the agent's and the customer's microphones of the SAME conversation;
      lines are tagged [AGENT] / [CLIENT] and interleaved by time.

Never pass portal values (names, DOB...) to the model as a prompt - that biases the transcript.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import requests

log = logging.getLogger("qa.transcribe")


@dataclass
class Segment:
    start: float
    text: str


CALL1_HEADER = ("=== CALL 1: QUALIFICATION CALL - our agent and the customer in ONE mixed recording "
                "(speakers are not labeled) ===")
CALL2_HEADER = ("=== CALL 2: WARM TRANSFER - the licensed insurance agency answers, our agent introduces the "
                "customer and then leaves, the licensed agent continues with the customer. ONE mixed recording "
                "(speakers are not labeled); its start may overlap the end of call 1 ===")


def collapse_repeats(text: str, keep: int = 2) -> str:
    """Whisper sometimes gets stuck repeating a sentence ("No. No. No. No. ...", "Perfect. Perfect. ...")
    on silence or hold music. Keep at most `keep` copies of a sentence repeated back to back."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out, last, count = [], None, 0
    for sentence in sentences:
        key = re.sub(r"[^a-z0-9]", "", sentence.lower())
        count = count + 1 if key and key == last else 1
        last = key
        if count <= keep:
            out.append(sentence)
        elif count == keep + 1:
            out[-1] = out[-1] + " [repeated]"
    return " ".join(out)


def clean(segments: list[Segment]) -> list[Segment]:
    """Collapse repeats inside each segment and drop segments that just repeat the previous one."""
    result, previous = [], None
    for s in segments:
        text = collapse_repeats(s.text)
        key = re.sub(r"[^a-z0-9]", "", text.lower())
        if not key or key == previous:
            continue
        previous = key
        result.append(Segment(s.start, text))
    return result


def merge_sequential(call1: list[Segment], call2: list[Segment]) -> str:
    """Warm-transfer layout: call 1 in full, then call 2 in full (each with its own timeline)."""
    parts = [CALL1_HEADER]
    parts += [f"[{s.start:07.1f}s] {s.text.strip()}" for s in clean(call1)] or ["[no speech detected]"]
    parts += ["", CALL2_HEADER]
    parts += [f"[{s.start:07.1f}s] {s.text.strip()}" for s in clean(call2)] or ["[no speech detected - "
                                                                                 "the transfer may not have happened]"]
    return "\n".join(parts)


def build_transcript(agent: list[Segment], client: list[Segment], mode: str = "sequential",
                     client_offset: float = 0.0) -> str:
    if mode == "channels":
        return merge(clean(agent), clean(client), client_offset)
    return merge_sequential(agent, client)


def merge(agent: list[Segment], client: list[Segment], client_offset: float = 0.0) -> str:
    """One script sorted by start time. client_offset shifts the client file if the dialer
    starts the two recordings at different moments (measure on real calls)."""
    lines = [(s.start, 0, "AGENT", s.text) for s in agent if s.text.strip()]
    lines += [(s.start + client_offset, 1, "CLIENT", s.text) for s in client if s.text.strip()]
    lines.sort(key=lambda x: (x[0], x[1]))
    return "\n".join(f"[{who} {max(start, 0):07.1f}s] {text.strip()}" for start, _, who, text in lines)


def _add_windows_cuda_dlls() -> None:
    """On Windows, Whisper on an NVIDIA GPU needs NVIDIA's cuBLAS and cuDNN DLLs. They are installed
    as pip packages (requirements-gpu.txt) into venv\\Lib\\site-packages\\nvidia\\*\\bin; add those folders
    to the DLL search path so nothing has to be copied or added to PATH by hand."""
    import os
    import sys

    if os.name != "nt":
        return
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            log.info("Using NVIDIA libraries from %s", bin_dir)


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
            if self.device == "cuda":
                _add_windows_cuda_dlls()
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
