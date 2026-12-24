"""Main loop (blueprint processing steps 3-7):

  claim job -> download both files -> transcribe each -> merge -> LLM extract -> LLM judge
  -> POST result (or /fail) -> delete local audio
"""

import logging
import shutil
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .api import ApiError, LaravelApi, ResultRejected
from .config import Settings
from .llm import LlmBadOutput, OllamaLlm, OpenAiCompatibleLlm
from .transcribe import DeepgramTranscriber, WhisperTranscriber, build_transcript

log = logging.getLogger("qa.worker")


def build_backends(s: Settings):
    if s.backend == "fake":
        from .fake import FakeLlm, FakeTranscriber
        return FakeTranscriber(), FakeLlm()
    if s.backend == "cloud":
        return (DeepgramTranscriber(s.deepgram_api_key),
                OpenAiCompatibleLlm(s.llm_api_url, s.llm_api_key, s.llm_model))
    return (WhisperTranscriber(s.whisper_model, s.device, s.cpu_threads, s.whisper_beam_size),
            OllamaLlm(s.ollama_host, s.llm_model, s.num_ctx, s.cpu_threads if s.device == "cpu" else None,
                      s.max_output_tokens, s.llm_timeout))


class Worker:
    def __init__(self, settings: Settings, api: LaravelApi | None = None, transcriber=None, llm=None):
        self.s = settings
        self.api = api or LaravelApi(settings.api_url, settings.api_token, settings.request_timeout)
        if transcriber is None or llm is None:
            transcriber, llm = build_backends(settings)
        self.transcriber = transcriber
        self.llm = llm
        self.stop = False

    # ------------------------------------------------------------------ schedule

    def seconds_until_active(self, now: datetime | None = None) -> float:
        """0 when inside QA_ACTIVE_HOURS (or none set), else seconds until the window opens."""
        if not self.s.active_hours:
            return 0
        tz = ZoneInfo(self.s.timezone)
        now = now.astimezone(tz) if now else datetime.now(tz)
        start, end = self.s.active_hours
        t = now.time()
        inside = (start <= t < end) if start < end else (t >= start or t < end)  # window may cross midnight
        if inside:
            return 0
        opens = now.replace(hour=start.hour, minute=start.minute, second=0, microsecond=0)
        if opens <= now:
            opens += timedelta(days=1)
        return (opens - now).total_seconds()

    # ------------------------------------------------------------------ one job

    def ask(self, prompt: str, transcript: str, schema: dict) -> dict:
        try:
            return self.llm.ask(prompt, transcript, schema)
        except LlmBadOutput as exc:  # only retry unusable JSON; a timeout would just repeat
            log.warning("LLM returned unusable output (%s) - retrying once", exc)
            return self.llm.ask(prompt, transcript, schema)

    def analyze(self, agent_path: Path, client_path: Path, config: dict) -> dict:
        """Transcribe + both LLM steps. Returns the payload for POST /result."""
        timings = {}
        t = time.monotonic()
        log.info("Step 1/4: transcribing agent audio ...")
        agent = self.transcriber.transcribe(agent_path)
        timings["transcribe_agent_s"] = round(time.monotonic() - t, 1)

        t = time.monotonic()
        log.info("Step 2/4: transcribing client audio ... (agent took %.0fs)", timings["transcribe_agent_s"])
        client = self.transcriber.transcribe(client_path)
        timings["transcribe_client_s"] = round(time.monotonic() - t, 1)

        transcript = build_transcript(agent, client, self.s.transcript_mode, self.s.client_offset_seconds)
        if not transcript.strip():
            transcript = "[no speech detected in either recording]"
        audio_s = max([s.start for s in agent + client] or [0])
        timings["audio_length_s"] = round(audio_s, 1)

        t = time.monotonic()
        log.info("Step 3/4: AI extracting field values ... (client took %.0fs, transcript %d chars)",
                 timings["transcribe_client_s"], len(transcript))
        extraction = self.ask(config["extract_prompt"], transcript, config["extraction_schema"])
        timings["extract_s"] = round(time.monotonic() - t, 1)

        t = time.monotonic()
        log.info("Step 4/4: AI judging the call ... (extraction took %.0fs)", timings["extract_s"])
        judgment = self.ask(config["judge_prompt"], transcript, config["judgment_schema"])
        timings["judge_s"] = round(time.monotonic() - t, 1)
        log.info("Timings: %s", ", ".join(f"{k}={v}" for k, v in timings.items()))

        return {
            "transcript": transcript,
            "extraction": extraction,
            "judgment": judgment,
            "model_versions": {
                "transcriber": self.transcriber.version,
                "llm": self.llm.version,
                "prompts": config.get("version"),
            },
            "timings": timings,
        }

    def process(self, job: dict) -> None:
        review_id = job["id"]
        work = self.s.work_dir / f"review_{review_id}"
        work.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        log.info("Review %s (%s): started, attempt %s", review_id, job.get("call_key"), job.get("attempt"))

        try:
            config = self.api.config()  # prompts/schemas may have changed in Laravel
            ext = lambda name: Path(name).suffix or ".wav"
            agent = self.api.download(job["agent_audio"]["url"], work / f"agent{ext(job['agent_audio']['file_name'])}")
            client = self.api.download(job["client_audio"]["url"], work / f"client{ext(job['client_audio']['file_name'])}")

            payload = self.analyze(agent, client, config)
            payload["timings"]["total_s"] = round(time.monotonic() - started, 1)

            res = self.api.post_result(review_id, payload)
            log.info("Review %s: done in %.0fs - score %s, needs review: %s",
                     review_id, payload["timings"]["total_s"], res.get("qa_score"), res.get("needs_human_review"))
        except ResultRejected as exc:
            log.error("Review %s: %s", review_id, exc)  # Laravel already counted the attempt
        except Exception as exc:
            log.exception("Review %s: failed", review_id)
            self.api.post_fail(review_id, f"{type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(work, ignore_errors=True)  # never keep call audio on the worker

    # ------------------------------------------------------------------ loop

    def run(self, once: bool = False) -> None:
        signal.signal(signal.SIGTERM, self._request_stop)
        signal.signal(signal.SIGINT, self._request_stop)
        self.s.work_dir.mkdir(parents=True, exist_ok=True)
        log.info("QA worker started (backend=%s, device=%s, model=%s, active hours=%s %s)",
                 self.s.backend, self.s.device, self.s.llm_model, self.s.active_hours or "always", self.s.timezone)

        errors = 0
        while not self.stop:
            wait = self.seconds_until_active()
            if wait > 0:
                if once:
                    log.info("Outside active hours - nothing to do.")
                    return
                log.info("Outside active hours - sleeping %.0f min", wait / 60)
                self._sleep(min(wait, 900))
                continue

            try:
                job = self.api.next_job()
                errors = 0
            except Exception as exc:
                errors += 1
                delay = min(60 * errors, 600)
                log.error("Cannot reach Laravel (%s) - retrying in %ss", exc, delay)
                if once:
                    return
                self._sleep(delay)
                continue

            if job is None:
                if once:
                    log.info("Queue is empty.")
                    return
                self._sleep(self.s.poll_seconds)
                continue

            self.process(job)
            if once:
                return

        log.info("QA worker stopped.")

    def _request_stop(self, *_):
        log.info("Stop requested - finishing the current call first.")
        self.stop = True

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self.stop and time.monotonic() < end:
            time.sleep(min(1, end - time.monotonic()))
