"""Run with:  python -m pytest tests -q   (no AI models needed)"""

import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa_worker.api import ResultRejected
from qa_worker.config import Settings, _parse_hours
from qa_worker.fake import FakeLlm, FakeTranscriber, sample_from_schema
from qa_worker.llm import LlmError, _parse
from qa_worker.runner import Worker
from qa_worker.transcribe import Segment, build_transcript, collapse_repeats, merge


def settings(tmp_path, **kw):
    base = dict(api_url="http://x/api/qa", api_token="t" * 40, backend="fake", device="cpu", cpu_threads=4,
                whisper_model="m", whisper_beam_size=5, llm_model="m", ollama_host="http://127.0.0.1:11434", num_ctx=16384, max_output_tokens=2048, llm_timeout=60,
                active_hours=None, timezone="America/New_York", poll_seconds=1, client_offset_seconds=0.0, transcript_mode="sequential",
                work_dir=tmp_path / "work", request_timeout=5, deepgram_api_key="", llm_api_url="", llm_api_key="")
    base.update(kw)
    return Settings(**base)


SCHEMA_EXTRACT = {"type": "object", "properties": {"fields": {"type": "object", "properties": {
    "first_name": {"type": "object", "properties": {
        "status": {"type": "string", "enum": ["stated", "confirmed", "not_discussed", "unclear"]},
        "value": {"type": "string"}, "evidence": {"type": "string"}, "timestamp": {"type": "string"}}}}}}}
SCHEMA_JUDGE = {"type": "object", "properties": {
    "call_outcome": {"type": "string", "enum": ["completed_transfer", "hung_up"]},
    "agent_polite": {"type": "boolean"}, "agent_introduced_clearly": {"type": "boolean"},
    "dnc_honored": {"type": ["boolean", "null"]}, "client_summary": {"type": "string"}}}
CONFIG = {"version": "abc", "extract_prompt": "x", "judge_prompt": "y",
          "extraction_schema": SCHEMA_EXTRACT, "judgment_schema": SCHEMA_JUDGE}


def test_merge_orders_by_time_and_labels():
    out = merge([Segment(0.5, "Hi"), Segment(4.0, "Great")], [Segment(2.0, "Hello"), Segment(3.0, " ")], 0.0)
    assert out.splitlines() == ["[AGENT 00000.5s] Hi", "[CLIENT 00002.0s] Hello", "[AGENT 00004.0s] Great"]


def test_merge_applies_client_offset():
    out = merge([Segment(1.0, "A")], [Segment(0.5, "C")], client_offset=1.0)
    assert out.splitlines()[0].startswith("[AGENT")


def test_active_hours_across_midnight(tmp_path):
    w = Worker(settings(tmp_path, active_hours=(time(20, 0), time(8, 0))), api=object(),
               transcriber=FakeTranscriber(), llm=FakeLlm())
    ny = ZoneInfo("America/New_York")
    assert w.seconds_until_active(datetime(2026, 12, 18, 23, 0, tzinfo=ny)) == 0
    assert w.seconds_until_active(datetime(2026, 12, 18, 3, 0, tzinfo=ny)) == 0
    assert w.seconds_until_active(datetime(2026, 12, 18, 19, 0, tzinfo=ny)) == 3600


def test_parse_hours():
    assert _parse_hours("") is None
    assert _parse_hours("20:00-08:30") == (time(20, 0), time(8, 30))


def test_sample_from_schema_handles_nullable_and_enum():
    data = sample_from_schema(SCHEMA_JUDGE)
    assert data["call_outcome"] == "completed_transfer" and data["dnc_honored"] is None


def test_parse_rejects_bad_json():
    assert _parse('```json\n{"a": 1}\n```') == {"a": 1}
    try:
        _parse("not json")
        assert False
    except LlmError:
        pass


class FakeApi:
    def __init__(self, reject=False):
        self.results, self.fails, self.reject = [], [], reject

    def config(self):
        return CONFIG

    def download(self, url, dest):
        dest.write_bytes(b"RIFF")
        return dest

    def post_result(self, review_id, payload):
        if self.reject:
            raise ResultRejected("422")
        self.results.append((review_id, payload))
        return {"qa_score": 90, "needs_human_review": False}

    def post_fail(self, review_id, error):
        self.fails.append((review_id, error))


JOB = {"id": 7, "call_key": "k", "attempt": 1,
       "agent_audio": {"url": "u1", "file_name": "3055551234_agent.wav"},
       "client_audio": {"url": "u2", "file_name": "3055551234_client.mp3"}}


def test_process_posts_result_and_deletes_audio(tmp_path):
    api = FakeApi()
    w = Worker(settings(tmp_path), api=api, transcriber=FakeTranscriber(), llm=FakeLlm())
    w.process(JOB)
    (rid, payload), = api.results
    assert rid == 7 and "=== CALL 1" in payload["transcript"] and "=== CALL 2" in payload["transcript"]
    assert payload["extraction"]["fields"]["first_name"]["status"] == "not_discussed"
    assert payload["model_versions"]["prompts"] == "abc"
    assert not (tmp_path / "work" / "review_7").exists()


def test_process_reports_failure(tmp_path):
    class Broken(FakeLlm):
        def ask(self, *a):
            raise LlmError("boom")

    api = FakeApi()
    Worker(settings(tmp_path), api=api, transcriber=FakeTranscriber(), llm=Broken()).process(JOB)
    assert api.fails and "boom" in api.fails[0][1] and not api.results


def test_rejected_result_is_not_reported_twice(tmp_path):
    api = FakeApi(reject=True)
    Worker(settings(tmp_path), api=api, transcriber=FakeTranscriber(), llm=FakeLlm()).process(JOB)
    assert api.fails == []


def test_both_ai_steps_share_the_transcript_prefix():
    from qa_worker.llm import build_messages
    a = build_messages("extract fields", "[AGENT 00001.0s] hi")
    b = build_messages("judge the call", "[AGENT 00001.0s] hi")
    assert a[0] == b[0]
    common = a[1]["content"].split("=== TASK ===")[0]
    assert b[1]["content"].startswith(common) and "[AGENT 00001.0s] hi" in common


def test_collapse_whisper_repeats():
    assert collapse_repeats("No. No. No. No. No. Okay.") == "No. No. [repeated] Okay."
    assert collapse_repeats("Yes, sure. No problem.") == "Yes, sure. No problem."
    assert collapse_repeats("Perfect. perfect! PERFECT. Perfect.") == "Perfect. perfect! [repeated]"


def test_sequential_transcript_keeps_calls_apart():
    call1 = [Segment(2.0, "Hi Sylvia, you own the home? Yes I own it."), Segment(3.0, "Yes I own it.")]
    call2 = [Segment(1.0, "Thank you for calling the Allstate office.")]
    out = build_transcript(call1, call2, "sequential").splitlines()
    assert out[0].startswith("=== CALL 1") and out[1] == "[00002.0s] Hi Sylvia, you own the home? Yes I own it."
    assert out[2] == "[00003.0s] Yes I own it."
    assert out[4].startswith("=== CALL 2") and out[5] == "[00001.0s] Thank you for calling the Allstate office."


def test_channels_mode_still_interleaves():
    out = build_transcript([Segment(4.0, "A")], [Segment(1.0, "C")], "channels").splitlines()
    assert out == ["[CLIENT 00001.0s] C", "[AGENT 00004.0s] A"]
