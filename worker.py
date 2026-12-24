#!/usr/bin/env python3
"""QuoteNorth call-QA worker.

    python worker.py                      run forever (Supervisor runs this)
    python worker.py --once               process at most one call, then exit
    python worker.py check                test the Laravel connection, prompts and models
    python worker.py transcribe A.wav C.wav   print the merged transcript (alignment test)
    python worker.py analyze A.wav C.wav      transcript + both AI steps, printed as JSON
                                              (nothing is sent to Laravel)

Settings come from environment variables or a .env file next to this script (see .env.example).
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from qa_worker.api import LaravelApi
from qa_worker.config import Settings
from qa_worker.runner import Worker
from qa_worker.transcribe import build_transcript


def main() -> int:
    parser = argparse.ArgumentParser(description="QuoteNorth call-QA worker")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "check", "transcribe", "analyze"])
    parser.add_argument("files", nargs="*", help="agent and client audio files (transcribe / analyze)")
    parser.add_argument("--once", action="store_true", help="process at most one call, then exit")
    parser.add_argument("--env", help="path to a .env file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    for noisy in ("urllib3", "faster_whisper", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings.load(Path(args.env) if args.env else None)

    # QA_LOG_FILE: also write the log to a file (needed when the worker runs as a background
    # task with no console). Rotates at 10 MB, keeps 5 old files.
    log_file = os.environ.get("QA_LOG_FILE", "").strip()
    if log_file:
        from logging.handlers import RotatingFileHandler
        path = Path(log_file)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
    worker = Worker(settings)

    if args.command == "run":
        worker.run(once=args.once)
        return 0

    if args.command == "check":
        return check(worker)

    if len(args.files) != 2:
        parser.error(f"{args.command} needs two files: AGENT_FILE CLIENT_FILE")
    agent, client = (Path(f) for f in args.files)
    for f in (agent, client):
        if not f.is_file():
            parser.error(f"file not found: {f}")

    if args.command == "transcribe":
        print(build_transcript(worker.transcriber.transcribe(agent), worker.transcriber.transcribe(client),
                               settings.transcript_mode, settings.client_offset_seconds))
        return 0

    payload = worker.analyze(agent, client, worker.api.config())
    print(payload["transcript"], end="\n\n")
    print(json.dumps({k: payload[k] for k in ("extraction", "judgment", "model_versions", "timings")}, indent=2))
    return 0


def check(worker: Worker) -> int:
    ok = True
    try:
        cfg = worker.api.config()
        print(f"[ok]   Laravel API reachable, prompts version {cfg['version']}")
    except Exception as exc:
        print(f"[FAIL] Laravel API: {exc}")
        ok = False
    try:
        worker.llm.check()
        print(f"[ok]   LLM ready: {worker.llm.version}")
    except Exception as exc:
        print(f"[FAIL] LLM: {exc}")
        ok = False
    if worker.s.backend == "local":
        try:
            import faster_whisper  # noqa: F401
            print(f"[ok]   faster-whisper installed (model {worker.s.whisper_model} downloads on first use)")
        except ImportError:
            print("[FAIL] faster-whisper is not installed: pip install -r requirements.txt")
            ok = False
    wait = worker.seconds_until_active()
    print(f"[info] active hours: {worker.s.active_hours or 'always'}"
          + (f" - next window opens in {wait / 3600:.1f} h" if wait else " - active now"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
