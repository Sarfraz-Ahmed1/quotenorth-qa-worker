# QuoteNorth call-QA worker

This Python program does the AI part of call QA. It takes the next call from the Laravel portal,
transcribes the agent and client recordings, runs the two AI steps, and sends the results back.
Laravel then does the comparison, scoring and review flags.

```
Laravel /api/qa/next ──► download agent + client audio (signed URLs, 2 h)
                         ├─ transcribe each file (faster-whisper)
                         ├─ merge by time → [AGENT 00012.3s] … / [CLIENT 00015.0s] …
                         ├─ LLM step 1: extract field values   (transcript only)
                         ├─ LLM step 2: judge handling/consent/DNC (transcript only)
                         └─ POST /api/qa/{id}/result  (or /fail) → delete local audio
```

The worker never receives portal data, which is the blueprint's "extract blind, then compare" rule.
Prompts and JSON schemas are not stored here. The worker downloads them from Laravel (`resources/qa/`)
for every call, so you edit them in one place.

## Files

| File | What it does |
|---|---|
| `worker.py` | Command-line entry point (run, check, transcribe, analyze) |
| `qa_worker/runner.py` | Main loop: active hours, claiming calls, retries, cleanup |
| `qa_worker/transcribe.py` | faster-whisper (local) or Deepgram (cloud), and merging the two sides |
| `qa_worker/llm.py` | Ollama (local) or an OpenAI-compatible API (cloud), with JSON-schema output |
| `qa_worker/api.py` | Laravel API client |
| `qa_worker/fake.py` | Test backend with no AI, for checking the Laravel connection |
| `deploy/qa-worker.ini` | Supervisor program |

## Install on the VPS (Phase 1, CPU) — AlmaLinux 9, as root

```bash
dnf install -y epel-release
dnf install -y supervisor python3.11 python3.11-pip
systemctl enable --now supervisord

# Ollama: listens on 127.0.0.1:11434. NEVER open that port in the firewall (no authentication).
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b-instruct

# Worker in its own user and virtualenv
useradd -m qaworker
mkdir -p /opt/qa-worker
# copy this folder's contents to /opt/qa-worker (git clone, scp or the cPanel file manager)
chown -R qaworker /opt/qa-worker
sudo -u qaworker python3.11 -m venv /opt/qa-worker/venv
sudo -u qaworker /opt/qa-worker/venv/bin/pip install -r /opt/qa-worker/requirements.txt

# Settings
cp /opt/qa-worker/.env.example /opt/qa-worker/.env
nano /opt/qa-worker/.env      # QA_API_URL, QA_API_TOKEN, QA_ACTIVE_HOURS
chmod 600 /opt/qa-worker/.env && chown qaworker /opt/qa-worker/.env

# Check everything before starting
sudo -u qaworker /opt/qa-worker/venv/bin/python /opt/qa-worker/worker.py check

# Run under Supervisor
cp /opt/qa-worker/deploy/qa-worker.ini /etc/supervisord.d/
supervisorctl reread && supervisorctl update && supervisorctl status
tail -f /var/log/qa-worker.log
```

The first run downloads the Whisper model (about 1.6 GB) into the `qaworker` user's cache.

On the Laravel side, `QA_WORKER_TOKEN` in the portal's `.env` must equal `QA_API_TOKEN` here,
and `QA_ENABLED=true` must be set so recordings get picked up from Google Drive.

## Commands

```bash
python worker.py check                          # Laravel reachable? Ollama up and model pulled? Whisper installed?
python worker.py transcribe agent.wav client.wav    # merged transcript only - use for the alignment test
python worker.py analyze agent.wav client.wav       # transcript + both AI steps as JSON; sends nothing to Laravel
python worker.py --once                         # process one call from the queue, then exit
python worker.py                                # run forever (Supervisor does this)
python -m pytest tests -q                       # unit tests, no models needed
```

## Rollout checklist (blueprint section 9)

1. **Connection test:** set `QA_BACKEND=fake`, upload one test pair to Drive, and run `python worker.py --once`.
   The call should show up in Call QA as done, with all fields "not asked". Then set `QA_BACKEND=local` again.
2. **Alignment test:** run `transcribe` on 5 real calls. If the client's lines are consistently early or late,
   set `QA_CLIENT_OFFSET_SECONDS`.
3. **Accuracy test:** have a person QA about 50 calls by hand, run the same calls through the worker overnight,
   and compare field by field. The `timings` on each review show how long each step took.
4. **Tune:** change the thresholds and aliases in Laravel's `config/qa.php`, and the prompts in `resources/qa/`.
5. **Phase 2:** on a GPU, set `QA_DEVICE=cuda`, `QA_LLM_MODEL=qwen2.5:14b-instruct` and, in Laravel, `QA_JOB_TIMEOUT=20`.
   For cloud, set `QA_BACKEND=cloud` with the API keys.

## Behaviour notes

- **Active hours:** with `QA_ACTIVE_HOURS=20:00-08:00` and `QA_TIMEZONE`, the worker sleeps outside that window.
  A call that is already running finishes.
- **Stopping:** stopping (Supervisor, Ctrl-C) lets the current call finish first. If the worker is killed,
  Laravel's `qa:reset-stuck` puts the call back in the queue after `QA_JOB_TIMEOUT`.
- **Failures:** any error is reported to `/fail`. Laravel retries up to 3 times, then marks the call failed
  and sends it to human review. If the AI returns invalid JSON, the worker retries that step once first.
- **Audio files:** these are deleted after every call, whether it succeeded or failed.
- **What was tested:** the loop, the Laravel API and the Ollama request format, against a copy of the portal with a
  stand-in model. The first real run with Whisper and Qwen on the VPS still needs to be done (the `check` command,
  then `analyze` on a real call).
