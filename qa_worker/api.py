"""Client for the Laravel worker API (/api/qa/*). The worker never sees portal data."""

import logging
from pathlib import Path

import requests

log = logging.getLogger("qa.api")


class ApiError(Exception):
    pass


class ResultRejected(ApiError):
    """Laravel returned 422 and has already counted the failed attempt - do not call /fail again."""


class LaravelApi:
    def __init__(self, base_url: str, token: str, timeout: int = 60):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "quotenorth-qa-worker/1.0",
        })

    def _check(self, res: requests.Response, what: str) -> requests.Response:
        if res.status_code == 401:
            raise ApiError(f"{what}: unauthorized - QA_API_TOKEN does not match QA_WORKER_TOKEN in Laravel")
        if res.status_code >= 400:
            raise ApiError(f"{what}: HTTP {res.status_code} {res.text[:500]}")
        return res

    def config(self) -> dict:
        res = self.session.get(f"{self.base}/config", timeout=self.timeout)
        return self._check(res, "GET /config").json()

    def next_job(self) -> dict | None:
        """Claims the oldest pending call; None when the queue is empty (HTTP 204)."""
        res = self.session.get(f"{self.base}/next", timeout=self.timeout)
        if res.status_code == 204:
            return None
        return self._check(res, "GET /next").json()

    def download(self, url: str, dest: Path) -> Path:
        """Signed audio URL -> local file. The signature replaces the token, so no auth header is needed."""
        with requests.get(url, stream=True, timeout=(self.timeout, 600)) as res:
            self._check(res, f"download {dest.name}")
            with open(dest, "wb") as fh:
                for chunk in res.iter_content(chunk_size=1024 * 256):
                    fh.write(chunk)
        if dest.stat().st_size == 0:
            raise ApiError(f"download {dest.name}: empty file")
        return dest

    def post_result(self, review_id: int, payload: dict) -> dict:
        res = self.session.post(f"{self.base}/{review_id}/result", json=payload, timeout=self.timeout)
        if res.status_code == 422:
            # Laravel already counted this as a failed attempt.
            raise ResultRejected(f"Laravel rejected the result: {res.text[:1000]}")
        return self._check(res, "POST /result").json()

    def post_fail(self, review_id: int, error: str) -> None:
        try:
            res = self.session.post(f"{self.base}/{review_id}/fail", json={"error": error[:5000]}, timeout=self.timeout)
            self._check(res, "POST /fail")
        except Exception as exc:  # never crash the loop while reporting a failure
            log.error("Could not report failure for review %s: %s", review_id, exc)
