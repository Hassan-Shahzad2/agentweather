import pytest
import requests

from src.ingestion import http


class FakeResponse:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text, self.headers = status, body or {}, "x", {}

    def json(self):
        return self._body


def test_retries_then_succeeds(monkeypatch):
    replies = [requests.ConnectionError(), FakeResponse(503), FakeResponse(200, {"ok": 1})]

    def fake_get(*a, **k):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(http.requests, "get", fake_get)
    waits = []
    assert http.get_json("https://x", {}, sleep=waits.append) == {"ok": 1}
    assert waits == [2.0, 4.0]                  # exponential backoff


def test_gives_up_without_showing_the_key(monkeypatch):
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: FakeResponse(401))
    with pytest.raises(RuntimeError) as e:
        http.get_json("https://x", {"appid": "SECRET123", "lat": 1}, sleep=lambda s: None)
    assert "SECRET123" not in str(e.value) and "HTTP 401" in str(e.value)


def test_daily_limit_stops_at_once(monkeypatch):
    class Limit(FakeResponse):
        def __init__(self):
            super().__init__(429)
            self.text = '{"error":true,"reason":"Daily API request limit exceeded."}'

    calls = []
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: calls.append(1) or Limit())
    with pytest.raises(http.DailyLimitError):
        http.get_json("https://x", {}, sleep=lambda s: None)
    assert len(calls) == 1                      # no pointless retries


def test_ordinary_429_is_still_retried(monkeypatch):
    replies = [FakeResponse(429), FakeResponse(200, {"ok": 1})]
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: replies.pop(0))
    assert http.get_json("https://x", {}, sleep=lambda s: None) == {"ok": 1}
