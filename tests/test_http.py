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
