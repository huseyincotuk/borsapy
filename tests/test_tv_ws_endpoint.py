"""Tests for the WebSocket endpoint selection (prodata redirect).

TradingView started closing premium-token handshakes on the ``data`` host with
code 1000 after sending ``redirect_to_pro``, and began requiring the
``from=chart/`` + ``date`` query parameters and a browser-like handshake
User-Agent (canlı gözlem 2026-12-07). Fully mocked: no network access, no real
credentials; the token value never reaches the assertions.
"""

import json
import re
from unittest.mock import patch

import pytest

from borsapy._providers import tradingview as tv_module
from borsapy._providers.tradingview import TradingViewProvider

SECRET_TOKEN = "premium-token-value-not-a-secret-here"


@pytest.fixture
def tv_auth_state():
    """Isolate and restore the module-level auth credentials + guard."""
    saved = tv_module._auth_credentials
    saved_guard = tv_module._env_bootstrap_attempted
    tv_module._auth_credentials = None
    yield tv_module
    tv_module._auth_credentials = saved
    tv_module._env_bootstrap_attempted = saved_guard


class RecordingWebSocketApp:
    """WebSocketApp replacement that records the URL/headers it was given."""

    last_url = None
    last_header = None

    def __init__(self, url, on_open, on_message, on_error, header):
        type(self).last_url = url
        type(self).last_header = header
        self._on_open = on_open
        self._on_message = on_message

    def send(self, data):
        pass

    def run_forever(self):
        self._on_open(self)
        payload = json.dumps(
            {"m": "qsd", "p": ["qs", {"s": "BIST:THYAO", "v": {"lp": 10.0}}]}
        )
        self._on_message(self, f"~m~{len(payload)}~m~{payload}")

    def close(self):
        pass


def _get_quote_and_capture():
    with patch("websocket.WebSocketApp", RecordingWebSocketApp):
        TradingViewProvider().get_quote("THYAO")
    return RecordingWebSocketApp.last_url, RecordingWebSocketApp.last_header


def test_premium_token_connects_to_prodata_host(tv_auth_state):
    tv_auth_state._auth_credentials = {
        "session": "test-session-id",
        "session_sign": "test-session-sign",
        "auth_token": SECRET_TOKEN,
        "user": {"id": 1},
    }
    url, _header = _get_quote_and_capture()
    assert url.startswith("wss://prodata.tradingview.com/socket.io/websocket")


def test_anonymous_token_stays_on_data_host(tv_auth_state, monkeypatch):
    monkeypatch.delenv(tv_module._ENV_SESSION_VAR, raising=False)
    monkeypatch.delenv(tv_module._ENV_SESSION_SIGN_VAR, raising=False)
    tv_auth_state._env_bootstrap_attempted = True  # no env bootstrap in tests
    url, _header = _get_quote_and_capture()
    assert url.startswith("wss://data.tradingview.com/socket.io/websocket")


def test_handshake_requires_from_and_date_params(tv_auth_state):
    tv_auth_state._auth_credentials = {
        "session": "test-session-id",
        "session_sign": "",
        "auth_token": SECRET_TOKEN,
        "user": {"id": 1},
    }
    url, _header = _get_quote_and_capture()
    assert "from=chart%2F" in url
    assert "type=chart" in url
    assert re.search(r"[?&]date=\d{4}_\d{1,2}_\d{1,2}(&|$)", url)


def test_handshake_sends_browser_headers(tv_auth_state):
    tv_auth_state._auth_credentials = {
        "session": "test-session-id",
        "session_sign": "",
        "auth_token": SECRET_TOKEN,
        "user": {"id": 1},
    }
    _url, header = _get_quote_and_capture()
    assert header["Origin"] == "https://www.tradingview.com"
    assert header["User-Agent"].startswith("Mozilla/5.0 ")
