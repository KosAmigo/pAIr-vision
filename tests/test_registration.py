"""추론 서버 주소 자동 등록: Pod 가 켜지면 자기 공개 주소를 백엔드에 서명해서 알린다."""

import asyncio
import json

import httpx
import pytest

from pair_vision.auth.signing import verify
from pair_vision.config import ConfigError, Settings
from pair_vision.evidence.registration import (
    Registrar,
    public_url_from_env,
    register_url_from_callback,
)

CALLBACK = "https://kosamigo.duckdns.org/internal/vision/events"
BASE_ENV = {"VISION_API_KEY": "k" * 32, "VISION_CALLBACK_URL": CALLBACK, "VISION_CALLBACK_SECRET": "s" * 32}


def test_public_url_built_from_runpod_pod_id():
    assert public_url_from_env({"RUNPOD_POD_ID": "abc123xyz", "VISION_PORT": "8000"}) == \
        "https://abc123xyz-8000.proxy.runpod.net"


def test_public_url_override_wins_and_trailing_slash_removed():
    env = {"RUNPOD_POD_ID": "abc123xyz", "VISION_PUBLIC_URL": "https://other-8000.proxy.runpod.net/"}
    assert public_url_from_env(env) == "https://other-8000.proxy.runpod.net"


def test_public_url_empty_outside_runpod():
    assert public_url_from_env({}) == ""


def test_register_url_derived_from_callback_url():
    assert register_url_from_callback(CALLBACK) == "https://kosamigo.duckdns.org/internal/vision/register"


def test_register_url_not_derived_from_unexpected_callback_path():
    assert register_url_from_callback("https://x.test/hooks") == ""


def test_settings_enable_registration_on_runpod_with_callback():
    s = Settings.from_env({**BASE_ENV, "RUNPOD_POD_ID": "abc123xyz"})
    assert s.public_url == "https://abc123xyz-8000.proxy.runpod.net"
    assert s.register_url == "https://kosamigo.duckdns.org/internal/vision/register"


def test_settings_registration_off_without_pod_or_when_disabled():
    assert Settings.from_env(BASE_ENV).register_url == ""
    assert Settings.from_env({**BASE_ENV, "RUNPOD_POD_ID": "abc123xyz", "VISION_REGISTER": "0"}).register_url == ""


def test_settings_reject_explicit_register_url_without_callback_secret():
    env = {"VISION_API_KEY": "k" * 32, "VISION_REGISTER_URL": "https://x.test/internal/vision/register",
           "RUNPOD_POD_ID": "abc123xyz"}
    with pytest.raises(ConfigError):
        Settings.from_env(env)


def make_registrar(statuses):
    calls = []
    it = iter(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        s = next(it, 200)
        if isinstance(s, Exception):
            raise s
        return httpx.Response(s, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    registrar = Registrar("https://b.test/internal/vision/register", "https://pod-8000.proxy.runpod.net",
                          "k1", "sec", client, clock=lambda: 1764000000.0)
    return registrar, calls


async def test_register_once_sends_signed_url():
    registrar, calls = make_registrar([200])
    assert await registrar.register_once() is True
    req = calls[0]
    assert json.loads(req.content) == {"url": "https://pod-8000.proxy.runpod.net"}
    assert req.headers["X-Vision-Key-Id"] == "k1"
    assert req.headers["X-Vision-Timestamp"] == "1764000000"
    assert verify("sec", "1764000000", req.content, req.headers["X-Vision-Signature"])


@pytest.mark.parametrize("outcome", [403, 404, 500, httpx.ConnectError("down")])
async def test_register_once_reports_failure_without_raising(outcome):
    registrar, _ = make_registrar([outcome])
    assert await registrar.register_once() is False


async def test_run_keeps_going_after_unexpected_error(monkeypatch):
    registrar, _ = make_registrar([200])
    attempts = []

    async def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.InvalidURL("bad url")
        return True

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(registrar, "register_once", flaky)
    monkeypatch.setattr("pair_vision.evidence.registration.asyncio.sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await registrar.run(interval_s=1)
    assert len(attempts) == 2
