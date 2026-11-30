"""RunPod 템플릿 진입점(tools/runpod/pod_entry.sh)의 환경 변수 확인. 서버는 띄우지 않는다(POD_ENTRY_CHECK_ONLY=1)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "runpod" / "pod_entry.sh"
BASH = shutil.which("bash")
GOOD = {
    "VISION_API_KEY": "k" * 32,
    "VISION_CALLBACK_URL": "https://kosamigo.duckdns.org/internal/vision/events",
    "VISION_CALLBACK_SECRET": "s" * 32,
}

pytestmark = pytest.mark.skipif(BASH is None, reason="bash 없음")


def run_check(**overrides: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("VISION_")}
    env.update({**GOOD, **overrides, "POD_ENTRY_CHECK_ONLY": "1"})
    env = {k: v for k, v in env.items() if v != ""}
    return subprocess.run(
        [BASH, str(SCRIPT)], check=False, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30
    )


def test_passes_when_all_values_present():
    result = run_check()
    assert result.returncode == 0, result.stderr
    assert "통과" in result.stdout


@pytest.mark.parametrize("name", ["VISION_API_KEY", "VISION_CALLBACK_URL", "VISION_CALLBACK_SECRET"])
def test_fails_when_required_value_missing(name):
    result = run_check(**{name: ""})
    assert result.returncode != 0
    assert name in result.stderr


def test_fails_when_secret_too_short():
    result = run_check(VISION_CALLBACK_SECRET="short")
    assert result.returncode != 0
    assert "짧습니다" in result.stderr


@pytest.mark.parametrize("url", ["http://kosamigo.duckdns.org/internal/vision/events", "https://kosamigo.duckdns.org/api/x"])
def test_fails_when_callback_url_wrong_shape(url):
    result = run_check(VISION_CALLBACK_URL=url)
    assert result.returncode != 0
    assert "형태" in result.stderr


def test_allows_no_callback_only_when_opted_in():
    result = run_check(VISION_CALLBACK_URL="", VISION_CALLBACK_SECRET="", VISION_ALLOW_NO_CALLBACK="1")
    assert result.returncode == 0, result.stderr
    assert "콜백 없이" in result.stdout
