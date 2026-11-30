"""GPU 이미지(Dockerfile.gpu)·GHCR 빌드 워크플로·사전 설치 기동 모드의 로컬 점검. 도커·GPU 없이 돌 수 있는 것만 본다."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "build-gpu-image.yml").read_text(encoding="utf-8"))
START = ROOT / "tools" / "runpod" / "start.sh"
BASH = shutil.which("bash")
KEY = "k" * 32


def run_start(**env_over: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("VISION_")}
    env.update({"START_CHECK_ONLY": "1", **env_over})
    env = {k: v for k, v in env.items() if v != ""}
    return subprocess.run([BASH, str(START)], check=False, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=30)


# --- start.sh 사전 설치 모드 -------------------------------------------------------------------------------------

@pytest.mark.skipif(BASH is None, reason="bash 없음")
def test_prebuilt_mode_skips_bootstrap_and_uses_image_python():
    result = run_start(VISION_API_KEY=KEY, VISION_PREBUILT="1")
    assert result.returncode == 0, result.stderr
    assert "prebuilt=1" in result.stdout
    assert "python=python" in result.stdout
    assert "[1/3]" not in result.stdout  # bootstrap.sh 가 돌지 않았다


@pytest.mark.skipif(BASH is None, reason="bash 없음")
def test_prebuilt_mode_still_requires_api_key():
    result = run_start(VISION_API_KEY="", VISION_PREBUILT="1")
    assert result.returncode != 0
    assert "VISION_API_KEY" in result.stderr


# --- Dockerfile.gpu ----------------------------------------------------------------------------------------------

def test_image_defaults_match_contract():
    for default in ("VISION_DETECTOR=real", "VISION_BATCH=1", "VISION_MODELS_DIR=/models", "VISION_PREBUILT=1"):
        assert default in DOCKERFILE


def test_image_does_not_bake_in_secrets():
    # 비밀 3개는 Pod 환경 변수로만 받는다. ENV/ARG 로 값을 넣지 않는다.
    for name in ("VISION_API_KEY", "VISION_CALLBACK_SECRET", "VISION_CALLBACK_URL"):
        assert not re.search(rf"^\s*(ENV|ARG)\s+{name}\b", DOCKERFILE, re.M)
        assert not re.search(rf"\b{name}=\S", DOCKERFILE.split("# 이미지 기본값")[1].split("EXPOSE")[0].replace(
            "VISION_API_KEY, VISION_CALLBACK_SECRET, VISION_CALLBACK_URL", ""))


def test_image_installs_gpu_runtime_and_verifies_models():
    assert "onnxruntime-gpu" in DOCKERFILE
    assert "setup_models.py --models-dir /models" in DOCKERFILE  # lock 의 sha256 검증 포함
    assert "constraints" in DOCKERFILE  # 베이스의 torch 를 pip 가 바꾸지 못하게 고정


def test_image_starts_server_through_pod_entry_on_port_8000():
    assert re.search(r'^CMD \["bash", "/app/tools/runpod/pod_entry.sh"\]', DOCKERFILE, re.M)
    assert "EXPOSE 8000" in DOCKERFILE


def test_image_copies_every_file_the_server_reads_at_start():
    for needle in ("COPY src ./src", "COPY configs ./configs", "COPY tools/runpod ./tools/runpod"):
        assert needle in DOCKERFILE
    for rel in ("configs/models.lock", "configs/rules.default.yaml", "tools/runpod/pod_entry.sh"):
        assert (ROOT / rel).is_file()


def test_dockerignore_keeps_local_weights_out_of_build_context():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert "models" in ignored and ".git" in ignored


# --- GitHub Actions 워크플로 -------------------------------------------------------------------------------------

def _on() -> dict:
    return WORKFLOW.get("on") or WORKFLOW[True]  # YAML 이 on 키를 True 로 읽는다


def test_workflow_triggers_on_main_push_and_manual_run():
    on = _on()
    assert on["push"]["branches"] == ["main"]
    assert "workflow_dispatch" in on


def test_workflow_pushes_gpu_and_sha_tags_to_ghcr():
    steps = WORKFLOW["jobs"]["build"]["steps"]
    build = next(s for s in steps if str(s.get("uses", "")).startswith("docker/build-push-action"))
    assert build["with"]["file"] == "Dockerfile.gpu"
    assert build["with"]["push"] is True
    tags = build["with"]["tags"]
    assert "ghcr.io/kosamigo/pair-vision" in WORKFLOW["env"]["IMAGE"]
    assert "env.IMAGE }}:gpu" in tags
    assert "steps.tags.outputs.sha" in tags
    assert WORKFLOW["permissions"]["packages"] == "write"


def test_workflow_frees_disk_before_building():
    steps = WORKFLOW["jobs"]["build"]["steps"]
    names = [str(s.get("name", s.get("uses", ""))) for s in steps]
    free = next(i for i, n in enumerate(names) if "디스크" in n)
    build = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("docker/build-push-action"))
    assert free < build
    assert "rm -rf" in steps[free]["run"]


def test_workflow_never_makes_package_public():
    text = (ROOT / ".github" / "workflows" / "build-gpu-image.yml").read_text(encoding="utf-8")
    assert "visibility" not in text.lower().replace("공개 범위", "")
