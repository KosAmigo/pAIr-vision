#!/usr/bin/env bash
# 영구 볼륨(RunPod Global 볼륨)을 쓰는 Pod 의 경로를 정한다. pod_entry.sh·start.sh·bootstrap.sh 가 맨 앞에서 source 한다.
# VISION_VOLUME(볼륨이 붙은 경로, 백엔드가 Pod 환경 변수로 넣는다)이 없으면 아무것도 바꾸지 않는다 -> 노트북·템플릿 방식은 그대로.
# 있으면 (이미 지정된 값은 덮지 않고) 다음을 볼륨 아래로 둔다:
#   WORK              $VISION_VOLUME/work              서버 로그
#   VISION_MODELS_DIR $VISION_VOLUME/models            모델 5개
#   HF_HOME, PIP_CACHE_DIR, TORCH_HOME                 $VISION_VOLUME/cache 아래 (재설치·재다운로드 때 재사용)
# 코드(저장소)와 가상환경은 볼륨에 두지 않는다: 코드는 켤 때마다 GitHub 에서 받고, 가상환경은 Pod 의 컨테이너 디스크($HOME/venv-vision)에
# 켤 때마다 새로 만든다. Global 볼륨은 이미 있는 파일을 덮어쓰거나 권한을 바꾸는 작업이 막혀(Operation not permitted)
# venv·pip 설치가 볼륨 위에서 실패한다(2026-12-01 RunPod 에서 확인). 모델 받기는 권한 경고만 나고 끝까지 된다.
if [ -n "${VISION_VOLUME:-}" ]; then
  if mkdir -p "$VISION_VOLUME/work" "$VISION_VOLUME/models" "$VISION_VOLUME/cache" 2>/dev/null; then
    export WORK="${WORK:-$VISION_VOLUME/work}"
    export VISION_VENV="${VISION_VENV:-${HOME:-/root}/venv-vision}"
    export VISION_MODELS_DIR="${VISION_MODELS_DIR:-$VISION_VOLUME/models}"
    export HF_HOME="${HF_HOME:-$VISION_VOLUME/cache/huggingface}"
    export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$VISION_VOLUME/cache/pip}"
    export TORCH_HOME="${TORCH_HOME:-$VISION_VOLUME/cache/torch}"
  else
    echo "[volume] 오류: VISION_VOLUME=$VISION_VOLUME 에 쓸 수 없습니다. 볼륨이 붙었는지 확인하세요." >&2
    exit 1
  fi
fi
