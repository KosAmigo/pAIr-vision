#!/usr/bin/env bash
# 준비(bootstrap.sh)를 확인한 뒤 서버를 실행한다. RunPod 템플릿으로 자동 기동하려면 이 파일이 아니라
# tools/runpod/pod_entry.sh 를 쓴다(저장소 받기·환경 변수 확인·Jupyter 유지·로그 저장). 절차: README.md "RunPod 준비" > "직접 기동"
# 설치를 미리 끝낸 GPU 이미지(Dockerfile.gpu)에서는 VISION_PREBUILT=1 이다: bootstrap(설치·모델 받기)을 건너뛰고 이미지의 python 으로 바로 띄운다.
# 필요한 환경 변수: VISION_API_KEY (필수), VISION_CALLBACK_URL·VISION_CALLBACK_SECRET (백엔드로 이벤트를 보낼 때)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$(dirname "${BASH_SOURCE[0]}")/volume_env.sh"
pick_work() {  # 코드·가상환경·모델을 둘 폴더. /workspace 는 쓰지 않는다(권한 문제): 지정값 > 홈 > /tmp > 현재 폴더
  local c
  for c in "${WORK:-}" "${HOME:-/tmp}/pair-vision-work" /tmp/pair-vision-work "$PWD/pair-vision-work"; do
    [ -n "$c" ] || continue
    if mkdir -p "$c" 2>/dev/null && touch "$c/.write-test" 2>/dev/null; then rm -f "$c/.write-test"; echo "$c"; return 0; fi
  done
  echo "쓸 수 있는 폴더가 없습니다" >&2; return 1
}
WORK="$(pick_work)"
: "${VISION_API_KEY:?VISION_API_KEY 환경 변수가 필요합니다}"
PREBUILT="${VISION_PREBUILT:-0}"
if [ "$PREBUILT" != "1" ]; then bash "$ROOT/tools/runpod/bootstrap.sh"; fi
cd "$ROOT"  # 규칙·lock 의 상대 경로(configs/...)가 저장소 기준이다
export PYTHONPATH="$ROOT/src"
export VISION_DETECTOR=real
export VISION_BATCH="${VISION_BATCH:-1}"  # 묶음 추론(모델 1프로세스, 응시자 사이 배치). 예전 워커 풀은 VISION_BATCH=0
export VISION_MODELS_DIR="${VISION_MODELS_DIR:-$ROOT/models}"
if [ "$PREBUILT" = "1" ]; then PY="${PYTHON:-python}"; else PY="${VISION_VENV:-$WORK/venv-vision}/bin/python"; fi
if [ "${START_CHECK_ONLY:-0}" = "1" ]; then echo "[start] 시작 준비 확인: python=$PY prebuilt=$PREBUILT models=$VISION_MODELS_DIR"; exit 0; fi
exec "$PY" -m pair_vision
