#!/usr/bin/env bash
# RunPod 템플릿(Container Start Command)에서 부르는 진입점. Pod 가 켜지면 노트북 없이 추론 서버가 자동으로 뜬다.
# 템플릿의 Container Start Command (한 줄, 저장소를 받거나 갱신한 뒤 이 파일을 실행):
#   bash -c 'D=$HOME/pAIr-vision; git clone -q https://github.com/KosAmigo/pAIr-vision "$D" 2>/dev/null || git -C "$D" pull -q --ff-only; exec bash "$D/tools/runpod/pod_entry.sh"'
#
# 값은 템플릿의 Environment Variables 로 넣는다(비밀은 RunPod Secrets 를 {{ RUNPOD_SECRET_이름 }} 으로 불러온다):
#   VISION_API_KEY          (필수) 백엔드 PAIR_VISION_INFERENCE_KEY 와 같은 값
#   VISION_CALLBACK_URL     (필수) 백엔드 /internal/vision/events 전체 주소
#   VISION_CALLBACK_SECRET  (필수) 백엔드 PAIR_VISION_EVENT_HMAC_SECRET 과 같은 값
#   VISION_VOLUME           (선택) Global 볼륨 경로. 있으면 가상환경·모델·캐시를 거기에 둔다(volume_env.sh). 콘솔 켜기가 넣는다
#   VISION_ALLOW_NO_CALLBACK=1  콜백 없이 띄울 때만(연결 시험용). 운영에서는 쓰지 않는다
# 서버 로그: $HOME/pair-vision-work/vision.log (Jupyter 터미널에서 tail -f 로 본다)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$(dirname "${BASH_SOURCE[0]}")/volume_env.sh"
MIN_SECRET_LEN=16

fail() { echo "[pod_entry] 오류: $*" >&2; exit 1; }

check_env() {
  [ -n "${VISION_API_KEY:-}" ] || fail "VISION_API_KEY 가 없습니다. 템플릿 Environment Variables 를 확인하세요."
  [ "${#VISION_API_KEY}" -ge "$MIN_SECRET_LEN" ] || fail "VISION_API_KEY 가 너무 짧습니다(${MIN_SECRET_LEN}자 이상)."
  if [ "${VISION_ALLOW_NO_CALLBACK:-0}" = "1" ]; then
    echo "[pod_entry] 경고: 콜백 없이 실행합니다. 감지 이벤트가 백엔드에 가지 않습니다."
    return 0
  fi
  [ -n "${VISION_CALLBACK_URL:-}" ] || fail "VISION_CALLBACK_URL 이 없습니다. 없으면 감지 이벤트가 백엔드에 가지 않습니다."
  case "$VISION_CALLBACK_URL" in
    https://*/internal/vision/events) ;;
    *) fail "VISION_CALLBACK_URL 은 https://<백엔드 주소>/internal/vision/events 형태여야 합니다." ;;
  esac
  [ -n "${VISION_CALLBACK_SECRET:-}" ] || fail "VISION_CALLBACK_SECRET 이 없습니다."
  [ "${#VISION_CALLBACK_SECRET}" -ge "$MIN_SECRET_LEN" ] || fail "VISION_CALLBACK_SECRET 이 너무 짧습니다(${MIN_SECRET_LEN}자 이상)."
}

# 시작 명령을 바꾸면 RunPod 이미지의 기본 시작(Jupyter·SSH)이 돌지 않는다. 있으면 뒤에서 같이 띄워 터미널·로그 보기를 살려 둔다
start_runpod_services() {
  if [ -x /start.sh ]; then
    echo "[pod_entry] RunPod 기본 서비스(Jupyter·SSH) 시작"
    /start.sh >/tmp/runpod-start.log 2>&1 &
  fi
}

main() {
  start_runpod_services
  check_env
  local log_dir="${WORK:-$HOME/pair-vision-work}"
  mkdir -p "$log_dir"
  echo "[pod_entry] 코드 $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo '?') | 로그 $log_dir/vision.log"
  echo "[pod_entry] 이 Pod 주소: https://${RUNPOD_POD_ID:-<pod id>}-8000.proxy.runpod.net (모델 적재 뒤 백엔드에 자동 등록, VISION_REGISTER=0 이면 끔)"
  # 서버가 죽으면 Pod 도 끝나지 않게 기다린다(로그를 볼 수 있도록). 다시 띄우려면 Pod 를 Restart 한다
  if ! bash "$ROOT/tools/runpod/start.sh" 2>&1 | tee -a "$log_dir/vision.log"; then
    echo "[pod_entry] 서버가 멈췄습니다. 위 로그를 확인한 뒤 Pod 를 Restart 하세요." >&2
  fi
  sleep infinity
}

if [ "${POD_ENTRY_CHECK_ONLY:-0}" = "1" ]; then check_env; echo "[pod_entry] 환경 변수 확인 통과"; exit 0; fi
main
