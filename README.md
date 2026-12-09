# pAIr-vision

pAIr 온라인 시험의 **카메라 감독용 GPU 추론 서버**입니다. 응시자의 웹캠과 휴대폰 사진을 AI 모델로 분석해, 시험 중 이상한 상태가 이어지면 백엔드에 알립니다. 판정은 모델이 의심 구간을 고르기만 하고, 확정과 기각은 사람이 합니다.

## 한눈에 보기

| 항목 | 내용 |
| --- | --- |
| 하는 일 | 응시자와 채널(웹캠, 휴대폰)마다 최신 사진 한 장씩 분석하고, 규칙에 걸리면 서명된 HTTP 콜백으로 백엔드에 알림 |
| 감지하는 것 | 웹캠: 얼굴 없음, 여러 명, 고개 돌림, 고개 숙임, 몸 이동, 몸 돌림. 휴대폰: 손이 키보드와 마우스 밖, 키보드와 마우스 위치, 노트, 태블릿, 스마트워치 |
| 동작 위치 | RunPod GPU Pod (관리자가 사이트 콘솔 버튼으로 켜고 끔) |
| 기술 | Python, FastAPI, WebSocket, PyTorch, ONNX Runtime GPU, Docker, GitHub Actions, GHCR |
| 모델 | D-FINE-s COCO, D-FINE-s Objects365, RTMW (YOLOX-tiny 사람 검출 포함) |
| 지키는 것 | S3와 DB에 접근하지 않음, 사진을 디스크에 쓰지 않음, 사진, 키, 서명을 로그에 남기지 않음 (접근 로그도 끔) |

### 동작 흐름

```mermaid
sequenceDiagram
  participant P as 응시자 PC, 휴대폰
  participant B as 백엔드 pAIr-back
  participant V as pAIr-vision (GPU)
  P->>B: JPEG 초당 1장 (/ws/vision)
  B->>V: 최신 한 장만 전달 (WS /v1/stream, 밀리면 버림)
  V->>V: 묶음 추론 (D-FINE, RTMW) 뒤 규칙 판정
  V->>B: 이벤트 콜백 (HMAC 서명)
  V->>B: Pod 주소 자동 등록 (60초마다)
```

- 응시자 PC는 분석하지 않고 사진만 보냅니다. 분석을 브라우저에서 서버로 옮긴 이유는 결과 조작과 느린 PC 문제 때문입니다.
- 응시자와 채널마다 큐 길이가 1이라, 처리가 밀리면 오래된 사진을 버리고 최신 한 장만 봅니다.
- 추론 서버가 멈춰도 시험은 계속되고, 그 구간은 백엔드가 `SUPERVISION_PAUSED`로 기록합니다.

### 사용 모델

| 모델 | 용도 |
| --- | --- |
| D-FINE-s COCO (`dfine-small-coco`) | 키보드, 마우스, 노트 |
| D-FINE-s Objects365 (`dfine-small-obj365`) | 태블릿, 스마트워치, 다른 휴대폰 |
| RTMW (`rtmw/`, YOLOX-tiny 사람 검출 + RTMW-dw-l-m 133점, ONNX Runtime) | 손, 얼굴 랜드마크, 몸 |
| MediaPipe (`*.task`) | `models.vision_backend: mediapipe`일 때만 쓰는 예전 방식 |

### 측정 결과

pAIr-docs [`기술검증_및_개선/상혁.md`](https://github.com/KosAmigo/pAIr-docs/blob/main/기술검증_및_개선/상혁.md)에 근거 커밋과 함께 있습니다.

| 측정 | 결과 |
| --- | --- |
| 20명 용량 (RTX A4500 1장, 웹캠과 휴대폰, 초당 1장, 20분) | 버린 사진 0 / 47,994장, 경고 지연 p95 0.10초, GPU 사용률 평균 17%(최대 63%) |
| 묶음 추론 효과 | 물체 모델 1장 27ms, 16장 묶음 4.4ms/장 |
| 모델 교체 (CPU, 사진 1장) | OWLv2 6,131ms에서 D-FINE Objects365 296ms로 약 20배 가벼워짐. 스마트워치 5/5(오탐 0), 태블릿 8/8 |
| 얼굴 검출 (웹캠 10장) | RTMW 10/10, MediaPipe 8/10 |
| Pod 켜기 | 켜기부터 준비됨까지 약 3분 |

한계: 합성 사진으로 쟀고 부하는 Pod 안에서 만들었습니다. 실제 응시자 대규모 시험은 아직 재지 않았습니다.

### 다른 저장소와 문서

| 대상 | 링크 |
| --- | --- |
| 백엔드 | [pAIr-back](https://github.com/KosAmigo/pAIr-back) |
| 프런트 | [pAIr-front](https://github.com/KosAmigo/pAIr-front) |
| 문서 | [pAIr-docs](https://github.com/KosAmigo/pAIr-docs) |
| 카메라 감독 설명 | [AI_기능.md 4절](https://github.com/KosAmigo/pAIr-docs/blob/main/AI_기능.md#4-카메라-감독-추론), [서비스_소개.md 6절](https://github.com/KosAmigo/pAIr-docs/blob/main/서비스_소개.md#6-감독) |
| 배포와 운영 | [실행과_운영.md](https://github.com/KosAmigo/pAIr-docs/blob/main/실행과_운영.md) |
| 모델 선정과 개선 과정 | [기술검증_및_개선/상혁.md](https://github.com/KosAmigo/pAIr-docs/blob/main/기술검증_및_개선/상혁.md) |
| 지운 문서의 마지막 버전 (옛 카메라 감독 설계, 옛 당일 운영 런북, 옛 감독 API) | [옛_문서_경로_안내.md](https://github.com/KosAmigo/pAIr-docs/blob/main/옛_문서_경로_안내.md) |

호출 규격과 감지 규칙은 백엔드(`pAIr-back` `domain/exam`)와 함께 바꿉니다.

---

이 아래는 개발과 운영 안내입니다.

## 인터페이스

| 구분 | 내용 |
| --- | --- |
| `WS /v1/stream` | 바이너리 프레임(채널, seq, JPEG). 응시자와 채널마다 큐 길이 1. 텍스트 메시지 `state`, `check`, `error` |
| REST | `POST /v1/sessions/{key}/start`, `/mode`, `/end`, `GET /healthz`(인증 없음), `/readyz`, `/metrics`(Bearer), `POST /v1/admin/drain` |
| 이벤트 콜백 | `VISION_CALLBACK_URL`로 HMAC-SHA256 서명 POST, 실패하면 재시도, 대기 큐 1000건 |
| 주소 자동 등록 | RunPod Pod가 모델 적재 뒤 자기 주소를 백엔드 `/internal/vision/register`에 60초마다 알림 |

옛 호출 규격 문서 원문은 [옛_문서_경로_안내.md](https://github.com/KosAmigo/pAIr-docs/blob/main/옛_문서_경로_안내.md)의 표에서 찾을 수 있습니다.

## 모델과 규칙 설정

- 모델 출처, sha256, 라이선스는 `configs/models.lock`입니다. 서버는 시작할 때 파일 sha256을 lock과 대조하고 다르면 시작하지 않습니다(`VISION_VERIFY_MODELS=0`으로 검증만 끔).
- 규칙 값은 `configs/rules.default.yaml`입니다. 값을 바꾸면 `version`도 올리고(이벤트에 `rulesVersion`으로 기록), 이미지에 들어 있으므로 이미지를 다시 빌드해야 켜기에 반영됩니다.
- 묶음 추론(`VISION_BATCH=1`): 모델을 한 프로세스에 두고 엔진 스레드 1개가 단계별 대기 작업을 최대 16장씩 한 번에 돌립니다. `VISION_BATCH=0`이면 예전 워커 풀입니다.

## 로컬 실행

```powershell
uv sync
uv run pytest
$env:VISION_API_KEY = "dev-key"; uv run python -m pair_vision     # http://localhost:8000
```

Docker(CPU, 가짜 모델): `docker compose up --build` 뒤 `curl.exe -H "Authorization: Bearer dev-key" http://localhost:8000/readyz`.

콜백 수신기와 부하 재생기까지 보려면:

```powershell
docker compose --profile demo up -d --build
uv run python tools/replay/replay.py --api-key dev-key --streams 3 --scenario "NORMAL:1,BOTH_OUT:12" --duration 12
docker compose logs sink      # 서명이 검증된 HANDS_OUT 이벤트
```

### 실제 모델로 실행 (CPU)

가중치는 git에 없습니다. `models/`(또는 `VISION_MODELS_DIR`)에 모델 폴더와 `*.task` 파일이 있어야 합니다. 받는 방법은 `tools/runpod/setup_models.py --models-dir <폴더> --lock configs/models.lock`입니다. 선택 의존성이 필요합니다(`uv sync --extra real`).

```powershell
$env:PYTHONPATH = "src"; $env:VISION_CALLBACK_SECRET = "dev-callback-secret"
Start-Process python -ArgumentList "tools/replay/sink.py --port 9000"
$env:VISION_API_KEY = "dev-key"; $env:VISION_DETECTOR = "real"; $env:VISION_CALLBACK_URL = "http://localhost:9000/internal/vision/events"
python -m pair_vision                # 모델 적재(sha256 검증 포함) 약 10~35초
python tools/replay/replay.py --api-key dev-key --photos <사진 폴더> --photo-names 7.png,5.png --hold 14 --duration 30 --settle 6
```

- `/readyz`의 `modelsLoaded`가 true가 되면 준비된 것입니다.
- 웹캠 채널은 `replay.py --channel webcam`으로 흘립니다.
- 통합 시험: `$env:VISION_TEST_PHOTOS = "<사진 폴더>"; python -m pytest tests/test_real_models.py` (가중치와 사진이 없으면 건너뜀).
- 실제 모델 이미지(CPU): `docker compose --profile real up --build vision-real` (`models/`를 `/models`로 읽기 전용 마운트).

### 정확도 측정 (정답 라벨 사진)

모델과 규칙 판정이 사진 한 장 단위로 얼마나 맞는지 잽니다(`tools/eval`). 1단계는 원본 사진의 라벨별 재현율, 정밀도, F1과 정상 사진 오탐률입니다. 2단계는 같은 사진에 효과(축소, JPEG 압축, 흐림, 밝기, 노이즈, 일부 가림, 계약 화질 400px·q55)를 강도별로 입혀 같은 지표가 얼마나 떨어지는지 봅니다. 지속 시간 규칙은 넣지 않습니다(이벤트 단위 측정은 따로).

```powershell
uv sync --extra real --extra eval
uv run python -m tools.eval.run template --images C:/dev/eval-photos/webcam --channel webcam --out C:/dev/eval-photos/webcam.csv
uv run python -m tools.eval.run eval --labels C:/dev/eval-photos/webcam.csv --augment all --report eval.md --json eval.json
```

- 라벨 CSV 열: `path`(CSV 기준 상대 경로), `channel`(`webcam`|`phone`), `subject`(사람), `labels`(맞는 조건을 `;`로, 비우면 정상), `calib`(1이면 보정용 정면 사진).
- 라벨: 웹캠 `no_face` `multi_face` `head_turn` `head_down` `gaze_away` `torso_shift` `torso_turn`, 휴대폰 `hands_out` `hand_out_one` `tablet` `note` `smartwatch`.
- 웹캠 자세 조건은 사람마다 보정 사진(정면 3장 이상)으로 기준 자세를 만듭니다. 보정 사진은 지표에서 뺍니다. 효과는 보정 사진에도 똑같이 입힙니다(같은 카메라 조건).
- 휴대폰 손 판정은 같은 사진의 키보드·마우스 영역만 봅니다(서버는 앞 프레임 위치를 이어 씀).
- 규칙 값을 맞출 때 쓴 사진과 정확도를 잴 사진은 나눠야 수치가 부풀지 않습니다. 사진은 git에 올리지 않습니다.

## 환경 변수

비밀은 환경 변수나 RunPod Secrets로만 넣습니다. `docker-compose.yml`의 `dev-key`는 로컬 개발 전용입니다.

| 이름 | 기본 | 설명 |
| --- | --- | --- |
| `VISION_API_KEY`, `VISION_API_KEY_NEXT` | (필수), 없음 | 백엔드 Bearer 키, 무중단 교체용 두 개 |
| `VISION_CALLBACK_URL` | 없음 | 백엔드 `/internal/vision/events` 전체 주소. 없으면 이벤트를 보내지 않고 버린 수만 셈 |
| `VISION_CALLBACK_KEY_ID`, `VISION_CALLBACK_SECRET` | `k1`, (URL이 있으면 필수) | 서명 키 번호와 비밀(16자 이상) |
| `VISION_REGISTER`, `VISION_REGISTER_URL`, `VISION_REGISTER_INTERVAL_S`, `VISION_PUBLIC_URL` | `1`, 콜백 주소에서 만듦, `60`, `RUNPOD_POD_ID`에서 만듦 | 주소 자동 등록. `VISION_REGISTER=0`이면 끔 |
| `VISION_MAX_SESSIONS` | 40 | 동시 세션 상한 |
| `VISION_RULES_PATH` | `configs/rules.default.yaml` | 규칙 파일 |
| `VISION_DETECTOR`, `VISION_FAKE_SCENARIO` | `fake`, `normal` | `fake` 또는 `real`, 가짜 시나리오 |
| `VISION_MODELS_DIR`, `VISION_MODELS_LOCK` | `models`, `configs/models.lock` | 모델 폴더(git 제외)와 검증용 lock |
| `VISION_VERIFY_MODELS` | `1` | 시작할 때 모델 sha256 대조 |
| `VISION_BATCH`, `VISION_BATCH_MAX`, `VISION_BATCH_WAIT_MS` | `0`(`start.sh`와 이미지는 `1`), `16`, `15` | 묶음 추론, 단계당 최대 묶음, 더 모으는 시간 |
| `VISION_DEVICE_PREPROCESS`, `VISION_FP16_SKIP` | 자동, 없음 | GPU 전처리 강제, fp32로 둘 모델(`dfine`, `obj365`) |
| `VISION_STATE_INTERVAL_S`, `VISION_MAX_FRAME_BYTES` | `2`, `262144` | `state` 메시지 간격, 프레임 최대 크기 |
| `VISION_HOST`, `VISION_PORT`, `VISION_LOG_LEVEL` | `0.0.0.0`, `8000`, `INFO` | |

## RunPod 준비와 시험 당일 운영

배포 서비스에서는 관리자(ADMIN)가 사이트 콘솔 `/console/vision-server`의 버튼으로 추론 서버를 켜고 끕니다. 백엔드가 RunPod API로 설치를 끝낸 공개 이미지 `ghcr.io/kosamigo/pair-vision:gpu`(`Dockerfile.gpu`)로 Pod를 만들고, 끄면 Pod를 Terminate합니다. Pod는 이미지 기본 시작(`CMD`, `tools/runpod/pod_entry.sh`, `start.sh`)으로 설치 없이 서버를 띄우고 모델 적재 뒤 백엔드에 주소를 자동 등록합니다. 볼륨은 쓰지 않습니다.

옛 당일 운영 런북 원문은 [여기](https://github.com/KosAmigo/pAIr-docs/blob/ab64d4b/설계/실전시험_당일_운영_런북.md)에서 볼 수 있습니다.

> 키, 토큰, 비밀 값은 채팅, git, 스크린샷에 남기지 않습니다. 비밀번호 관리자 같은 안전한 곳에만 적어 둡니다.

### 처음 한 번 준비 (사람이 함)

세 저장소(`pAIr-back`, `pAIr-front`, `pAIr-vision`) 코드가 배포, 빌드돼 있어야 버튼이 동작합니다.

1. **RunPod 가입과 충전**: 가입 뒤 왼쪽 메뉴 Billing에서 충전합니다. 계정을 바꿀 때는 아래 RunPod 설정을 모두 새 계정에 새로 만듭니다.
2. **RunPod API 키**: Settings → API Keys → Create API Key. Pod를 만들고 지울 수 있는 쓰기 권한(Read/Write 또는 All). 만들 때 한 번만 보이므로 바로 안전한 곳에 둡니다. 백엔드 `PAIR_VISION_RUNPOD_API_KEY`에 넣습니다.
3. **RunPod Secrets 2개**: Secrets → Create Secret. 이름은 정확히 아래와 같이 만듭니다(Pod 환경 변수가 `{{ RUNPOD_SECRET_이름 }}`으로 참조).

   | Secret 이름 | 넣을 값 |
   | --- | --- |
   | `vision_api_key` | 백엔드 `PAIR_VISION_INFERENCE_KEY`와 같은 값 |
   | `vision_callback_secret` | 백엔드 `PAIR_VISION_EVENT_HMAC_SECRET`과 같은 값 |

   배포 값이 로컬과 같은지 모르면(GitHub은 저장된 `APP_SECRET_YML` 값을 다시 보여 주지 않음) 새로 두 개를 만들어 RunPod Secrets와 백엔드 시크릿 양쪽에 똑같이 넣습니다. 생성(PowerShell, 한 번에 하나): `[Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }))`
4. **GHCR 패키지 공개**: GitHub `KosAmigo` 조직 → Packages → `pair-vision` → Package settings → Change visibility → **Public**. 비활성이면 조직 Owner가 조직 설정(Packages의 Package creation)에서 Public을 허용해야 합니다. 공개라서 GitHub 토큰과 RunPod 레지스트리 인증이 필요 없습니다. 이미지에는 공개 저장소 코드, 공개 모델 가중치, 파이썬 패키지만 들어 있고 비밀 값은 Pod를 만들 때 Secrets로 넣습니다. 비공개로 되돌려야 하면 GitHub 읽기 전용 토큰(`read:packages`)으로 RunPod Settings → Container Registry Auth에 `ghcr.io`를 등록하고 그 ID를 `PAIR_VISION_RUNPOD_REGISTRY_AUTH_ID`로 넣습니다.
5. **배포 백엔드 시크릿**: GitHub `KosAmigo/pAIr-back` → Settings → Environments → production → `APP_SECRET_YML`. 이 값은 `application-secret.yml` **파일 전체 내용**이라 고칠 때 기존 내용(DB, 메일, JWT, S3 등)까지 통째로 다시 붙여 넣어야 합니다. 배포용 전체 내용 사본을 git 밖 안전한 곳에 둡니다. 추가하거나 확인할 줄:

   ```yaml
   PAIR_VISION_INFERENCE_REGISTRATION: true   # Pod 가 자기 주소를 자동 등록
   PAIR_VISION_INFERENCE_URL: ""              # 비워 둠 (자동 등록이 채움)
   PAIR_VISION_INFERENCE_KEY: <3번 vision_api_key 와 같은 값>
   PAIR_VISION_EVENT_HMAC_SECRET: <3번 vision_callback_secret 과 같은 값>
   PAIR_VISION_RUNPOD_API_KEY: <2번 RunPod API 키>
   ```

   `PAIR_SERVER_VISION_ENABLED`(서버 추론 사용 여부)와 `PAIR_VISION_RUNPOD_GPU_IDS`는 시크릿이 아니라 GitHub `production` 환경 **Variables**에 둡니다(Settings → Environments → production → Environment variables). 배포 워크플로가 이 둘만 Variables에서 서버로 넘깁니다.
   - **넣지 않음(있으면 지움)**: `PAIR_VISION_RUNPOD_GLOBAL_VOLUME_ID`(볼륨을 붙이면 데이터센터에 묶임. 볼륨을 지우기 전에 이 줄을 먼저 지우고 재배포), `PAIR_VISION_RUNPOD_REGISTRY_AUTH_ID`(이미지가 공개라 넣으면 오히려 `unauthorized`가 남), `PAIR_VISION_RUNPOD_IMAGE`(기본 이미지를 덮어씀).
   - **GPU 순서(선택)**: Variables `PAIR_VISION_RUNPOD_GPU_IDS`에 따옴표 없이 한 줄로. 앞에서부터 시도하고 재고가 없으면 다음으로 갑니다. 기본값은 싼 순서 `NVIDIA RTX A4000,NVIDIA RTX 4000 Ada Generation,NVIDIA RTX A4500,NVIDIA RTX A5000`(20명 합격 시험은 RTX A4500에서 GPU 사용률 평균 17%, 메모리 최대 3.4GB). 재고 없음 오류가 잦으면 뒤에 더 비싼 GPU를 이어 붙입니다. 이름은 RunPod 배포 화면의 GPU 이름과 같아야 합니다. `PAIR_VISION_RUNPOD_CLOUD` 기본은 `SECURE`.
   - 저장한 뒤 Actions → Deploy → Run workflow로 다시 배포해야 새 값이 들어갑니다.
   - **Pod에 들어가는 값**(백엔드가 자동으로 넣음): 이미지 `ghcr.io/kosamigo/pair-vision:gpu`, 포트 8000, 환경 변수 `VISION_API_KEY`, `VISION_CALLBACK_SECRET`(위 Secrets 참조), `VISION_CALLBACK_URL`(`https://kosamigo.duckdns.org/internal/vision/events`). 시작 명령은 보내지 않습니다(이미지 기본 `CMD`).

   | 값 | 만드는 곳 | 넣는 곳 |
   | --- | --- | --- |
   | RunPod API 키 | RunPod Settings → API Keys | `APP_SECRET_YML`의 `PAIR_VISION_RUNPOD_API_KEY` |
   | 추론 서버 키 | 위 생성 명령 | RunPod Secret `vision_api_key` + `APP_SECRET_YML`의 `PAIR_VISION_INFERENCE_KEY` |
   | 콜백 비밀 | 위 생성 명령 | RunPod Secret `vision_callback_secret` + `APP_SECRET_YML`의 `PAIR_VISION_EVENT_HMAC_SECRET` |
   | GPU 순서(선택) | 위 | production Variables의 `PAIR_VISION_RUNPOD_GPU_IDS` |
   | 추론 서버 이미지 | `main` push 뒤 GitHub Actions 빌드 | 따로 넣지 않음(백엔드 기본값) |
6. **첫 시험(시험 전날 한 번)**: 관리자 계정으로 콘솔 → 추론 서버 → **켜기** → 상태가 `켜는 중 → 준비됨`이 되는 시간을 잽니다. RunPod Pods → `pair-vision` → Logs에서 `모델 적재 완료 (... gpu=True ...)`와 `백엔드에 주소 등록 완료`를 확인하고, `Global volume ... mounted` 줄이 보이면 안 됩니다(보이면 볼륨 줄이 남은 것). 그다음 **끄기** → 상태가 꺼짐이 되고 Pods 목록이 비었는지 꼭 확인합니다(남아 있으면 계속 과금).

### 이미지 만들기

- `Dockerfile.gpu`는 베이스 `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`(torch 2.6, CUDA 12.4)에 `real` 의존성과 모델 가중치(`configs/models.lock`, 빌드 때 sha256 검증)를 넣습니다. `onnxruntime-gpu`는 CUDA 12 판 `==1.22.0`으로 고정하고 CUDA 라이브러리 경로를 ldconfig에 등록합니다(고정하지 않으면 CUDA 13 판이 깔려 `libcublasLt.so.13`을 못 찾고 RTMW가 CPU로 돎).
- 이 저장소 `main`에 push하면 GitHub Actions `build-gpu-image`가 `ghcr.io/kosamigo/pair-vision:gpu`(RunPod가 쓰는 태그)와 `:<커밋 sha 앞 12자리>`(되돌리기와 추적용)를 빌드해 올립니다(약 6~7분). **빌드가 success로 끝난 뒤에 켜야 새 코드가 반영됩니다.**
- 수동 빌드: `docker build -f Dockerfile.gpu -t ghcr.io/kosamigo/pair-vision:gpu .`. 다른 CUDA가 필요하면 `--build-arg BASE_IMAGE=...`(torch는 베이스 것을 그대로 쓰고, 바뀌면 빌드가 실패하게 고정돼 있음).

### 직접 기동 (개발, 로컬 백엔드 시험용)

콘솔 켜기와 **같은 시간에 쓰지 않습니다**(GPU 두 대가 과금되고 주소 등록이 서로 덮음). 직접 만든 Pod는 쓰고 나서 지웁니다.

| 항목 | 내용 |
| --- | --- |
| Pod 환경 변수 | `VISION_API_KEY`(필수), `VISION_CALLBACK_URL`(백엔드 `/internal/vision/events` 전체 주소, `https://` 형태), `VISION_CALLBACK_SECRET`(키와 비밀은 16자 이상). 콜백 없이 연결만 시험할 때는 `VISION_ALLOW_NO_CALLBACK=1`(운영에서는 쓰지 않음). `VISION_DETECTOR=real`, `VISION_MODELS_DIR`, `VISION_BATCH=1`은 `start.sh`가 기본값으로 넣음. 비밀은 RunPod Secrets로 넣음 |
| `tools/runpod/bootstrap.sh` (멱등) | 빠진 시스템 라이브러리만 apt로 설치하고, 가상환경(Pod의 torch 재사용)과 모델 5개를 한 번만 설치, 검증하고 다음부터 건너뜀(`pyproject.toml`, `uv.lock`이 바뀌면 재설치). RunPod PyTorch 템플릿의 torch가 2.6 미만이면 가상환경에 torch 2.6(CUDA 맞춤)을 추가로 설치. 리눅스 컨테이너에서 처음 설치 약 5분, 새 컨테이너로 재기동하면 건너뛰고 서버 기동(`/readyz` `modelsLoaded:true`)까지 확인함 |
| `tools/runpod/start.sh` | 준비를 확인하고 서버를 실행. 터미널에서 `VISION_API_KEY=<키> bash tools/runpod/start.sh`. 이미지(`VISION_PREBUILT=1`)에서는 준비를 건너뛰고 바로 띄움. 코드, 가상환경, 모델은 홈 아래 `~/pair-vision-work`에 둠(`/workspace` 권한 문제 회피) |
| `tools/runpod/pod_entry.sh` | 환경 변수 값을 확인(없거나 16자 미만이거나 콜백 주소 형태가 틀리면 바로 멈춤)하고 RunPod 기본 서비스(Jupyter, SSH)를 띄운 뒤 `start.sh`를 실행. 로그는 `~/pair-vision-work/vision.log`(Jupyter 터미널에서 `tail -f`). 서버가 죽어도 Pod는 켜진 채 기다림(Restart로 다시 띄움) |
| RunPod HTTP 포트 화면 | 한 줄에 '이름', '포트 번호' 두 칸. 이름 `jupyter`에 번호 `8888`, 이름 `vision`에 번호 `8000` 두 줄을 둠(이름 칸에 8888, 번호 칸에 8000을 넣으면 Jupyter가 막히고 8000은 404). 실행 중인 Pod를 고치면 초기화됨 |
| 로컬 백엔드 연결 | `pAIr-back/application-secret.yml`에 `PAIR_SERVER_VISION_ENABLED`, `PAIR_VISION_INFERENCE_URL`, `PAIR_VISION_INFERENCE_KEY`, `PAIR_VISION_EVENT_HMAC_SECRET`. 콜백은 `cloudflared tunnel --url http://localhost:8180`의 임시 주소 + `/internal/vision/events`(쓰지 않을 때는 끔, 다시 켜면 주소가 바뀜). 백엔드 값과 서버 값의 대응은 위 표와 같음. 확인: `/healthz` 200, `/readyz`(Bearer) `modelsLoaded:true`, `gpu:true` |
| RunPod 프록시 | Cloudflare가 파이썬 기본 User-Agent(`Python-urllib`)를 403으로 막음(`tools/runpod/check_proxy.py`는 별도 UA를 씀). Java `HttpClient`(백엔드)와 `curl`은 통과 |
| 재생 시험(백엔드 없이) | `tools/replay/replay.py --url https://<pod 주소> --api-key <키> --photos <사진 폴더> --photo-names 1.png --duration 30`으로 `/metrics`의 `pair_vision_frame_latency_seconds`와 이벤트 수를 봄. 콜백은 `tools/replay/sink.py` 주소로 받아 서명 검증 확인. 재생기의 임의 세션이라 백엔드로 보내면 `404 UNKNOWN_SESSION_KEY`가 정상이고, 틀린 서명은 `403 BAD_SIGNATURE` |

노트북(저장소 밖 파일)은 `C:\dev\pAIr\dist\vision-gpu-test\`에 서버 코드와 모델 zip(`pair-vision-gpu-test.zip`) 및 두 노트북이 있습니다(zip의 크기와 sha256이 노트북에 박혀 있어 짝입니다). 다시 만들기: `python tools/gpu_test/make_bundle.py --out C:/dev/pAIr/dist/vision-gpu-test` (연결 시험 노트북만: `--notebook-only --kind connect`).

| 노트북 | 하는 일 |
| --- | --- |
| `pair_vision_gpu_test.ipynb` (GPU 합격 시험) | zip을 구글 드라이브에 '링크가 있는 모든 사용자'로 올림 → RunPod PyTorch 템플릿 Pod(GPU 1장, 컨테이너 디스크 30GB 이상) → JupyterLab에 노트북 올림 → 1번 칸 `DRIVE_URL`에 링크 → Run All(약 35~45분). 순서: zip 받기와 크기, sha256 → `bootstrap.sh` → 예비 점검(`tools/gpu_test/preflight.py`: CUDA, ONNX Runtime GPU, fp16 대 fp32 검출 비교, 단계별 묶음 속도 곡선) → 서버 + 수신기(`sink.py`) → 2명 1분 부하 → 20명 x 2채널 x 초당 1장 x 20분(`tools/gpu_test/load_test.py`, 앞 1분 제외) → 합격 기준 자동 판정 → 서버 종료. 실패하면 그 칸이 원인과 조치를 빨간 글씨로 내고 멈춤. 합성 사진만 쓰고 키와 서명 비밀은 실행마다 새로 만들어 출력하지 않음 |
| `pair_vision_connect.ipynb` (백엔드 연결 시험) | 실행할 때 API 키, 콜백 비밀, 콜백 주소를 입력받아(화면과 파일에 남기지 않음) 서버를 `0.0.0.0:8000`으로 띄우고 `https://<pod id>-8000.proxy.runpod.net`을 출력. 팀원용 순서는 `연결시험_안내.txt` |

## 규칙 값

`configs/rules.default.yaml`(현재 `version` `2026-12-09.4`). 이 파일만 바꿔 쓰며 서버 코드 배포는 필요 없지만, 이미지에 들어 있으므로 이미지를 다시 빌드해야 켜기에 반영됩니다.

| 항목 | 값 |
| --- | --- |
| `HANDS_OUT`, `HAND_OUT_ONE` | 7초, 10초 연속(안 보이는 손은 "밖"), 끊김 허용 3초, 쿨다운 10초, 전환 시 합산 없음. 손은 손바닥 점이 키보드·마우스 상자+여유 0.05 안이거나, 손 점 3개 이상이 마우스 상자(여유 없이) 안이거나 손 점 75% 이상이 키보드 상자 안이면 "안" |
| `TABLET` | 12초 연속, 끊김 허용 9초, 쿨다운 30초 (Objects365 3초 주기 표본 5번) |
| `NOTE` (COCO `book`) | 10초 연속, 끊김 허용 7초, 쿨다운 30초 |
| `SMARTWATCH` | 15초 연속, 끊김 허용 9초, 쿨다운 60초 (표본 6번). 입장 점검 `smartwatch_hold_ms` 9초 |
| `MANY_HANDS` (손 3개 이상) | 5초 연속, 그림자 모드(콜백 없음) |
| 웹캠 | `NO_FACE` 2초, `MULTI_FACE` 1초, `HEAD_TURN` 1.5초, `HEAD_DOWN` 5초, `TORSO_SHIFT`와 `TORSO_TURN` 2초 연속, 끊김 허용 2.5초, 보정 3초(최소 3장). 임계값은 프론트 `PC_THRESHOLDS`와 같음. 흔들림 줄이기: 최근 3장 중앙값, 끄는 기준은 임계값의 0.8배(몸돌림은 어깨 기울기에만), 구간 안 맞은 프레임 80% 이상 |
| 검출 기준값 | 키보드 0.3, 마우스 0.4, 노트 0.3, 태블릿 0.3, 스마트워치 0.5, 휴대폰 0.25, 손 0.5, 얼굴 0.5 |

- 끊김 허용은 검출 주기의 2배 이상이어야 합니다(설정 검사가 막음). 태블릿과 스마트워치는 3초 주기의 3배로 둬 검출 한 번을 놓쳐도 이어 셉니다.
- 근거 사진은 합성 책상 사진 8장(2026-12-03 Objects365 실험: 태블릿 0.32~0.72, 스마트워치 0.73~0.79와 없는 사진 0, 휴대폰 0.24~0.43)입니다. 모델 선정 과정은 pAIr-docs [기술검증_및_개선/상혁.md](https://github.com/KosAmigo/pAIr-docs/blob/main/기술검증_및_개선/상혁.md)를 봅니다.
- 마우스패드 거르기(2026-12-08): 태블릿 상자가 마우스 중심을 품으면 마우스패드로 보고 뺍니다(`models/postprocess.py` `extra_objects`). 사진 측정에서 태블릿 오탐 11건이 모두 마우스패드(점수 0.31~0.53)였고 진짜 태블릿 11건은 마우스를 품지 않았습니다. 기준값(`tablet_threshold` 0.3)을 올리면 낮게 나오는 진짜 태블릿을 놓쳐서 위치로 거릅니다. 태블릿 위에 마우스를 올려 쓰면 놓칩니다.
  - 노트도 같이 거릅니다(`best_objects`): COCO book 이 마우스패드를 0.30 노트로 잡은 1건이 마우스를 품었고 진짜 노트 17건(0.35~0.81)은 품지 않았습니다. 라벨별 최고점을 고르기 전에 빼서, 마우스패드가 진짜 노트보다 점수가 높아도 진짜 노트가 남습니다.
- 끊김 허용(`gap_ms`)이 프론트의 0.4초가 아니라 2.5초인 것은 서버가 초당 1장을 분석해 프레임 2~3장 간격이기 때문입니다. 프론트의 "이상이 이어지면 쿨다운 두 배" 반복 경고는 가져오지 않았습니다(서버는 같은 `clientId`의 지속시간을 갱신하는 계약). 정면 얼굴 1개가 충분히 안 잡히면 오류 대신 보정을 처음부터 다시 모읍니다(그동안 `state.calibration`은 `pending`, 웹캠 이벤트 없음).
- 손 영역 판정(2026-12-08): 예전에는 손바닥 중심 점 하나만 봐서, 마우스를 쥐면 손바닥이 마우스 뒤로 빠져 "밖"이 됐습니다(책상 사진 8장 모두). 지금은 손 점이 상자 안에 `hands.min_points_in_area`(3)개 이상이어도 "안"으로 봅니다. 여유 띠에 걸친 손 점은 세지 않아 키보드 옆에 둔 손은 밖으로 남습니다. 책상 사진 8장에서 4/8 → 6/8. 남은 2장은 사선으로 놓인 키보드를 반듯한 상자로 감싸 빈 모서리에 둔 손이 안으로 잡히는 경우입니다.
- 웹캠 흔들림 줄이기(2026-12-08): 예전에는 초당 1장에서 맞음·안 맞음이 번갈아 와도 끊김 허용(2.5초) 안이라 이어 세어, 기준 자세 근처에서 조금만 움직여도 고개 돌림·몸 이동이 났습니다. 지금은 (1) 어깨가 안 잡힌 프레임을 '몸 이동'이 아니라 판정 불가로 빼고, (2) 이벤트 구간 안에서 맞은 프레임이 `webcam.min_ratio`(80%) 아래로 떨어지면 그 구간을 버리며, (3) 각도·어깨 값은 최근 `webcam.smooth_frames`(3)장 중앙값으로 보고 켜진 조건은 임계값 x `webcam.release_ratio`(0.8) 아래에서 꺼집니다(몸돌림은 어깨 기울기 기준에만 적용하고 폭 비율 기준은 그대로). 구간을 버리는 판정은 이벤트가 나기 전에만 하므로, 시작 직후 한 장만 놓쳐도 처음부터 다시 셉니다(오탐을 줄이는 쪽). 값은 모두 실측 전 시작값입니다. 이벤트가 난 뒤 끝나는 시점은 예전처럼 끊김 허용으로 정합니다.
- 웹캠 고개 각도 기준(2026-12-08, `.3`): 좌우 `yaw_deg` 25→20, 올려다봄 `pitch_up_deg` 20→8, 숙임 `pitch_down_deg` 25→15. 사진 89장 측정에서 RTMW 각도가 실제보다 작게 나와 45도쯤 돌린 고개도 17~31도, 숙인 고개도 12.6~35.8도로만 잡혀 절반 넘게 놓쳤습니다. 정상 사진은 좌우 17.4도, 숙임 6.2도, 올려다봄 -0.8도까지였습니다. 생성 사진 기준이라 실제 웹캠으로 다시 확인해야 하고, 시험 중 키보드를 내려다보는 자세가 숙임으로 잡히는지 특히 봐야 합니다. 프론트 `PC_THRESHOLDS` 와 이 세 값이 달라졌습니다.
- 웹캠 몸통 기준(2026-12-08): 몸이동 `torso_shift` 0.12→0.10, 몸돌림 폭 `torso_width_min` 0.72→0.85, 어깨 기울기 `torso_tilt_deg` 4.0→2.5. 사진 측정(원본+변형)에서 몸을 안 움직인 사진은 이동 0.018·폭 0.97(가림 0.905)·기울기 1.9도까지였고, 몸이동 0.116 이상, 몸돌림은 폭 0.65~0.83·기울기 2.3~5.6도였습니다. 원본 재현율 몸돌림 0.40→0.80, 몸이동 0.75→1.00, 정상 사진 오탐 0% 그대로. 어깨선이 수평인 채로 돌리면 기울기가 0.3도뿐이라, 폭 비율이 `torso_width_turn`(0.78) 아래면 기울기 없이도 몸돌림으로 봅니다(그 사진 폭 0.69~0.75, 몸 안 움직인 사진은 가림 변형까지 0.905 이상). 이 판정은 좁아지는 쪽만 보고 끄는 기준(0.8배)을 두지 않습니다. 측정값으로 다시 판정하면 원본 몸돌림 5/5. 생성 사진 기준이라 실제 웹캠으로 다시 확인해야 합니다.
- 빈 의자 얼굴 오탐(2026-12-08, `.4`): 사람 상자가 없으면 RTMW 를 화면 전체로 돌리는데, 빈 의자에서 의자 머리받침 쯤에 얼굴 점수 0.57~0.62 짜리 가짜 얼굴이 나와 '얼굴 없음'을 놓쳤습니다. 진짜 얼굴은 0.98~1.06 이라 `models.face_threshold` 를 0.5에서 0.8로 올렸습니다.
- 응시자 고르기(2026-12-08): 여러 사람이 잡히면 각도·어깨는 얼굴로 센 사람 중 얼굴이 가장 큰(카메라에 가장 가까운) 사람으로 잽니다(`models/rtmw_features.py` `_main_person`). 예전에는 얼굴 점수가 가장 높은 사람이었는데, 잘 보이는 사람은 점수가 모두 1.0 근처라 뒷사람(1.06)이 응시자(1.04)를 이겨 뒷사람 어깨로 '몸 이동'이 같이 났습니다. MediaPipe 경로는 그대로입니다.
- 마우스 쥔 손(2026-12-08, `.5`): 손이 마우스를 가려 마우스 상자가 작게 잡히면 손바닥 점이 상자 바로 옆(0.020~0.055)에 있고 손 점도 1~2개만 상자 안이라, `area_margin`(0.05)을 조금 넘는 손이 '밖'이 됐습니다. 마우스 상자에만 `hands.mouse_margin`(0.08)을 따로 둡니다. 영역 밖 손은 0.26 이상 떨어져 있었습니다. 키보드 여유는 그대로입니다.
- 마우스 후보 고르기(2026-12-08): 마우스 후보(0.4 이상)가 여럿이면 손 점이 상자에서 0.05 안에 있는 후보 중 최고점을 고릅니다(없으면 예전처럼 최고점, `models/postprocess.py` `coco_best`). 이어폰 케이스가 마우스(0.913)로 잡혀 손 밑 진짜 마우스(0.893)를 이겨 쥔 손이 '밖'이 됐습니다. 휴대폰 사진 40장에서 진짜 마우스는 손과 0~0.002, 잘못 잡힌 물체는 0.105~0.145 떨어져 있었고 이 사진 한 장만 선택이 바뀝니다. 측정(89장, 변형 포함): 휴대폰 정상 사진 오탐률 원본 0.17→0.08, 변형(가림 제외) 60/228→25/228 프레임, `hand_out_one` 정밀도 원본 0.67→0.75, 변형(가림 제외) 0.59→0.73, 재현율은 그대로. 손에서 먼 진짜 마우스보다 손 옆 마우스 닮은 물체가 더 높으면 그 물체를 고릅니다. 노트·태블릿 마우스패드 거르기도 손 옆에서 고른 마우스를 씁니다.
- 무릎에 둔 손(2026-12-08): 비스듬한 키보드를 반듯한 상자로 감싸면 상자가 키보드 아래 빈 책상까지 덮어, 무릎 손의 손가락 끝 5~12개(21개 중)가 상자 안에 들어 '안'이 됐습니다. 키보드 상자는 손 점 개수 대신 비율로 봐서 75% 이상이 상자 안이어야 '안'입니다(키보드 위 손은 휴대폰 사진 32장 모두 20~21개). 마우스 상자는 그대로 3개입니다. 손 점수가 0.75 미만인(일부 가려진) 손은 손 점이 추정값이고 키보드 상자도 짧게 잡혀 예전처럼 3개로 봅니다(가림 0.2 변형에서 정상 사진 오탐이 7→9장으로 늘던 것을 막음).
- 한 상자에서는 손이 둘까지라 "손 3개 이상"(`MANY_HANDS`)은 감지하지 못합니다. 이 유형은 계약에 없어 그림자 모드(`pair_vision_shadow_events_total` 지표와 로그만)입니다.
- 태블릿은 있음 여부만 잡고(2대째는 못 셈), 다른 휴대폰은 점수가 약해 이벤트 없이 검출만 합니다. `PHONE_MOVED`도 없습니다. `GAZE_AWAY`(시선)는 기본 꺼짐(`webcam.rules.gaze_away.enabled`)입니다.

## 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `src/pair_vision/` | `api`, `auth`, `session`, `pipeline`, `models`, `rules`, `evidence`, `health`, `metrics`, `config.py` |
| `configs/` | 규칙(`rules.default.yaml`, `rules.local-cpu.yaml`)과 모델 lock |
| `tools/` | `replay`(재생기, 수신기), `runpod`(기동 스크립트), `gpu_test`(GPU 합격 시험), `bench`(모델 비교), `capacity_sim`, `models`, `eval`(정답 라벨 정확도와 효과 처리 강건성) |
| `tests/` | 단위, 통합 시험 |
| `docs/` | 측정용 사진 수집 가이드 |
| `Dockerfile`, `Dockerfile.gpu` | CPU 이미지, RunPod용 GPU 이미지(`ghcr.io/kosamigo/pair-vision:gpu`, `main` push 때 자동 빌드) |
