# pAIr-vision

pAIr 온라인 시험 서비스의 **서버 추론 감독용 추론 서버**다(RunPod GPU에서 동작). 백엔드(`pAIr-back`)가 보낸 웹캠·휴대폰 사진을 응시자·채널마다 최신 한 장씩 분석하고, 규칙에 걸린 이상 상태를 서명된 HTTP 콜백으로 백엔드에 알린다. S3·DB에는 접근하지 않고, 사진을 디스크에 쓰지 않으며, 사진·키·서명을 로그에 남기지 않는다(접근 로그도 꺼 둔다).

- 계약과 감지 규칙 설명은 pAIr-docs `설계/카메라_감독_설계.md`, 호출 규격은 `API/실전시험_감독_API.md`. 계약을 바꾸려면 문서 담당 세션을 통해 고친다.
- **RunPod 준비와 시험 당일 운영은 pAIr-docs `설계/실전시험_당일_운영_런북.md`를 본다.**

## 인터페이스

| 구분 | 내용 |
|---|---|
| `WS /v1/stream` | 바이너리 프레임(채널·seq·JPEG). 응시자·채널마다 큐 길이 1. 텍스트 메시지 `state`·`check`·`error` |
| REST | `POST /v1/sessions/{key}/start`·`/mode`·`/end`, `GET /healthz`(인증 없음)·`/readyz`·`/metrics`(Bearer), `POST /v1/admin/drain` |
| 이벤트 콜백 | `VISION_CALLBACK_URL`로 HMAC-SHA256 서명 POST, 실패하면 재시도, 대기 큐 1000건 |
| 주소 자동 등록 | RunPod Pod가 모델 적재 뒤 자기 주소를 백엔드 `/internal/vision/register`에 60초마다 알린다 |

## 지금 쓰는 모델 구성

| 모델 | 용도 |
|---|---|
| D-FINE-s COCO (`dfine-small-coco`) | 키보드·마우스·노트 |
| D-FINE-s Objects365 (`dfine-small-obj365`) | 태블릿·스마트워치·다른 휴대폰 |
| RTMW (`rtmw/`, YOLOX-tiny 사람 검출 + RTMW-dw-l-m 133점, ONNX Runtime) | 손·얼굴 랜드마크·몸 |
| MediaPipe (`*.task`) | `models.vision_backend: mediapipe`일 때만 쓰는 예전 방식 |

- 모델 출처·sha256·라이선스는 `configs/models.lock`이다. 서버는 시작할 때 파일 sha256을 lock과 대조하고 다르면 시작하지 않는다(`VISION_VERIFY_MODELS=0`으로 검증만 끈다).
- 규칙 값은 `configs/rules.default.yaml`이다. 값을 바꾸면 `version`도 올리고(이벤트에 `rulesVersion`으로 기록), 이미지에 들어 있으므로 이미지를 다시 빌드해야 켜기에 반영된다. 규칙 설명은 pAIr-docs 설계 문서가 가진다.
- 묶음 추론(`VISION_BATCH=1`): 모델을 한 프로세스에 두고 엔진 스레드 1개가 단계별 대기 작업을 최대 16장씩 한 번에 돌린다. `VISION_BATCH=0`이면 예전 워커 풀이다.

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

**실제 모델로 실행(CPU)**: 가중치는 git에 없다. `models/`(또는 `VISION_MODELS_DIR`)에 모델 폴더와 `*.task` 파일이 있어야 한다. 받는 방법은 `tools/runpod/setup_models.py --models-dir <폴더> --lock configs/models.lock`. 선택 의존성이 필요하다(`uv sync --extra real`).

```powershell
$env:PYTHONPATH = "src"; $env:VISION_CALLBACK_SECRET = "dev-callback-secret"
Start-Process python -ArgumentList "tools/replay/sink.py --port 9000"
$env:VISION_API_KEY = "dev-key"; $env:VISION_DETECTOR = "real"; $env:VISION_CALLBACK_URL = "http://localhost:9000/internal/vision/events"
python -m pair_vision                # 모델 적재(sha256 검증 포함) 약 10~35초
python tools/replay/replay.py --api-key dev-key --photos <사진 폴더> --photo-names 7.png,5.png --hold 14 --duration 30 --settle 6
```

`/readyz`의 `modelsLoaded`가 true가 되면 준비된 것이다. 웹캠 채널은 `replay.py --channel webcam`으로 흘린다. 통합 시험은 `$env:VISION_TEST_PHOTOS = "<사진 폴더>"; python -m pytest tests/test_real_models.py`(가중치·사진이 없으면 건너뜀). 실제 모델 이미지(CPU)는 `docker compose --profile real up --build vision-real`(`models/`를 `/models`로 읽기 전용 마운트).

## 환경 변수

비밀은 환경 변수나 RunPod Secrets로만 넣는다. `docker-compose.yml`의 `dev-key`는 로컬 개발 전용이다.

| 이름 | 기본 | 설명 |
|---|---|---|
| `VISION_API_KEY` / `VISION_API_KEY_NEXT` | (필수 / 없음) | 백엔드 Bearer 키, 무중단 교체용 두 개 |
| `VISION_CALLBACK_URL` | 없음 | 백엔드 `/internal/vision/events` 전체 주소. 없으면 이벤트를 보내지 않고 버린 수만 센다 |
| `VISION_CALLBACK_KEY_ID` / `VISION_CALLBACK_SECRET` | `k1` / (URL이 있으면 필수) | 서명 키 번호와 비밀(16자 이상) |
| `VISION_REGISTER` / `VISION_REGISTER_URL` / `VISION_REGISTER_INTERVAL_S` / `VISION_PUBLIC_URL` | `1` / 콜백 주소에서 만듦 / `60` / `RUNPOD_POD_ID`에서 만듦 | 주소 자동 등록. `VISION_REGISTER=0`이면 끈다 |
| `VISION_MAX_SESSIONS` | 40 | 동시 세션 상한 |
| `VISION_RULES_PATH` | `configs/rules.default.yaml` | 규칙 파일 |
| `VISION_DETECTOR` / `VISION_FAKE_SCENARIO` | `fake` / `normal` | `fake` 또는 `real`, 가짜 시나리오 |
| `VISION_MODELS_DIR` / `VISION_MODELS_LOCK` | `models` / `configs/models.lock` | 모델 폴더(git 제외)와 검증용 lock |
| `VISION_VERIFY_MODELS` | `1` | 시작할 때 모델 sha256 대조 |
| `VISION_BATCH` / `VISION_BATCH_MAX` / `VISION_BATCH_WAIT_MS` | `0`(`start.sh`·이미지는 `1`) / `16` / `15` | 묶음 추론, 단계당 최대 묶음, 더 모으는 시간 |
| `VISION_DEVICE_PREPROCESS` / `VISION_FP16_SKIP` | 자동 / 없음 | GPU 전처리 강제, fp32로 둘 모델(`dfine`, `obj365`) |
| `VISION_STATE_INTERVAL_S` / `VISION_MAX_FRAME_BYTES` | `2` / `262144` | `state` 메시지 간격, 프레임 최대 크기 |
| `VISION_HOST` / `VISION_PORT` / `VISION_LOG_LEVEL` | `0.0.0.0` / `8000` / `INFO` | |

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `src/pair_vision/` | `api`, `auth`, `session`, `pipeline`, `models`, `rules`, `evidence`, `health`, `metrics`, `config.py` |
| `configs/` | 규칙(`rules.default.yaml`, `rules.local-cpu.yaml`)과 모델 lock |
| `tools/` | `replay`(재생기·수신기), `runpod`(기동 스크립트), `gpu_test`(GPU 합격 시험), `bench`(모델 비교), `capacity_sim`, `models` |
| `tests/` | 단위·통합 시험 |
| `docs/` | 측정용 사진 수집 가이드 |
| `Dockerfile`, `Dockerfile.gpu` | CPU 이미지, RunPod용 GPU 이미지(`ghcr.io/kosamigo/pair-vision:gpu`, `main` push 때 자동 빌드) |
