# pAIr-vision

pAIr 온라인 시험 서비스의 **서버 추론 감독용 추론 서버**(RunPod GPU 에서 동작). 백엔드(`pAIr-back`)가 보낸 웹캠·휴대폰 사진을 최신 한 장씩 분석해, 규칙에 걸린 이상 상태를 서명된 HTTP 콜백으로 백엔드에 알린다.

- 계약과 설계: pAIr-docs `설계/카메라_감독_설계.md`. **계약을 바꾸려면 문서 담당 세션을 통해 고친다.**
- 시험 당일 운영(추론 서버 켜기·끄기, 문제 해결): pAIr-docs `설계/실전시험_당일_운영_런북.md`.
- 모델 선정·실험 기록: pAIr-docs `기술검증 및 개선/상혁/README.md`.
- 추론 서버는 S3·DB 에 접근하지 않고, 사진을 디스크에 쓰지 않으며, 사진·키·서명을 로그에 남기지 않는다(접근 로그도 꺼 둠: 경로에 `visionKey` 가 있다).

## 구현된 것

| 구분 | 내용 |
|---|---|
| `WS /v1/stream` | 바이너리 프레임(version 1, channel, seq, recvMs, visionKey 16B, JPEG). 응시자·채널마다 큐 길이 1, 같은 seq 버림, 모르는 키는 `UNKNOWN_SESSION` 을 키마다 10초에 1번. 텍스트: `state`(exam 세션마다 2초), `check`, `error` |
| REST | `POST /v1/sessions/{key}/start`(멱등·`recalibrate`·`OVER_CAPACITY`+`Retry-After`·`DRAINING`), `/mode`, `/end`, `GET /healthz`(인증 없음) `/readyz` `/metrics`(Bearer), `POST /v1/admin/drain` |
| 인증 | `Authorization: Bearer`, `VISION_API_KEY` 와 `VISION_API_KEY_NEXT` 동시 유효 |
| 이벤트 콜백 | `POST {VISION_CALLBACK_URL}`, HMAC-SHA256 서명, 결정적 `clientId`, 재시도 1·2·4·8·16·30초→30초 간격 10분, 대기 큐 1000건, 400/404/409(+413/422) 는 재시도 안 함, final 로 지속시간 갱신 |
| 주소 자동 등록 | RunPod Pod 는 모델 적재 뒤 자기 주소(`https://$RUNPOD_POD_ID-8000.proxy.runpod.net`)를 콜백 비밀로 서명해 백엔드 `POST /internal/vision/register` 에 알리고 60초마다 반복한다. 등록 주소는 `VISION_CALLBACK_URL` 의 `/events` 를 `/register` 로 바꿔 만든다 |
| 규칙 엔진 | 손·물체·웹캠 규칙(아래 "규칙 값"). 값은 `configs/rules.default.yaml`, 이벤트에 `rulesVersion` 기록 |
| 가짜 모델 | `FakeDetector`(`VISION_DETECTOR=fake`, 기본): 환경 변수 시나리오 또는 프레임 안 `FAKE:<STATE>` 표식으로 손·키보드 위치를 내놓음 |
| 실제 모델 | `RealDetector`(`VISION_DETECTOR=real`) |

### 실제 모델 구성

| 모델 | 용도 | 주기 |
|---|---|---|
| D-FINE-s COCO (`dfine-small-coco`) | 키보드·마우스·노트(COCO `book`) | 세션마다 `dfine_interval_ms` 3초(사이에는 직전 박스 재사용) |
| D-FINE-s Objects365 (`dfine-small-obj365`) | 태블릿(`Tablet`)·스마트워치(`Watch`)·다른 휴대폰(`Cell Phone`) | 세션마다 `obj365_interval_ms` 3초 |
| RTMW (`rtmw/`, YOLOX-tiny 사람 검출 + RTMW-dw-l-m 133점, ONNX Runtime) | 손·얼굴 랜드마크·몸(어깨). 휴대폰은 프레임 전체를 사람 한 명의 상자로 넣어 손 두 개를 얻고, 웹캠은 사람 검출 → RTMW | 웹캠 사람 상자 `person_box_interval_ms` 3초, 포즈 `pose_every` 3프레임 |
| MediaPipe (`*.task`) | 예전 방식(`models.vision_backend: mediapipe`)일 때만 쓴다. 모델 파일은 `models.lock` 검증 대상이라 폴더에는 있어야 한다 | - |

- 출처·sha256·라이선스는 `configs/models.lock`. 서버는 시작할 때 모델 파일 sha256 을 lock 과 대조하고, 다르면 시작하지 않는다(`VISION_VERIFY_MODELS=0` 으로 검증만 끌 수 있다).
- 한 상자에서는 손이 둘까지라 "손 3개 이상"(`MANY_HANDS`)은 감지하지 못한다. 이 유형은 계약에 없어 그림자 모드(콜백 없음, `pair_vision_shadow_events_total` 지표와 로그만)다.
- 태블릿은 있음 여부만 잡고(2대째는 못 센다), 다른 휴대폰은 점수가 약해 이벤트 없이 검출만 한다. `PHONE_MOVED` 도 없다.
- 물체 규칙(`TABLET`·`NOTE`·`SMARTWATCH`)은 `source=PHONE_CAM` 으로만 만든다. 웹캠 규칙(`NO_FACE` `MULTI_FACE` `HEAD_TURN` `HEAD_DOWN` `TORSO_SHIFT` `TORSO_TURN`)은 `source=PC_CAM`이고 프론트 `pcRules.ts` 를 포팅했다. **`GAZE_AWAY`(시선)는 기본 꺼짐**(`webcam.rules.gaze_away.enabled`, 아래 "시선").

### 추론 구조

- **묶음 추론**(`VISION_BATCH=1`, `models/batch.py`·`batch_real.py`): 모델을 한 프로세스에 두고, 프레임마다 단계 목록(휴대폰: [D-FINE] → RTMW 손 → [Objects365], 웹캠: [YOLOX 사람 상자] → RTMW)을 정한 뒤 엔진 스레드 1개가 "가장 오래 기다린 작업이 있는 단계"의 대기 작업을 최대 16장 한 번에 돌린다. 휴대폰 손과 웹캠 얼굴·몸은 같은 RTMW 묶음에 섞인다. YOLOX ONNX 는 배치 1 고정이라 한 장씩 돈다. `VISION_BATCH=0` 이면 예전 워커 풀(`VISION_WORKERS`)이다.
- **연속 처리**(`pipeline/worker.py`): 칸(응시자·채널)마다 처리 중 1장만 두고, 프레임이 끝나는 즉시 그 칸의 다음 프레임을 넘긴다. 큐 길이 1·seq·규칙 엔진·콜백 계약은 그대로다.
- **fp16**(`models.fp16`, GPU 일 때만): D-FINE 은 혼합 정밀도(autocast)다. 통째로 `.half()` 하면 검출이 사라져 쓰지 않는다. fp16 출력에 NaN/inf 가 나오면 그 프레임을 오류로 버린다. 모델별로 끄려면 `VISION_FP16_SKIP`(`dfine`, `obj365`).
- **전처리 전부 GPU**(`VISION_DEVICE_PREPROCESS`, GPU 면 자동): JPEG 풀기(nvJPEG)·D-FINE 전처리·RTMW 자르기·YOLOX 레터박스. 모델 입출력(ONNX Runtime)은 호스트 numpy 를 거치고 규칙 판정은 CPU 다.
- **지표**: `pair_vision_batch_size{stage}`, `pair_vision_stage_seconds_total`·`..._calls_total`(단계: decode·dfine·hands·obj365·webcam), `pair_vision_processed_gap_seconds{channel}`, `pair_vision_inflight_frames`, `pair_vision_frame_latency_seconds`, `pair_vision_sessions`, `pair_vision_frames_dropped_total`, `pair_vision_callback_queue_size`, `pair_vision_callback_failures_total`, `pair_vision_gpu_utilization_ratio`, `pair_vision_shadow_events_total`.

## 실행

```powershell
uv sync
uv run pytest
$env:VISION_API_KEY = "dev-key"; uv run python -m pair_vision     # http://localhost:8000
```

Docker(CPU, 가짜 모델):

```powershell
docker compose up --build
curl.exe -H "Authorization: Bearer dev-key" http://localhost:8000/readyz
```

콜백 수신기와 부하 재생기까지 보려면:

```powershell
docker compose --profile demo up -d --build
uv run python tools/replay/replay.py --api-key dev-key --streams 3 --scenario "NORMAL:1,BOTH_OUT:12" --duration 12
docker compose logs sink      # 서명이 검증된 HANDS_OUT 이벤트
```

60스트림 부하는 `VISION_MAX_SESSIONS=60` 으로 띄우고 `--streams 60`.

### 실제 모델로 실행 (CPU)

가중치는 git 에 없다. `models/` 폴더(또는 `VISION_MODELS_DIR`)에 `dfine-small-coco/`, `dfine-small-obj365/`, `rtmw/`, `hand_landmarker.task`, `face_landmarker.task`, `pose_landmarker_lite.task` 가 있어야 한다(받는 방법은 `tools/runpod/setup_models.py --models-dir <폴더> --lock configs/models.lock`). 선택 의존성이 필요하다(`uv sync --extra real`).

```powershell
$env:PYTHONPATH = "src"; $env:VISION_CALLBACK_SECRET = "dev-callback-secret"
Start-Process python -ArgumentList "tools/replay/sink.py --port 9000"
$env:VISION_API_KEY = "dev-key"; $env:VISION_DETECTOR = "real"; $env:VISION_CALLBACK_URL = "http://localhost:9000/internal/vision/events"
python -m pair_vision                # 모델 적재(sha256 검증 포함) 약 10~35초
python tools/replay/replay.py --api-key dev-key --photos <사진 폴더> --photo-names 7.png,5.png --hold 14 --duration 30 --settle 6
```

- `/readyz` 의 `modelsLoaded` 가 true 가 되면 준비된 것이다. sink 에 서명 검증된 `HANDS_OUT`·`HAND_OUT_ONE`·`TABLET`·`NOTE`·`SMARTWATCH` 가 오는지, `/metrics` 의 `pair_vision_shadow_events_total{type="MANY_HANDS"}` 가 오르는지 본다.
- 웹캠 채널은 `replay.py --channel webcam` 으로 흘린다(얼굴이 나온 사진이 있어야 보정이 끝나고 이벤트가 난다).
- `VISION_RULES_PATH=configs/rules.local-cpu.yaml` 은 이 PC 전용 사본이다(현재 운영 값과 같은 주기, `version` 만 다르다).
- 통합 시험: `$env:VISION_TEST_PHOTOS = "<사진 폴더>"; python -m pytest tests/test_real_models.py`. 가중치·사진이 없으면 자동으로 건너뛴다.
- 실제 모델 이미지(CPU): `docker compose --profile real up --build vision-real`(가중치는 이미지에 넣지 않고 `models/` 를 `/models` 로 읽기 전용 마운트). Git Bash 에서 `docker run -e VISION_MODELS_DIR=/models` 를 쓸 때는 `MSYS_NO_PATHCONV=1` 이 필요하다(경로가 `C:/Program Files/Git/models` 로 바뀐다).
- 휴대폰 프레임에 불필요한 여백이 있으면 손 검출이 떨어진다(측정에서 확인). 거치대·해상도·구도를 정할 때 반영한다.

## RunPod 준비

배포 서비스에서는 관리자(ADMIN)가 사이트 콘솔 `/console/vision-server` 의 버튼으로 추론 서버를 켜고 끈다. 백엔드가 RunPod API 로 **설치를 끝낸 공개 이미지** `ghcr.io/kosamigo/pair-vision:gpu`(`Dockerfile.gpu`: 서버 코드·패키지·모델 가중치 포함, 압축 약 4.6GB)로 Pod 를 만들고, 끄면 Pod 를 Terminate 한다. Pod 는 이미지의 기본 시작(`CMD` → `tools/runpod/pod_entry.sh` → `start.sh`)으로 설치·다운로드 없이 서버를 띄우고, 모델 적재 뒤 백엔드에 주소를 자동 등록한다. 볼륨은 쓰지 않는다. 켜기부터 준비됨까지 약 3분(2026-12-01 RunPod 실측: 켜기 → 준비됨 `gpu=True`·주소 자동 등록 → 끄기로 Pod 삭제). 시험 날 켜고 끄는 순서와 문제 해결은 pAIr-docs `설계/실전시험_당일_운영_런북.md` 의 "추론 서버 켜기·끄기" 를 본다.

볼륨을 쓰지 않는 이유: ① Pod 가 볼륨의 데이터센터에서만 떠서 GPU 재고가 좁아진다(재고 없음 오류가 잦았다). ② 이 볼륨은 이미 있는 파일을 덮어쓰거나 권한을 바꾸는 작업이 막혀(`Operation not permitted`) 가상환경·`pip` 설치가 볼륨 위에서 실패했다(2026-12-01). 이미지 안 `tools/runpod/volume_env.sh` 의 `VISION_VOLUME` 처리는 백엔드가 그 값을 보낼 때만 동작한다.

> 키·토큰·비밀 값은 채팅·git·스크린샷에 남기지 않는다. 비밀번호 관리자 같은 안전한 곳에만 적어 둔다.

### 처음 한 번 준비 (사람이 한다)

모두 끝내고 세 저장소(`pAIr-back`·`pAIr-front`·`pAIr-vision`) 코드가 배포·빌드돼 있어야 버튼이 동작한다.

1. **RunPod 가입·충전**: 가입 후 왼쪽 메뉴 Billing 에서 충전한다. 계정을 바꿀 때는 아래 RunPod 설정을 모두 새 계정에 새로 만든다.
2. **RunPod API 키**: Settings → API Keys → Create API Key. Pod 를 만들고 지울 수 있는 쓰기 권한(Read/Write 또는 All). 만들 때 한 번만 보이므로 바로 안전한 곳에 둔다. → 백엔드 `PAIR_VISION_RUNPOD_API_KEY`
3. **RunPod Secrets 2개**: Secrets → Create Secret. **이름은 정확히** 아래와 같이 만든다(Pod 환경 변수가 `{{ RUNPOD_SECRET_이름 }}` 으로 참조한다).

   | Secret 이름 | 넣을 값 |
   |---|---|
   | `vision_api_key` | 백엔드 `PAIR_VISION_INFERENCE_KEY` 와 같은 값 |
   | `vision_callback_secret` | 백엔드 `PAIR_VISION_EVENT_HMAC_SECRET` 과 같은 값 |

   배포 값이 로컬과 같은지 모르면(GitHub 은 저장된 `APP_SECRET_YML` 값을 다시 보여 주지 않는다) 새로 두 개를 만들어 RunPod Secrets 와 백엔드 시크릿 양쪽에 똑같이 넣는다. 생성(PowerShell, 한 번에 하나): `[Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }))`
4. **GHCR 패키지 공개**: GitHub `KosAmigo` 조직 → Packages → `pair-vision` → Package settings → Change visibility → **Public**. 비활성이면 조직 Owner 가 조직 설정(Packages 의 Package creation)에서 Public 을 허용해야 한다. 공개라서 GitHub 토큰·RunPod 레지스트리 인증이 필요 없다. 이미지에는 공개 저장소 코드·공개 모델 가중치·파이썬 패키지만 들어 있고 비밀 값은 Pod 를 만들 때 Secrets 로 넣는다. 비공개로 되돌려야 하면 GitHub 읽기 전용 토큰(`read:packages`)으로 RunPod Settings → Container Registry Auth 에 `ghcr.io` 를 등록하고 그 ID 를 `PAIR_VISION_RUNPOD_REGISTRY_AUTH_ID` 로 넣는다.
5. **배포 백엔드 시크릿**: GitHub `KosAmigo/pAIr-back` → Settings → Environments → production → `APP_SECRET_YML`. 이 값은 `application-secret.yml` **파일 전체 내용**이라 고칠 때 기존 내용(DB·메일·JWT·S3 등)까지 통째로 다시 붙여 넣어야 한다. 배포용 전체 내용 사본을 git 밖 안전한 곳에 둔다. 추가·확인할 줄:

   ```yaml
   PAIR_VISION_INFERENCE_REGISTRATION: true   # Pod 가 자기 주소를 자동 등록
   PAIR_VISION_INFERENCE_URL: ""              # 비워 둠 (자동 등록이 채움)
   PAIR_VISION_INFERENCE_KEY: <3번 vision_api_key 와 같은 값>
   PAIR_VISION_EVENT_HMAC_SECRET: <3번 vision_callback_secret 과 같은 값>
   PAIR_VISION_RUNPOD_API_KEY: <2번 RunPod API 키>
   ```

   `PAIR_SERVER_VISION_ENABLED`(서버 추론 사용 여부)와 `PAIR_VISION_RUNPOD_GPU_IDS` 는 시크릿이 아니라 GitHub `production` 환경 **Variables** 에 둔다(Settings → Environments → production → Environment variables). 배포 워크플로가 이 둘만 Variables 에서 서버로 넘긴다.
   - **넣지 않는다(있으면 지운다)**: `PAIR_VISION_RUNPOD_GLOBAL_VOLUME_ID`(볼륨을 붙이면 데이터센터에 묶인다. 볼륨을 지우기 전에 이 줄을 먼저 지우고 재배포한다), `PAIR_VISION_RUNPOD_REGISTRY_AUTH_ID`(이미지가 공개라 넣으면 오히려 `unauthorized` 가 난다), `PAIR_VISION_RUNPOD_IMAGE`(기본 이미지를 덮어쓴다).
   - **GPU 순서(선택)**: Variables `PAIR_VISION_RUNPOD_GPU_IDS` 에 따옴표 없이 한 줄로. 앞에서부터 시도하고 재고가 없으면 다음으로 간다. 기본값은 싼 순서 `NVIDIA RTX A4000,NVIDIA RTX 4000 Ada Generation,NVIDIA RTX A4500,NVIDIA RTX A5000`(20명 합격 시험은 RTX A4500 에서 GPU 사용률 평균 17%·메모리 최대 3.4GB). 재고 없음 오류가 잦으면 뒤에 더 비싼 GPU 를 이어 붙인다. 이름은 RunPod 배포 화면의 GPU 이름과 같아야 한다. `PAIR_VISION_RUNPOD_CLOUD` 기본은 `SECURE`.
   - 저장한 뒤 Actions → Deploy → Run workflow 로 다시 배포해야 새 값이 들어간다.
   - **Pod 에 들어가는 값**(백엔드가 자동으로 넣는다): 이미지 `ghcr.io/kosamigo/pair-vision:gpu`, 포트 8000, 환경 변수 `VISION_API_KEY`·`VISION_CALLBACK_SECRET`(위 Secrets 참조)·`VISION_CALLBACK_URL`(`https://kosamigo.duckdns.org/internal/vision/events`). 시작 명령은 보내지 않는다(이미지 기본 `CMD`).

   | 값 | 만드는 곳 | 넣는 곳 |
   |---|---|---|
   | RunPod API 키 | RunPod Settings → API Keys | `APP_SECRET_YML` 의 `PAIR_VISION_RUNPOD_API_KEY` |
   | 추론 서버 키 | 위 생성 명령 | RunPod Secret `vision_api_key` + `APP_SECRET_YML` 의 `PAIR_VISION_INFERENCE_KEY` |
   | 콜백 비밀 | 위 생성 명령 | RunPod Secret `vision_callback_secret` + `APP_SECRET_YML` 의 `PAIR_VISION_EVENT_HMAC_SECRET` |
   | GPU 순서(선택) | 위 | production Variables 의 `PAIR_VISION_RUNPOD_GPU_IDS` |
   | 추론 서버 이미지 | `main` push 뒤 GitHub Actions 빌드 | 따로 넣지 않음(백엔드 기본값) |
6. **첫 시험(시험 전날 한 번)**: 관리자 계정으로 콘솔 → 추론 서버 → **켜기** → 상태가 `켜는 중 → 준비됨` 이 되는 시간을 잰다. RunPod Pods → `pair-vision` → Logs 에서 `모델 적재 완료 (... gpu=True ...)` 와 `백엔드에 주소 등록 완료` 를 확인하고, `Global volume ... mounted` 줄이 보이면 안 된다(보이면 볼륨 줄이 남은 것). 그다음 **끄기** → 상태가 꺼짐이 되고 Pods 목록이 비었는지 꼭 확인한다(남아 있으면 계속 과금).

### 이미지 만들기

- `Dockerfile.gpu` 는 베이스 `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`(torch 2.6 / CUDA 12.4)에 `real` 의존성과 모델 가중치(`configs/models.lock`, 빌드 때 sha256 검증)를 넣는다. `onnxruntime-gpu` 는 CUDA 12 판 `==1.22.0` 으로 고정하고 CUDA 라이브러리 경로를 ldconfig 에 등록한다(고정하지 않으면 CUDA 13 판이 깔려 `libcublasLt.so.13` 을 못 찾고 RTMW 가 CPU 로 돈다).
- 이 저장소 `main` 에 push 하면 GitHub Actions `build-gpu-image` 가 `ghcr.io/kosamigo/pair-vision:gpu`(RunPod 가 쓰는 태그)와 `:<커밋 sha 앞 12자리>`(되돌리기·추적용)를 빌드해 올린다(약 6~7분). **빌드가 success 로 끝난 뒤에 켜야 새 코드가 반영된다.**
- 수동 빌드: `docker build -f Dockerfile.gpu -t ghcr.io/kosamigo/pair-vision:gpu .`. 다른 CUDA 가 필요하면 `--build-arg BASE_IMAGE=...`(torch 는 베이스 것을 그대로 쓰고, 바뀌면 빌드가 실패하게 고정돼 있다).

### 직접 기동 (개발·로컬 백엔드 시험용)

콘솔 켜기와 **같은 시간에 쓰지 않는다**(GPU 두 대가 과금되고 주소 등록이 서로 덮는다). 직접 만든 Pod 는 쓰고 나서 지운다.

- **Pod 환경 변수**: `VISION_API_KEY`(필수) `VISION_CALLBACK_URL`(백엔드 `/internal/vision/events` 전체 주소, `https://` 형태) `VISION_CALLBACK_SECRET`(둘 다 16자 이상). 콜백 없이 연결만 시험할 때는 `VISION_ALLOW_NO_CALLBACK=1`(운영에서는 쓰지 않는다). `VISION_DETECTOR=real`·`VISION_MODELS_DIR`·`VISION_BATCH=1` 은 `start.sh` 가 기본값으로 넣는다. 비밀은 RunPod Secrets 로 넣는다.
- **`tools/runpod/bootstrap.sh`**(멱등): 빠진 시스템 라이브러리만 apt 로 설치하고, 가상환경(Pod 의 torch 재사용)과 모델 5개를 한 번만 설치·검증하고 다음부터 건너뛴다(`pyproject.toml`·`uv.lock` 이 바뀌면 재설치). RunPod PyTorch 템플릿의 torch 가 2.6 미만이면 가상환경에 torch 2.6(CUDA 맞춤)을 추가로 설치한다. 리눅스 컨테이너에서 처음 설치 약 5분 → 새 컨테이너로 재기동 → 건너뛰고 서버 기동(`/readyz` `modelsLoaded:true`)까지 확인했다.
- **`tools/runpod/start.sh`**: 준비를 확인하고 서버를 실행한다. 터미널에서 `VISION_API_KEY=<키> bash tools/runpod/start.sh`. 이미지(`VISION_PREBUILT=1`)에서는 준비를 건너뛰고 바로 띄운다. 코드·가상환경·모델은 홈 아래 `~/pair-vision-work` 에 둔다(`/workspace` 권한 문제 회피).
- **`tools/runpod/pod_entry.sh`**: 환경 변수 값을 확인(없거나 16자 미만이거나 콜백 주소 형태가 틀리면 바로 멈춤)하고 RunPod 기본 서비스(Jupyter·SSH)를 띄운 뒤 `start.sh` 를 실행한다. 로그는 `~/pair-vision-work/vision.log`(Jupyter 터미널에서 `tail -f`). 서버가 죽어도 Pod 는 켜진 채 기다린다(Restart 로 다시 띄운다).
- **노트북(저장소 밖 파일)**: `C:\dev\pAIr\dist\vision-gpu-test\` 에 서버 코드 + 모델 zip(`pair-vision-gpu-test.zip`)과 두 노트북이 있다(zip 의 크기·sha256 이 노트북에 박혀 있어 짝이다). 다시 만들기: `python tools/gpu_test/make_bundle.py --out C:/dev/pAIr/dist/vision-gpu-test`(연결 시험 노트북만: `--notebook-only --kind connect`).
  - `pair_vision_gpu_test.ipynb`(GPU 합격 시험): zip 을 구글 드라이브에 '링크가 있는 모든 사용자'로 올리고 → RunPod PyTorch 템플릿 Pod(GPU 1장, 컨테이너 디스크 30GB 이상) → JupyterLab 에 노트북 올림 → 1번 칸 `DRIVE_URL` 에 링크 → Run All(약 35~45분). 순서: zip 받기·크기/sha256 → `bootstrap.sh` → 예비 점검(`tools/gpu_test/preflight.py`: CUDA·ONNX Runtime GPU, fp16 vs fp32 검출 비교, 단계별 묶음 속도 곡선) → 서버 + 수신기(`sink.py`) → 2명 1분 부하 → 20명 x 2채널 x 초당 1장 x 20분(`tools/gpu_test/load_test.py`, 앞 1분 제외) → 합격 기준 자동 판정 → 서버 종료. 실패하면 그 칸이 원인·조치를 빨간 글씨로 내고 멈춘다. 합성 사진만 쓰고 키·서명 비밀은 실행마다 새로 만들어 출력하지 않는다.
  - `pair_vision_connect.ipynb`(백엔드 연결 시험): 실행할 때 API 키·콜백 비밀·콜백 주소를 입력받아(화면·파일에 남기지 않음) 서버를 `0.0.0.0:8000` 으로 띄우고 `https://<pod id>-8000.proxy.runpod.net` 을 출력한다. 팀원용 순서는 `연결시험_안내.txt`.
- **RunPod HTTP 포트 화면은 한 줄에 '이름 | 포트 번호' 두 칸이다.** `jupyter | 8888`, `vision | 8000` 두 줄을 둔다(이름 칸에 8888 을 넣고 번호 칸에 8000 을 넣으면 Jupyter 가 막히고 8000 은 404). 실행 중인 Pod 를 고치면 초기화된다.
- **로컬 백엔드 연결**: `pAIr-back/application-secret.yml` 에 `PAIR_SERVER_VISION_ENABLED`·`PAIR_VISION_INFERENCE_URL`·`PAIR_VISION_INFERENCE_KEY`·`PAIR_VISION_EVENT_HMAC_SECRET`. 콜백은 `cloudflared tunnel --url http://localhost:8180` 의 임시 주소 + `/internal/vision/events`(쓰지 않을 때는 끈다. 다시 켜면 주소가 바뀐다). 백엔드 값과 서버 값의 대응은 위 표와 같다. 확인: `/healthz` 200, `/readyz`(Bearer) `modelsLoaded:true`·`gpu:true`.
- RunPod 프록시(Cloudflare)는 파이썬 기본 User-Agent(`Python-urllib`)를 403 으로 막는다(`tools/runpod/check_proxy.py` 는 별도 UA 를 쓴다). Java `HttpClient`(백엔드)와 `curl` 은 통과한다.
- 재생 시험(백엔드 없이): `tools/replay/replay.py --url https://<pod 주소> --api-key <키> --photos <사진 폴더> --photo-names 1.png --duration 30` 로 `/metrics` 의 `pair_vision_frame_latency_seconds` 와 이벤트 수를 본다. 콜백은 `tools/replay/sink.py` 주소로 받아 서명 검증을 확인할 수 있다. 재생기의 임의 세션이라 백엔드로 보내면 `404 UNKNOWN_SESSION_KEY` 가 정상이고, 틀린 서명은 `403 BAD_SIGNATURE` 다.

## 환경 변수

| 이름 | 기본 | 설명 |
|---|---|---|
| `VISION_API_KEY` / `VISION_API_KEY_NEXT` | (필수 / 없음) | 백엔드 Bearer 키, 무중단 교체용 두 개 |
| `VISION_CALLBACK_URL` | 없음 | 백엔드 `/internal/vision/events` 전체 주소. 없으면 이벤트를 보내지 않고 버린 수만 센다 |
| `VISION_CALLBACK_KEY_ID` / `VISION_CALLBACK_SECRET` | `k1` / (URL 이 있으면 필수) | 서명 키 번호와 비밀. 백엔드는 `k1`·`k2` 를 동시에 받는다 |
| `VISION_REGISTER` / `VISION_REGISTER_URL` / `VISION_REGISTER_INTERVAL_S` / `VISION_PUBLIC_URL` | `1` / 콜백 주소에서 만듦 / `60`(최소 5) / `RUNPOD_POD_ID` 에서 만듦 | 주소 자동 등록. `VISION_REGISTER=0` 이면 끈다. 공개 주소를 모르면(RunPod 밖) 등록하지 않는다 |
| `VISION_MAX_SESSIONS` | 40 | 동시 세션 상한 |
| `VISION_RULES_PATH` | `configs/rules.default.yaml` | 규칙 파일 |
| `VISION_DETECTOR` / `VISION_FAKE_SCENARIO` | `fake` / `normal` | `fake` 또는 `real`. 가짜 시나리오(`hands_out` `one_hand_out` `flicker` 또는 `NORMAL:3,BOTH_OUT:10,NORMAL:1`; 프레임 표식 `FAKE:TABLET`·`FAKE:NOTE` 도 있다) |
| `VISION_MODELS_DIR` / `VISION_MODELS_LOCK` | `models` / `configs/models.lock` | 모델 폴더(git 제외)와 검증용 lock |
| `VISION_VERIFY_MODELS` | `1` | 시작할 때 모델 파일 sha256 을 lock 과 대조(`0` 이면 건너뜀) |
| `VISION_BATCH` | `0` (`start.sh`·이미지는 `1`) | `1` 이면 묶음 추론(위 "추론 구조"). `VISION_WORKERS` 는 무시 |
| `VISION_BATCH_MAX` / `VISION_BATCH_WAIT_MS` | `16` / `15` | 단계당 최대 묶음, GPU 가 놀 때 첫 프레임 뒤 더 모으는 시간 |
| `VISION_PREP_THREADS` | `4` | JPEG 풀기·CPU 전처리 스레드 |
| `VISION_DEVICE_PREPROCESS` | 비움(자동) | 전부 GPU 전처리. 비우면 GPU + `models.fast_preprocess` 일 때 켜짐, `1`/`0` 으로 강제 |
| `VISION_FP16_SKIP` | 없음 | `models.fp16: true` 여도 fp32 로 둘 모델(`dfine`, `obj365`). GPU 점검에서 결과가 다를 때 |
| `VISION_WORKERS` / `VISION_WORKER_THREADS` | `1` / `0` | `VISION_BATCH=0` 일 때만: 모델 프로세스(워커) 수와 워커당 CPU 코어·스레드 수(0=사용 가능 코어/워커 수). 응시자별로 워커를 고정 배정한다 |
| `VISION_STATE_INTERVAL_S` / `VISION_MAX_FRAME_BYTES` | `2` / `262144` | `state` 메시지 간격(초), 프레임 최대 크기 |
| `VISION_HOST` `VISION_PORT` `VISION_LOG_LEVEL` | `0.0.0.0` `8000` `INFO` | |

비밀은 환경 변수/RunPod 시크릿으로만 넣는다. `docker-compose.yml` 의 `dev-key` 는 로컬 개발 전용이다.

## 규칙 값

`configs/rules.default.yaml`(현재 `version` `2026-12-03.1`). 값을 바꾸면 `version` 도 올린다(이벤트 `rulesVersion` 에 기록된다). 이 파일만 바꿔 쓰며 서버 코드 배포는 필요 없지만, 이미지에 들어 있으므로 이미지를 다시 빌드해야 켜기에 반영된다.

| 항목 | 값 |
|---|---|
| `HANDS_OUT` / `HAND_OUT_ONE` | 7초 / 10초 연속(안 보이는 손은 "밖"), 끊김 허용 3초, 쿨다운 10초, 전환 시 합산 없음 |
| `TABLET` | 12초 연속, 끊김 허용 9초, 쿨다운 30초 (Objects365 3초 주기 표본 5번) |
| `NOTE`(COCO `book`) | 10초 연속, 끊김 허용 7초, 쿨다운 30초 |
| `SMARTWATCH` | 15초 연속, 끊김 허용 9초, 쿨다운 60초 (표본 6번). 입장 점검 `smartwatch_hold_ms` 9초 |
| `MANY_HANDS`(손 3개 이상) | 5초 연속, 그림자 모드(콜백 없음) |
| 웹캠 | `NO_FACE` 2초 · `MULTI_FACE` 1초 · `HEAD_TURN` 1.5초 · `HEAD_DOWN` 5초 · `TORSO_SHIFT`·`TORSO_TURN` 2초 연속, 끊김 허용 2.5초, 보정 3초(최소 3장). 임계값은 프론트 `PC_THRESHOLDS` 와 같다 |
| 검출 기준값 | 키보드 0.3 · 마우스 0.4 · 노트 0.3 · 태블릿 0.3 · 스마트워치 0.5 · 휴대폰 0.25 · 손 0.5 · 얼굴 0.5 |

- 끊김 허용은 검출 주기의 2배 이상이어야 한다(설정 검사가 막는다). 태블릿·스마트워치는 3초 주기의 3배로 둬 검출 한 번을 놓쳐도 이어 센다.
- 근거 사진은 합성 책상 사진 8장(2026-12-03 Objects365 실험: 태블릿 0.32~0.72, 스마트워치 0.73~0.79·없는 사진 0, 휴대폰 0.24~0.43)이다. 모델 선정 과정은 pAIr-docs `기술검증 및 개선/상혁/README.md` 를 본다.
- 끊김 허용(`gap_ms`)이 프론트의 0.4초가 아니라 2.5초인 것은 서버가 초당 1장을 분석해 프레임 2~3장 간격이기 때문이다. 프론트의 "이상이 이어지면 쿨다운 두 배" 반복 경고는 가져오지 않았다(서버는 같은 `clientId` 의 지속시간을 갱신하는 계약). 정면 얼굴 1개가 충분히 안 잡히면 오류 대신 보정을 처음부터 다시 모은다(그동안 `state.calibration` 은 `pending`, 웹캠 이벤트 없음).

### 웹캠 측정 결과 (본인 웹캠 사진 10장)

- RTMW 는 고개를 숙이거나 많이 돌린 사진에서도 얼굴을 잡는다(MediaPipe 는 놓쳐 `NO_FACE`). 숙인 사진에서 `HEAD_DOWN`(5초 지속)이 발생했고, 고개를 약 25° 돌린 사진에서 `HEAD_TURN` 이 났다(정면 8초 → 돌림 8초: 2.0초 시점).
- 머리 각도는 얼굴 6점 PnP 로 계산한다(yaw 는 응시자 오른쪽이 +, pitch 는 숙임이 +). RTMW 6점 모델의 yaw 는 MediaPipe 값보다 2배쯤 크게 나와 `yaw_scale: 0.55` 로 보정한다.
- 정면 8초 → 고개 숙임 8초 → 정면 흐름에서 `NO_FACE` 가 나고 정면으로 돌아오면 final 로 닫혔다. 보정 → 이벤트 → 서명 콜백까지 동작한다.

### 시선(`GAZE_AWAY`)이 꺼진 이유 (측정, 본인 사진 1명)

같은 사진을 해상도·화질만 바꿔 `gaze_x`(눈을 영상 왼쪽으로 크게 돌린 사진 / 오른쪽 사진)를 재면:

| 해상도 | 왼쪽 | 오른쪽 | 정면 `gaze_y` 흔들림 |
|---|---|---|---|
| 400px q55 (계약 웹캠 값) | -0.32 | +0.27 | +0.14 |
| 400px q95 | -0.29 | +0.46 | -0.15 |
| 640px q85 | -0.72 | +0.71 | -0.15 |
| 960px q90 | -0.83 | +0.50 | -0.27 |

계약 값(400px·q55)에서는 시선 값이 절반 아래로 줄어 기준값 0.45 를 거의 못 넘고, 정면에서도 `gaze_y` 가 사진마다 ±0.15~0.3 흔들린다. 그래서 사용자 결정(2026-11-26)으로 시선 탐지는 하지 않는다(기본 꺼짐, 이벤트 없음. 계약의 유형 목록은 그대로). 다시 켜려면 `webcam.rules.gaze_away.enabled: true` 이고, 웹캠 `maxEdge` 를 640 안팎으로 올리거나(대역폭·100KB 한도 영향 확인 필요) 시선을 그림자 모드로 두고 기준값을 다시 정해야 한다. 시선 X 부호는 프론트 주석("+ = 응시자 오른쪽")과 반대로 나오지만 규칙이 절댓값을 써서 영향이 없다.

## GPU 합격 시험 실측 (2026-11-27, RunPod RTX A4500 20GB · CPU 48코어 - 합격)

`tools/gpu_test/` 노트북 한 번 실행. 조건: 응시자 20명 x 웹캠·휴대폰 x 초당 1장 x 20분(앞 1분 제외), 합성 사진, `VISION_BATCH=1`, 규칙 `2026-11-27.1`(모델은 당시 OWLv2 판이다. 현재 Objects365 판으로 같은 조건의 재측정은 하지 않았다), 부하는 Pod 안 127.0.0.1.

| 합격 기준 | 실측 | 한도 |
|---|---|---|
| 버린 사진 | 0 / 47,994장 (0%) | 1% |
| 경고 지연 p95 | 0.10초 (100% 가 3초 안) | 3초 |
| 끊김 초과 휴대폰(>3초) / 웹캠(>2.5초) | 0% / 0% (간격 p95 1.37초) | 1% |

- 정합성: `/readyz` gpu=true, 모델 sha256 lock 대조 통과, 모델 오류 0, 콜백 실패 0, 서명 검증 수신기에 이벤트 107건(시작·끝 합쳐 184번 전송) 도착.
- 자원: GPU 사용률 평균 17%·최대 63%, GPU 메모리 최대 3.4GB, load1 평균 2.58.
- 묶음 속도 곡선(장당 ms): D-FINE 1장 27 → 16장 4.4 · RTMW 1장 4.7 → 32장 1.3 · YOLOX 7.7(배치 1 고정, 이득 없음).
- 프록시 경유 WebSocket·백엔드 콜백·실기기 테스트 회차는 2026-11-30 에 통과했다(프록시 경유 `/healthz`·`/readyz`·WebSocket, 손 없는 책상 사진 25장 재생 → `HANDS_OUT` 시작·끝 서명 콜백이 백엔드에 도착, 실기기에서 입장·QR·서버 연결 점검·사진 처리 확인).
- 결론: GPU 1장 20명 실시간 감독을 유지한다(사후 분석 전환 안 함).

## 구조

`src/pair_vision/{api,auth,session,pipeline,models,rules,evidence,health,metrics}`, `configs/`(규칙·모델 lock), `tools/{replay,runpod,gpu_test,bench,capacity_sim,models}`, `tests/`, `docs/`(모델 후보 조사·측정용 사진 수집 가이드). 설계 문서는 pAIr-docs 에 있고 여기엔 링크만 둔다.
