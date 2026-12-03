# 시험 당일 런북 (골격)

> 설계 §10·§11 의 절차를 채워 넣는 자리. 아래 **TODO** 는 실측·결정 뒤에 채운다.

## 0. 시험 전날
- [ ] 백엔드 `PAIR_SERVER_VISION_ENABLED` 와 대상 회차 `server_vision` 확인
- [ ] 키 교체가 필요하면 `VISION_API_KEY_NEXT` 로 새 키를 먼저 올리고, 백엔드를 새 키로 바꾼 뒤 옛 키를 내린다
- [ ] 콜백 비밀 키 번호(`k1`/`k2`) 가 백엔드와 같은지 확인
- [ ] 규칙 값(`configs/rules.default.yaml`)과 `version` 확인

## 1. 시험 시작 전 (RunPod 기동)
> **운영(배포 백엔드)은 §7 의 콘솔 버튼 방식이 기본이다**(설치를 끝낸 GHCR 공개 이미지, 켜기부터 준비됨까지 약 3분, 2026-12-01 실측). 관리자가 사이트 콘솔에서 "켜기"를 누르고 "준비됨"이 뜨면 아래 2~4번 확인만 한다(콘솔 상태가 `/readyz`·주소 등록을 이미 확인한다). 0~1번(이미지·Pod 직접 만들기)은 **로컬 시험·직접 기동용**으로 남는다(§6).

0. 이미지: `docker build --build-arg UV_EXTRAS="--extra real" --build-arg BASE_IMAGE=<CUDA 런타임+Python 3.12> -t pair-vision:gpu .` (**아직 빌드해 보지 못함**). 가중치 5개(`dfine-small-coco/` `owlv2-base-patch16-ensemble/` `hand_landmarker.task` `face_landmarker.task` `pose_landmarker_lite.task`)는 RunPod 네트워크 볼륨에 두고 `VISION_MODELS_DIR` 로 가리킨다. sha256 은 `configs/models.lock` 과 시작할 때 대조된다.
0-1. 환경 변수: `VISION_DETECTOR=real`, `VISION_MODELS_DIR`, `VISION_API_KEY`, `VISION_CALLBACK_URL`, `VISION_CALLBACK_SECRET`(RunPod 시크릿). 모델 적재에 수십 초 걸리므로 시험 30분 전에 올린다.
1. 인스턴스 기동, 컨테이너 시작 (운영은 콘솔 "켜기", §7-2). 서버 추론 회차의 응시자는 서버가 준비되기 전에는 503 `VISION_SERVER_NOT_READY` 로 입장하지 못하므로 시험 시각 전에 준비됨을 확인한다
2. `GET /healthz` 200, `GET /readyz` 200 (`modelsLoaded`, `gpu`, `maxSessions`, `rulesVersion` 확인)
3. 백엔드가 `/readyz` 를 5초마다 호출하는지(연속 3회 실패 시 제외) 확인
3-1. 실제 모델이면 `/readyz` 의 `modelsLoaded:true`, `gpu`, `rulesVersion` 확인. 모델 폴더 sha256 이 `configs/models.lock` 과 다르면 서버가 시작하지 않는다(로그의 `모델 검증 실패`). 가중치는 이미지에 넣지 않고 `VISION_MODELS_DIR` 볼륨에 둔다.
4. 시험 직전 리허설: `tools/replay/replay.py` 로 몇 스트림을 흘려 콜백이 백엔드까지 가는지 확인

## 2. 시험 중 감시
> 시험 당일 전체 운영(회차 전 점검, 감독 중단·링크 복구, 장애별 조치, 시험 뒤)은 pAIr-docs `설계/실전시험_당일_운영_런북.md` 를 본다. 이 절은 추론 서버 쪽 지표만 적는다.
- Grafana 는 운영 서버 안에서만 열린다: `ssh -L 3000:127.0.0.1:3000 <사용자>@<서버>` 로 터널을 만든 뒤 `http://localhost:3000`(대시보드 "pAIr 한눈에"). 다만 운영 Prometheus 는 백엔드(`pair-backend`)만 읽으므로 **아래 `pair_vision_*` 지표는 Grafana 에 나오지 않는다**(추론 서버 `/metrics` 를 직접 봐야 한다. 수집 방법은 정해지지 않았다).
- 지표(`/metrics`): `pair_vision_sessions`, `pair_vision_frames_dropped_total`, `pair_vision_frame_latency_seconds`, `pair_vision_callback_queue_size`, `pair_vision_callback_failures_total`, `pair_vision_gpu_utilization_ratio`
- 경고 기준(폐기율·지연·GPU)은 M5 실측 뒤 정한다. 콜백 대기 큐가 계속 늘면 백엔드 `/internal/vision/events` 장애를 의심한다.
- 장애 시: 컨테이너 재시작 → 백엔드가 활성 세션에 `start(recalibrate:true)` 를 다시 호출한다(계약 §3-6). 재시작한 동안은 백엔드가 감독 중단으로 기록한다.

## 3. 교체·종료
- 무중단 교체: `POST /v1/admin/drain` → `/readyz` 의 `sessions` 가 0 이 될 때까지 대기 → 종료 (drain 중에도 `/readyz` 는 200 이고 `draining:true`)
- 시험 종료: 백엔드가 각 세션에 `end` 를 호출했는지(`sessions` 0) 확인 후 인스턴스를 내린다. **운영은 콘솔의 "끄기"(§7-2)**: 시험 중 응시자가 있으면 경고·409 가 나오므로 0명을 확인하고 끈다. 잊어도 응시자 0명이 1시간 이어지면 자동으로 꺼진다. 콘솔로 끄면 Pod 가 Terminate 되어 Pod 는 사라진다(다음엔 새로 켠다).
- 종료 전 콜백 대기 큐(`pair_vision_callback_queue_size`)가 0 인지 확인 — 남아 있으면 마지막 이벤트가 유실된다

## 4. 시험 뒤
- [ ] 로그에 사진·키·서명이 없는지 샘플 점검 (접근 로그는 꺼져 있어야 함)
- [ ] 폐기율·지연·오탐 기록을 §12 측정 표에 옮김
- [ ] 감독 사진 보관: 서버 추론 회차는 종료 뒤 이벤트 구간 사진 3일(삭제 예정 1일 전부터 3일씩 최대 2번 연장), 상시 저장분(웹캠·휴대폰 전체)은 3일이고 연장이 없다. 판단·분쟁에 쓸 사진은 삭제 예정 전에 콘솔에서 연장한다

## 5. 실제 모델 로컬 실행 (이 PC, CPU)
- README 의 "실제 모델로 실행" 절 순서대로: 콜백 수신기(`tools/replay/sink.py`) → `VISION_DETECTOR=real` 서버 → `tools/replay/replay.py --photos <폴더>`.
- CPU 에서는 `VISION_RULES_PATH=configs/rules.local-cpu.yaml` 을 쓴다(OWLv2 주기 30초). 운영 파일이 아니다.
- 웹캠 채널은 `replay.py --channel webcam` 으로 흘린다(얼굴이 나온 사진이 있어야 보정이 끝나고 이벤트가 난다).
- 확인할 것: `/readyz` `modelsLoaded`, sink 에 서명 검증된 `HANDS_OUT`·`HAND_OUT_ONE`·`TABLET`·`NOTE`·`SMARTWATCH`, `/metrics` 의 `pair_vision_shadow_events_total{type="MANY_HANDS"}`(그림자).
- 롤백: 서버 모델 문제는 백엔드 스위치를 끄는 것으로 되돌린다(설계 §14-3). 서버가 죽어도 시험은 계속되고 감독 중단으로 기록된다.

## 6. 팀원용: RunPod 에 실제 모델 올려 보기 (GPU 는 아직 한 번도 안 돌려 봤다)
> §6-4~6-7(노트북·템플릿)은 **로컬 백엔드·터널 시험과 직접 기동용**으로 그대로 둔다. 배포 서비스의 시험 날 켜기·끄기는 §7.
1. **이미지 만들기**(이 PC 에서 CPU 로 빌드·실행은 확인됨, 19.6GB): 저장소 `main` 에서
   `docker build --build-arg UV_EXTRAS="--extra real" -t <레지스트리>/pair-vision:real .`
   Linux 용 PyPI torch 에 CUDA 라이브러리가 들어 있어서 기본 베이스(`python:3.12-slim`)로도 GPU 가 잡힐 것으로 본다(**미검증**). 안 잡히면 `--build-arg BASE_IMAGE=<CUDA 런타임+Python 3.12 이미지>` 를 준다.
2. **레지스트리에 올리기**: `docker push <레지스트리>/pair-vision:real` (용량이 커서 회선이 느리면 빌드·푸시를 빠른 네트워크 머신이나 CI 에서 한다).
3. **가중치 준비**: RunPod 네트워크 볼륨(또는 Pod 볼륨)에 `models/` 와 같은 구조로 5개를 둔다: `dfine-small-coco/` `owlv2-base-patch16-ensemble/` `hand_landmarker.task` `face_landmarker.task` `pose_landmarker_lite.task` (sha256 은 `configs/models.lock`, 시작할 때 자동 검증; 파일은 git 에 없으니 이 PC 의 `models/` 를 복사해 간다).
4. **Pod 만들기**(RunPod 화면 항목 이름은 확인 필요): 위 이미지, GPU 1장(측정은 RTX 4000 Ada 20GB), 볼륨을 `/models` 에 마운트, HTTP 포트 8000 공개, 환경 변수:
   `VISION_DETECTOR=real` `VISION_MODELS_DIR=/models` `VISION_API_KEY=<비밀>` `VISION_CALLBACK_URL=<백엔드 /internal/vision/events>` `VISION_CALLBACK_SECRET=<비밀>` (`VISION_CALLBACK_KEY_ID` 기본 k1). 비밀은 RunPod 시크릿으로.
5. **확인**: 모델 적재에 수십 초. `GET /healthz`(인증 없음) → 200, `GET /readyz`(Bearer `VISION_API_KEY`) → `modelsLoaded:true` **`gpu:true`**. `gpu:false` 면 GPU 가 안 잡힌 것(로그 확인, 위 1번 베이스 이미지 대안).
6. **재생 시험**(백엔드 없이): 이 PC 에서 `tools/replay/replay.py --url https://<pod 주소> --api-key <키> --photos <사진 폴더> --photo-names 1.png --duration 30` 를 돌려 `/metrics` 의 `pair_vision_frame_latency_seconds`(OWLv2 가 있는 프레임 포함)와 이벤트 수를 본다. 콜백은 백엔드 대신 `tools/replay/sink.py` 주소로 받아 서명 검증을 확인할 수 있다.
7. **하지 않는 것**: 백엔드 스위치는 켜지 않는다(로컬 시험 → 배포 테스트 → 롤백 순서, 설계 §14). 사진·키·콜백 비밀을 로그나 채팅에 남기지 않는다.

### 6-1. 노트북으로 한 번에 (총괄 노트북, 저장소 밖 파일)
RunPod PyTorch 템플릿 Pod 의 JupyterLab 에 총괄 노트북을 복사해 위에서부터 실행한다: 코드 받기(`git clone`, 비공개면 토큰을 물어봄) → `pip install -e ".[real]"` → 모델 5개 내려받기(Hugging Face·Google)와 `models.lock` sha256 검증 → 서버 실행 → `gpu` 확인 → 재생 시험(사진이 없으면 합성 이미지로 속도만) → 종료. **노트북은 GitHub 의 `main` 을 받으므로 먼저 이 저장소를 푸시해 둬야 한다.** 사진·응시자 실사진은 노트북에 들어 있지 않다. GPU 에서는 아직 돌려 보지 못했다.

### 6-2. 백엔드 연결 (백엔드 `feat/server-vision` 의 `application.yml` 확인 결과)
| 백엔드 환경 변수 | 넣을 값 (서버 쪽 대응) |
|---|---|
| `PAIR_VISION_INFERENCE_URL` | 추론 서버 주소 (RunPod HTTP 프록시 `https://<pod id>-8000.proxy.runpod.net`) |
| `PAIR_VISION_INFERENCE_KEY` | 서버 `VISION_API_KEY` 와 같은 값 (Bearer) |
| `PAIR_VISION_EVENT_HMAC_SECRET` (`..._NEXT` 는 교체용) | 서버 `VISION_CALLBACK_SECRET` 과 같은 값. 서버 `VISION_CALLBACK_KEY_ID` 는 `k1`(`..._NEXT` 는 `k2`) |
| `PAIR_SERVER_VISION_ENABLED` | **`false`** 로 두고 시작(테스트 회차에서만 켠다) |
- 서버 → 백엔드 콜백 주소 `VISION_CALLBACK_URL` 은 백엔드의 `/internal/vision/events` 전체 주소(RunPod 에서 닿는 공개 주소).
- 백엔드 `develop` 에 실제 클라이언트 `RunPodInferenceClient`(REST + `/v1/stream` WebSocket)가 있다. `PAIR_VISION_INFERENCE_URL` 이 비어 있으면 가짜 `StubInferenceClient` 를 쓴다. 연결 확인 절차는 §6-6.

### 6-3. Pod 를 켤 때마다 라이브러리·모델을 다시 받지 않기 (영구 볼륨 + 스크립트)
- **원인**: Pod 를 다시 켜면 컨테이너 디스크가 초기화되어 apt 로 깐 시스템 라이브러리(libEGL·libxcb 등)와 pip 로 깐 패키지가 사라진다. 영구 볼륨(`/workspace`)만 남는다. **Pod 를 만들 때 Volume(영구 저장소)을 반드시 붙인다.**
- **해결**: `tools/runpod/bootstrap.sh` (멱등): ① 빠진 시스템 라이브러리만 apt 로 설치(수 초) ② `/workspace/venv-vision` 가상환경(Pod 의 torch 재사용)과 ③ 모델 5개를 영구 볼륨에 한 번만 설치·검증하고 다음부터 건너뜀(`pyproject.toml`·`uv.lock` 이 바뀌면 재설치). 리눅스 컨테이너에서 "처음 설치 약 5분 → 새 컨테이너로 재기동 → 가상환경·모델 건너뛰고 서버 기동(readyz `modelsLoaded:true`)"까지 확인했다. GPU 는 미검증.
- **실행 방법 두 가지**
  1. **총괄 노트북**(저장소에 넣지 않고 별도 파일로 전달해 RunPod 의 Jupyter 에 복사해 쓴다. 노트북이 저장소를 스스로 `git clone`/`git pull` 한다): Pod 를 켤 때마다 `Run All` 한 번이면 코드 받기/갱신 → 환경 준비(bootstrap.sh) → 서버 실행 → 외부 접속 확인 → 백엔드 값 출력까지 한다. 키·콜백 정보는 처음 한 번만 묻고 `/workspace/.pair-vision.env`(본인만 읽기)에 저장해 다음부터 같은 값을 쓴다. 사진 재생 시험(`RUN_TEST`)과 서버 끄기(`STOP`)는 스위치를 바꿔야 실행된다.
  2. 노트북 없이: Pod 터미널에서 `git clone` 후 `VISION_API_KEY=<키> bash tools/runpod/start.sh` (RunPod 템플릿의 Container Start Command 로 `bash /workspace/pAIr-vision/tools/runpod/start.sh` 를 줘도 된다. 콜백을 쓰면 `VISION_CALLBACK_URL`·`VISION_CALLBACK_SECRET` 도 환경 변수로).
- 코드를 갱신하려면 `git -C /workspace/pAIr-vision pull` 후 다시 실행. 새 모델이나 패키지 변경은 위 스크립트가 알아서 반영한다.
- 이 방식도 첫 기동은 느리다(패키지 수 GB + 모델 약 700MB). 첫 기동을 없애려면 도커 이미지에 다 넣어 레지스트리에 올리는 방식(§1·§6)이 첫 기동은 빠르지만, 콘솔 켜기는 이 이미지를 쓰지 않고 Global 볼륨(§7)을 쓴다.

### 6-4. 압축 파일(구글 드라이브) 방식 - 권장 (저장소·토큰 불필요)
- 서버 코드 + 모델 5개를 `pair-vision-bundle.zip`(약 716MB)으로 묶어 구글 드라이브('링크가 있는 모든 사용자')에 올리고, 총괄 노트북(저장소 밖 파일)과 함께 전달한다. 노트북이 링크로 받아 **크기·sha256 을 검증**하고 풀어서 쓴다(모델은 zip 안에 있어 따로 내려받지 않는다). zip 을 JupyterLab 에 직접 올려도 된다(파일 이름 `pair-vision-bundle.zip`).
- 코드·가상환경·모델은 `/workspace` 가 아니라 홈 아래 `~/pair-vision-work` 에 둔다(`/workspace` 권한 문제 회피). 서버 키 같은 작은 설정 파일만 `/workspace/.pair-vision/env.json` 에 저장한다. Pod 를 새로 만들면 압축 해제와 파이썬 패키지 설치를 다시 한다.
- 새 버전을 배포하려면 zip 과 노트북을 다시 만들어 교체한다(zip 의 크기·sha256 이 노트북에 박혀 있어 둘은 짝이다).
- RunPod PyTorch 템플릿의 torch 가 2.6 미만이면 `bootstrap.sh` 가 가상환경에 torch 2.6(CUDA 맞춤)을 추가로 설치한다.

### 6-5. GPU 1장 합격 시험 노트북 (2026-11-27, `docs/intent/realtime-vision-20.md`)
- 산출물(저장소 밖): `C:\dev\pAIr\dist\vision-gpu-test\pair-vision-gpu-test.zip`(서버 코드 + 모델) 과 `pair_vision_gpu_test.ipynb`(zip 의 크기·sha256 이 박혀 있어 둘은 짝). 다시 만들기: `python tools/gpu_test/make_bundle.py --out C:/dev/pAIr/dist/vision-gpu-test`.
- 사용자: zip 을 구글 드라이브에 올려 '링크가 있는 모든 사용자'로 공유 → RunPod PyTorch 템플릿 Pod(GPU 1장, 컨테이너 디스크 30GB 이상) → JupyterLab 에 노트북 올림 → 1번 칸 `DRIVE_URL` 에 링크 → **Run All**(약 35~45분).
- 노트북 순서: zip 받기·크기/sha256 → 풀린 파일 sha256 → `bootstrap.sh` → **예비 점검**(`tools/gpu_test/preflight.py`: CUDA·ONNX Runtime GPU, fp16 vs fp32 최종 검출 비교 - 다른 모델은 자동 fp32, 단계별 묶음 속도 곡선) → 서버(`VISION_BATCH=1`, 모델 sha256 대조) + 수신기(`sink.py`, 서명 검증) → 2명 1분 짧은 부하(콜백·지표 정상인지) → **20명 x 2채널 x 초당 1장 x 20분**(`tools/gpu_test/load_test.py`, 앞 1분 제외) → 합격 기준 3개 자동 판정 + 근거 표 → 서버 종료.
- 실패하면 그 칸이 원인·조치를 빨간 글씨로 내고 멈춘다(GPU 없음, 디스크 부족, 링크·해시 불일치, 설치 실패, CUDA 미인식, gpu:false, 콜백 실패 등). 응시자 0 의 휴대폰은 손 없는 책상 사진(probe)을 보내 손 이탈 → 서명 콜백이 반드시 생긴다(인원·부하는 같음).
- 합성 사진만 쓴다(실사진·키·비밀 없음). 키·서명 비밀은 실행마다 새로 만들고 출력하지 않는다.
- **결과(2026-11-27, RTX A4500 20GB): 합격** - 버린 사진 0%, 지연 p95 0.10초, 끊김 초과 0%/0%, 정합성 모두 통과, GPU 사용률 평균 17%. 세부·묶음 속도 곡선은 README "GPU 합격 시험 실측". 프록시 경유 WebSocket·백엔드 콜백·실기기 테스트 회차는 §6-6 에서 확인(2026-11-30). 운영 전 남은 확인: 실사진·실응시로 모델 정확도(오탐·미탐, 규칙 기준값) 측정.

### 6-6. 백엔드 연결 시험 (2026-11-30, 로컬 백엔드 ↔ RunPod)
- 산출물(저장소 밖): `C:\dev\pAIr\dist\vision-gpu-test\pair_vision_connect.ipynb`(GPU 합격 시험과 **같은 zip**) + `연결시험_안내.txt`(팀원용 순서). 다시 만들기: `python tools/gpu_test/make_bundle.py --out C:/dev/pAIr/dist/vision-gpu-test --notebook-only --kind connect`.
- 노트북은 API 키·콜백 비밀·콜백 주소를 실행할 때 입력받아(화면·파일에 남기지 않음) 서버를 `0.0.0.0:8000` 으로 띄우고 `https://<pod id>-8000.proxy.runpod.net` 을 출력한다.
- **RunPod HTTP 포트 화면은 한 줄에 '이름 | 포트 번호' 두 칸이다.** `jupyter | 8888`, `vision | 8000` 두 줄을 둔다(이름 칸에 8888 을 넣고 번호 칸에 8000 을 넣으면 Jupyter 가 막히고 8000 은 404). 실행 중인 Pod 를 고치면 초기화된다.
- 로컬 백엔드: `pAIr-back/application-secret.yml` 에 `PAIR_SERVER_VISION_ENABLED`·`PAIR_VISION_INFERENCE_URL`·`PAIR_VISION_INFERENCE_KEY`·`PAIR_VISION_EVENT_HMAC_SECRET`. 콜백은 `cloudflared tunnel --url http://localhost:8180` 의 임시 주소 + `/internal/vision/events`(쓰지 않을 때는 끈다. 다시 켜면 주소가 바뀐다).
- RunPod 프록시(Cloudflare)는 **파이썬 기본 User-Agent(`Python-urllib`)를 403** 으로 막는다(`check_proxy.py` 는 별도 UA 를 쓴다). Java `HttpClient`(백엔드)는 통과.
- **결과(2026-11-30, 팀원 계정 Pod): 통과** - 프록시 경유 `/healthz`·`/readyz`(gpu:true)·WebSocket 연결 성공. 이 PC 에서 손 없는 책상 사진 25장 재생 → `HANDS_OUT` 시작·끝 이벤트 → 서명 콜백이 터널로 백엔드에 도착해 `404 UNKNOWN_SESSION_KEY`(재생기의 임의 세션이라 정상). 같은 주소로 틀린 서명을 보내면 `403 BAD_SIGNATURE` 라서, 서버 콜백은 서명 검증을 통과한 것이다.
- **테스트 회차 실기기 통과(2026-11-30)**: 사용자가 PC 웹캠 + 휴대폰으로 입장·QR·서버 연결 점검(업로드 지연 약 5ms)·사진 처리(휴대폰 사진 처리 지연 평균 약 0.06초)까지 모든 테스트를 직접 확인했다.
- **확정하지 않은 것: 모델 정확도(오탐·미탐)와 규칙 기준값.** 오늘 이후 실사진·실응시로 계속 시험한다.
- Pod 를 새로 만들면 프록시 주소(`<pod id>-8000.proxy.runpod.net`)가 바뀐다 → §6-7 의 주소 자동 등록으로 해결(2026-11-30). 백엔드 `/readyz` 주기 감시 로그 확인.

### 6-7. RunPod 템플릿으로 자동 기동 (노트북 없이, 2026-11-30 작성 · 실제 Pod 미검증)
- 목적: Pod 를 켤 때마다 노트북에 키·콜백을 입력하지 않는다. 값은 RunPod 에 한 번 저장하고 Pod 가 켜지면 서버가 자동으로 뜬다.
- **1) Secrets** (왼쪽 메뉴 Secrets → Create Secret): `vision_api_key` = 백엔드 `PAIR_VISION_INFERENCE_KEY` 와 같은 값, `vision_callback_secret` = 백엔드 `PAIR_VISION_EVENT_HMAC_SECRET` 과 같은 값.
- **2) Template** (왼쪽 메뉴 Templates → New Template):
  - Container Image: Pod 에 쓰던 RunPod PyTorch 이미지 그대로. Container Disk 30GB 이상.
  - HTTP Ports: `jupyter | 8888`, `vision | 8000` 두 줄.
  - Container Start Command (한 줄):
    `bash -c 'D=$HOME/pAIr-vision; git clone -q https://github.com/KosAmigo/pAIr-vision "$D" 2>/dev/null || git -C "$D" pull -q --ff-only; exec bash "$D/tools/runpod/pod_entry.sh"'`
  - Environment Variables:

    | 이름 | 값 |
    |---|---|
    | `VISION_API_KEY` | `{{ RUNPOD_SECRET_vision_api_key }}` |
    | `VISION_CALLBACK_SECRET` | `{{ RUNPOD_SECRET_vision_callback_secret }}` |
    | `VISION_CALLBACK_URL` | `https://kosamigo.duckdns.org/internal/vision/events` |

    `VISION_DETECTOR=real`·`VISION_MODELS_DIR`·`VISION_BATCH=1`·포트는 `start.sh` 가 기본값으로 넣으므로 적지 않아도 된다.
- **3) Pod 만들기**: 이 템플릿을 고른다. `pod_entry.sh` 가 값을 확인하고(없거나 16자 미만이거나 콜백 주소 형태가 틀리면 바로 멈춤) RunPod 기본 서비스(Jupyter·SSH)를 띄운 뒤 `start.sh` 로 준비·서버 실행을 한다. 첫 기동은 패키지·모델 설치로 수 분 걸린다.
- **확인**: Jupyter 터미널에서 `tail -f ~/pair-vision-work/vision.log`. 로그 첫 부분에 이 Pod 의 주소가 나온다(자동 등록을 쓰면 백엔드에 직접 넣을 필요 없음). 밖에서는 `https://<pod id>-8000.proxy.runpod.net/healthz` → 200.
- 서버가 죽어도 Pod 는 켜진 채 기다린다(로그 확인용). 고친 뒤 Pod 를 Restart 하면 코드도 `git pull` 로 갱신된다.
- 콜백 없이 연결만 시험할 때는 `VISION_ALLOW_NO_CALLBACK=1`. 운영에서는 쓰지 않는다.
- **주소 자동 등록 (2026-11-30)**: Pod 를 새로 만들면 프록시 주소가 바뀌지만, 서버가 모델 적재 뒤 자기 주소(`https://$RUNPOD_POD_ID-8000.proxy.runpod.net`)를 백엔드 `POST /internal/vision/register` 에 콜백 비밀로 서명해 알리고 60초마다 반복한다(백엔드 재시작 대비). 백엔드 `APP_SECRET_YML` 에 `PAIR_VISION_INFERENCE_REGISTRATION: true` 를 한 번 넣어 두면 `PAIR_VISION_INFERENCE_URL` 은 비워 둬도 되고 재배포가 필요 없다. 등록 주소는 `VISION_CALLBACK_URL` 의 `/events` 를 `/register` 로 바꿔 만든다(`VISION_REGISTER_URL` 로 바꿀 수 있음). 끄기 `VISION_REGISTER=0`, 주기 `VISION_REGISTER_INTERVAL_S`(기본 60, 최소 5). 서버 로그에 `백엔드에 주소 등록 완료` 가 나오면 성공, `주소 등록 거절 status=404` 면 백엔드 등록 스위치가 꺼진 것이다.
- 백엔드는 RunPod 프록시 주소 형태(`https://<pod id>-<port>.proxy.runpod.net`)만 받고, 180초 동안 다시 알리지 않으면 등록을 버린다. 그래도 같은 콜백 비밀을 아는 사람은 다른 RunPod Pod 주소를 등록할 수 있으므로 비밀은 RunPod Secrets·GitHub 시크릿에만 둔다. 같은 Pod 를 Stop/Start 하면 주소는 그대로다.
- 미검증: 실제 RunPod Pod 에서 이 템플릿으로 띄운 적은 없다. 특히 시작 명령을 바꿨을 때 이미지의 `/start.sh` 로 Jupyter·SSH 가 살아나는지 처음 띄울 때 확인한다.

## 7. 콘솔에서 추론 서버 켜기·끄기 (배포 백엔드, 2026-11-30 결정, 2026-12-01 GHCR 공개 이미지 방식으로 확정)
> 의도: `docs/intent/vision-server-console-toggle.md`(콘솔 버튼·ADMIN·Terminate·1시간 자동 끄기)와 `docs/intent/vision-server-global-volume.md`(켜는 방식을 정하던 기록, 아래 결과로 대체됨). **상태: 2026-12-01 RunPod 에서 실제로 켜기 → 준비됨(약 3분, `gpu=True`, 주소 자동 등록) → 끄기(Pod 삭제)를 확인했다.**
> 목적: 관리자만 사이트 콘솔 버튼으로 추론 서버(RunPod GPU)를 켜고 끈다. 노트북·키·주소 입력이 없다. 백엔드가 RunPod API 로 Pod 를 만들고(Terminate 로 지움) 켜진 시간만 과금된다.
> **켜는 방식**: **설치를 끝낸 도커 이미지** `ghcr.io/kosamigo/pair-vision:gpu`(`Dockerfile.gpu`: 서버 코드·패키지·모델 가중치 포함, 압축 약 4.6GB, GHCR **Public**)를 쓴다. Pod 는 이미지의 기본 시작(`CMD`, `tools/runpod/pod_entry.sh`)으로 설치·다운로드 없이 바로 서버를 띄운다. `pAIr-vision` main 에 push 하면 GitHub Actions(`build-gpu-image`)가 이미지를 다시 빌드한다(약 6~7분). **빌드가 끝나야 새 코드가 켜기에 반영된다.**
> **Global 볼륨은 쓰지 않는다.** ① 볼륨을 붙이면 Pod 가 볼륨의 데이터센터에 묶여 GPU 재고 없음 오류가 잦았다. ② 이 볼륨은 이미 있는 파일을 덮어쓰거나 권한을 바꾸는 작업이 막혀(`Operation not permitted`) 가상환경·`pip` 설치가 볼륨 위에서 실패했다. (노트북·템플릿 방식의 `bootstrap.sh`/`volume_env.sh` 는 로컬·직접 기동용으로 남아 있다.)

### 7-1. 처음 한 번 준비 (사람이 한다, 비밀은 RunPod Secrets·백엔드 시크릿에만)
1. **RunPod Secrets**(왼쪽 메뉴 Secrets → Create Secret): `vision_api_key`(백엔드 `PAIR_VISION_INFERENCE_KEY` 와 같은 값), `vision_callback_secret`(백엔드 `PAIR_VISION_EVENT_HMAC_SECRET` 과 같은 값). §6-7 에서 이미 만들었으면 그대로 쓴다. Pod 의 환경 변수가 `{{ RUNPOD_SECRET_vision_api_key }}`·`{{ RUNPOD_SECRET_vision_callback_secret }}` 로 이 이름을 참조하므로 **이름을 바꾸지 않는다**.
2. **GHCR 패키지 공개**: GitHub `KosAmigo` 조직 → Packages → `pair-vision` → Package settings → Change visibility → **Public**. 비활성이면 조직 Owner 가 조직 설정(Packages 의 Package creation)에서 Public 을 허용해야 한다. 공개라서 GitHub 토큰·RunPod 레지스트리 인증이 필요 없다.
3. **배포 백엔드 시크릿**(`APP_SECRET_YML`): 아래를 넣고 재배포한다. 값은 git·로그·브라우저에 남기지 않는다.
   - `PAIR_VISION_RUNPOD_API_KEY`: RunPod API 키(RunPod Settings → API Keys).
   - `PAIR_VISION_INFERENCE_REGISTRATION: true`: Pod 가 켜지면 자기 주소를 백엔드에 자동 등록(§6-7 "주소 자동 등록"). `PAIR_VISION_INFERENCE_URL` 은 비워 둔다.
   - `PAIR_VISION_INFERENCE_KEY`, `PAIR_VISION_EVENT_HMAC_SECRET`: 위 1번 Secrets 와 같은 값. `PAIR_SERVER_VISION_ENABLED` 는 시크릿이 아니라 GitHub `production` 환경 Variables 로 둔다(`APP_SECRET_YML` 에는 넣지 않는다, 배포 워크플로가 서버로 넘긴다). 대상 회차 `server_vision` 은 기존대로(§0).
   - **넣지 않는다(있으면 지운다)**: `PAIR_VISION_RUNPOD_GLOBAL_VOLUME_ID`(볼륨을 붙이면 데이터센터에 묶인다), `PAIR_VISION_RUNPOD_REGISTRY_AUTH_ID`(이미지가 공개라 넣으면 오히려 `unauthorized` 가 난다), `PAIR_VISION_RUNPOD_IMAGE`(기본 이미지를 덮어쓴다).
4. **GPU 순서(선택)**: GitHub `production` 환경의 Variables 에 `PAIR_VISION_RUNPOD_GPU_IDS` 를 따옴표 없이 한 줄로 둔다. 앞에서부터 시도하고 재고가 없으면 다음으로 간다. 기본값은 싼 순서 `NVIDIA RTX A4000,NVIDIA RTX 4000 Ada Generation,NVIDIA RTX A4500,NVIDIA RTX A5000`. 재고 없음 오류가 잦으면 비싼 GPU 를 뒤에 더한다. 배포 워크플로가 Variables 에서 서버로 넘기는 값은 `PAIR_VISION_RUNPOD_GPU_IDS` 와 `PAIR_SERVER_VISION_ENABLED`(서버 추론 사용 여부) 두 개뿐이다.
5. **Pod 에 들어가는 값**(백엔드가 자동으로 넣는다. 사람이 입력하지 않는다): 기본 이미지 `ghcr.io/kosamigo/pair-vision:gpu`, 포트 8000, 환경 변수 `VISION_API_KEY`=`{{ RUNPOD_SECRET_vision_api_key }}`, `VISION_CALLBACK_SECRET`=`{{ RUNPOD_SECRET_vision_callback_secret }}`, `VISION_CALLBACK_URL`=`https://kosamigo.duckdns.org/internal/vision/events`. 시작 명령은 보내지 않는다(이미지 기본 `CMD`). 볼륨·`VISION_VOLUME` 도 보내지 않는다.


### 7-2. 시험 날 순서
1. 시험 **약 15분 전**까지(처음 쓰는 날은 30분 전) 관리자(ADMIN) 계정으로 사이트 콘솔에 로그인해 추론 서버 화면(`/console/vision-server`)으로 간다. 관리자 전용이다(매니저·감독관은 볼 수 없다). 서버 추론 회차를 만들면 "서버 켜기 요청"이 자동으로 쌓이고, 서버가 준비됨이 되면 회차 생성자에게 준비 메일과 앱 안 알림이 간다. **준비되지 않으면 서버 추론 회차의 응시자는 동의·입장·시작에서 503 `VISION_SERVER_NOT_READY` 로 막힌다**(이미 시작한 응시자의 재입장은 막지 않는다).
2. 상태가 **꺼짐**인지 보고 **켜기**를 누른다. 상태가 **켜는 중**으로 바뀐다. **약 3분**이면 준비됨이 뜬다(2026-12-01 실측: 이미지 약 4.6GB 받기 + 모델 GPU 적재). 설치 단계가 없어 시험 전날 미리 켜 둘 필요는 없지만, **처음 쓰는 날은 전날 한 번 켜서 끝까지 확인하고 끈다.** 서버에 따라 이미지 받는 속도가 달라 더 걸릴 수 있다.
3. **준비됨 확인**: 상태가 준비됨이고 GPU 이름이 보인다. 준비됨 = `/readyz` 의 `modelsLoaded`·`gpu` 가 true 이고 Pod 가 백엔드에 주소 등록까지 끝낸 상태다. 안 되면 §7-3.
4. 시험을 진행한다. 화면에서 켜진 시간·지금까지 요금·시험 중 응시자 수를 볼 수 있다(§2 감시는 그대로).
5. 시험이 끝나면(응시자 0명 확인, §3 의 콜백 큐 확인) **끄기**를 누른다. **응시자가 있으면 경고**가 뜨고 서버는 409 `ACTIVE_PARTICIPANTS` 로 거절한다. 그래도 꼭 꺼야 하면 강제로 끈다(`force`) — 진행 중인 응시자의 AI 감독이 중단되고 감독 중단으로 기록되므로 시험이 끝났을 때만 쓴다. 끄기는 Pod 를 **Terminate**(완전히 삭제, 끈 동안 비용 0)한다. 상태가 꺼짐이 될 때까지 본다.
6. **자동 끄기**: 응시자 0명인 상태가 **1시간** 이어지면 백엔드가 알아서 끈다(화면에 자동 끄기 예정 시각 표시). 켜 놓고 시험을 안 열어도 1시간 뒤에 꺼진다. 시험 일정에 맞춰 사람 없이 켜지지는 않는다(자동 켜기는 하지 않는다).
7. 회차 간격이 짧으면(1시간 안) 끄지 않아도 된다. 응시자가 있으면 자동으로 꺼지지 않는다.
- 같은 날 연속 시험이면 끄지 않고 자동 끄기에 맡겨도 된다. 끄고 다시 켜면 새 Pod 라 주소가 바뀌지만 자동 등록으로 해결된다.

### 7-3. 문제가 생겼을 때 확인할 것
| 증상 | 확인 |
|---|---|
| 켜기 눌렀는데 오류 | 콘솔의 오류 이유. 백엔드 로그에서 RunPod API 응답(키가 틀리면 401/403). `PAIR_VISION_RUNPOD_API_KEY` 가 시크릿에 있는지. `PAIR_VISION_RUNPOD_GLOBAL_VOLUME_ID` 줄이 남아 있는데 그 볼륨을 지웠다면 Pod 생성이 실패한다 |
| `모든 GPU 종류로 Pod 를 만들지 못했습니다 ... no instances available` | 그 시각 GPU 재고 없음. 잠시 뒤 다시 켜거나 `PAIR_VISION_RUNPOD_GPU_IDS` 에 후보를 늘리고 재배포한다. 볼륨을 붙이면 재고가 더 좁아진다 |
| 계속 켜는 중 + RunPod 알림 `IMAGE_AUTH_ERROR`/`unauthorized` | `APP_SECRET_YML` 에 `REGISTRY_AUTH_ID` 줄이 남아 있지 않은지, GHCR 패키지가 Public 인지(7-1 의 2번) |
| 계속 켜는 중 (Pod 로그가 `Downloading` 만 반복) | 이미지를 받는 중. 서버마다 속도가 다르다(느린 서버는 10분 가까이 걸린 적이 있다). 8~10분 넘게 진행이 안 오르면 끄고(Pods 가 비었는지 확인) 다시 켠다(다른 서버를 배정받는다). 앱은 10분이 지나면 오류만 표시하고 Pod 는 끄지 않는다 |
| Pod 는 떴는데 계속 켜는 중 | Pod 로그의 `모델 적재 완료 (... gpu=...)`. `gpu=False` 면 ONNX Runtime 이 CPU 로 돈다는 뜻이라 앱이 준비됨으로 보지 않는다. `libcublasLt.so.13` 같은 오류는 `onnxruntime-gpu` 가 CUDA 13 판으로 깔린 것(`Dockerfile.gpu` 에서 `==1.22.0` 으로 고정, CUDA 라이브러리 경로를 ldconfig 에 등록해 해결, 2026-12-01). 이미지를 고치면 main push → 빌드 성공 → 다시 켠다 |
| 준비됨이 안 됨(`gpu=True` 인데) | 로그의 `백엔드에 주소 등록 완료` 가 없고 `주소 등록 거절 status=404` 면 `PAIR_VISION_INFERENCE_REGISTRATION` 이 꺼진 것(§6-7), 서명 오류(403)면 `vision_callback_secret` 과 백엔드 `PAIR_VISION_EVENT_HMAC_SECRET` 이 다른 것 |
| 끄기가 409 | 시험 중 응시자가 있다. 0명이 되길 기다리거나, 시험이 끝났으면 강제 끄기 |
| 끄기 눌렀는데 Pod 가 남음 | RunPod 콘솔 Pods 에서 직접 Terminate(비용 방지). 백엔드가 못 지운 경우 상태가 오류로 남을 수 있다 |
| 콘솔 상태와 RunPod 가 다름 | 백엔드 재시작 직후 등. RunPod 콘솔이 진실이다. 남은 Pod 가 있으면 지운다 |
- 비용 점검: 시험이 없는 날 RunPod 콘솔에 Pod 가 살아 있으면 안 된다. 자동 끄기가 최후 안전장치이며, 시험 뒤 Pods 목록이 비어 있는지 한 번 본다.

### 7-4. 기존 방식(§6-4~6-7)과의 관계
- 노트북(§6-4~6-6)과 RunPod 템플릿 방식(§6-7)은 **로컬 백엔드·터널로 시험할 때와 직접 기동할 때**를 위해 그대로 남긴다. 콘솔 버튼은 **배포 백엔드(`kosamigo.duckdns.org`)용**이다.
- 두 방식을 같은 시간에 쓰지 않는다(Pod 를 직접 만든 채 콘솔로 또 켜면 GPU 두 대가 과금되고 주소 등록이 서로 덮는다). 직접 만든 Pod 는 쓰고 나서 지운다.
- 달라지는 점: 노트북·템플릿은 코드·가중치를 매번 받아 설치(수 분~수십 분)했고 사람이 값을 입력했다. 콘솔 방식은 값 입력 없이 켜고, 설치는 이미지를 빌드할 때 이미 끝나 있어 켜면 이미지를 받아 서버만 띄운다.
- 확인됨(2026-12-01): 켜기 → 준비됨 약 3분(`gpu=True`, 주소 자동 등록 `200 OK`), 끄기 → Pod 삭제, 볼륨 없이 동작.
- 아직 미확인: (1) 두 번째 켜기 시간(같은 RunPod 서버가 걸리면 이미지가 캐시돼 더 빠를 수 있다), (2) 1시간 유휴 자동 끄기, (3) 이 이미지로 하는 20명·20분 부하 시험(이전 합격 시험은 설치형 구성이었다).
