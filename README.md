<div align="center">

# 👁️ pAIr-vision

**pAIr 온라인 시험의 카메라 감독용 GPU 추론 서버**

웹캠·휴대폰 사진을 AI로 분석하고, 이상 상태가 이어지면 백엔드에 알립니다.
모델은 의심 구간을 고를 뿐, 확정과 기각은 **사람**이 합니다.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime_GPU-005CED?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![RunPod](https://img.shields.io/badge/RunPod-673AB7)

</div>

---

## ✨ 한눈에 보기

| | |
| --- | --- |
| 🎯 **하는 일** | 응시자·채널마다 최신 사진 1장을 분석 → 규칙에 걸리면 서명된 콜백으로 백엔드에 알림 |
| 📷 **웹캠** | 얼굴 없음 · 여러 명 · 고개 돌림 · 고개 숙임 · 몸 이동 · 몸 돌림 |
| 📱 **휴대폰** | 손이 키보드·마우스 밖 · 노트 · 태블릿 · 스마트워치 |
| ☁️ **동작 위치** | RunPod GPU Pod (관리자가 콘솔 버튼으로 켜고 끔) |
| 🔒 **지키는 것** | S3·DB 접근 없음 · 사진 디스크 저장 없음 · 사진·키·서명 로그 없음 |

## 🔄 동작 흐름

```mermaid
sequenceDiagram
  participant P as 응시자 PC·휴대폰
  participant B as 백엔드 pAIr-back
  participant V as pAIr-vision (GPU)
  P->>B: JPEG 초당 1장
  B->>V: 최신 한 장만 전달 (밀리면 버림)
  V->>V: 묶음 추론 → 규칙 판정
  V->>B: 이벤트 콜백 (HMAC 서명)
  V->>B: Pod 주소 자동 등록 (60초마다)
```

- 응시자 PC는 분석하지 않고 **사진만** 보냅니다. (결과 조작, 느린 PC 문제 방지)
- 큐 길이 1 → 처리가 밀리면 오래된 사진은 버리고 최신 한 장만 봅니다.
- 추론 서버가 멈춰도 시험은 계속되고, 그 구간은 `SUPERVISION_PAUSED`로 기록됩니다.

## 🧠 사용 모델

| 모델 | 용도 |
| --- | --- |
| D-FINE-s COCO | 키보드 · 마우스 · 노트 |
| D-FINE-s Objects365 | 태블릿 · 스마트워치 · 다른 휴대폰 |
| RTMW (YOLOX-tiny + RTMW-dw-l-m) | 손 · 얼굴 랜드마크 · 몸 |

## 📊 측정 결과

| 측정 | 결과 |
| --- | --- |
| 20명 용량 (RTX A4500 1장, 20분) | 버린 사진 **0 / 47,994장**, 경고 지연 p95 **0.10초**, GPU 평균 17% |
| 묶음 추론 | 1장 27ms → 16장 묶음 **4.4ms/장** |
| 모델 교체 (CPU) | OWLv2 6,131ms → D-FINE 296ms (**약 20배 가벼움**) |
| 얼굴 검출 (웹캠 10장) | RTMW 10/10 · MediaPipe 8/10 |
| Pod 켜기 | 켜기부터 준비됨까지 약 3분 |

> ⚠️ 합성 사진·Pod 내부 부하로 쟀습니다. 실제 응시자 대규모 시험은 아직 재지 않았습니다.
> 자세한 근거: [기술검증_및_개선/상혁.md](https://github.com/KosAmigo/pAIr-docs/blob/main/기술검증_및_개선/상혁.md)

## 🚀 빠른 시작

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

## 🔌 인터페이스

| 구분 | 내용 |
| --- | --- |
| `WS /v1/stream` | 바이너리 프레임(채널, seq, JPEG), 텍스트 `state` · `check` · `error` |
| REST | `POST /v1/sessions/{key}/start·mode·end`, `GET /healthz` · `/readyz` · `/metrics` |
| 이벤트 콜백 | `VISION_CALLBACK_URL`로 HMAC-SHA256 서명 POST, 실패 시 재시도 |
| 주소 자동 등록 | 모델 적재 뒤 백엔드 `/internal/vision/register`에 60초마다 알림 |

## ⚙️ 주요 환경 변수

비밀은 환경 변수 또는 RunPod Secrets로만 넣습니다.

| 이름 | 기본 | 설명 |
| --- | --- | --- |
| `VISION_API_KEY` | (필수) | 백엔드 Bearer 키 |
| `VISION_CALLBACK_URL` / `VISION_CALLBACK_SECRET` | 없음 | 콜백 주소 / 서명 비밀(16자 이상) |
| `VISION_DETECTOR` | `fake` | `fake` 또는 `real` |
| `VISION_BATCH` | `0` (이미지는 `1`) | 묶음 추론 |
| `VISION_MAX_SESSIONS` | `40` | 동시 세션 상한 |
| `VISION_RULES_PATH` | `configs/rules.default.yaml` | 규칙 파일 |

## 📁 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `src/pair_vision/` | 서버 본체 (`api` `session` `pipeline` `models` `rules` ...) |
| `configs/` | 규칙 파일, 모델 lock(`models.lock`) |
| `tools/` | 재생기, RunPod 스크립트, GPU 시험, 정확도 측정(`eval`) |
| `tests/` | 단위·통합 시험 |
| `Dockerfile`, `Dockerfile.gpu` | CPU 이미지 / RunPod GPU 이미지 (`main` push 시 자동 빌드) |

## 🔗 함께 보기

| | |
| --- | --- |
| 🖥️ 백엔드 | [pAIr-back](https://github.com/KosAmigo/pAIr-back) |
| 🎨 프런트 | [pAIr-front](https://github.com/KosAmigo/pAIr-front) |
| 📚 문서 | [pAIr-docs](https://github.com/KosAmigo/pAIr-docs) |
| 🛠️ 배포·운영 | [실행과_운영.md](https://github.com/KosAmigo/pAIr-docs/blob/main/실행과_운영.md) |
| 🎥 카메라 감독 설명 | [AI_기능.md 4절](https://github.com/KosAmigo/pAIr-docs/blob/main/AI_기능.md#4-카메라-감독-추론) |

> 호출 규격과 감지 규칙은 백엔드(`pAIr-back` `domain/exam`)와 함께 바꿉니다.
