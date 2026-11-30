"""백엔드 연결 시험 노트북의 칸들. GPU 합격 시험과 같은 zip 을 쓰고(받기·검증·설치 칸은 notebook_cells 에서 가져온다),
서버를 Pod 밖(RunPod HTTP 프록시)에서 부를 수 있게 띄워 둔다. 키·콜백 비밀은 노트북에 넣지 않고 실행할 때 입력받는다.

  python tools/gpu_test/make_bundle.py --out C:/dev/pAIr/dist/vision-gpu-test --notebook-only --kind connect
"""

from __future__ import annotations

from notebook_cells import cells as gpu_test_cells

# notebook_cells.cells() 순서: 0 제목, 1 '1. 설정' 제목, 2 설정 값, 3 공통 준비, 4·5 zip 받기, 6·7 설치
_REUSED = slice(3, 8)


def cells(bundle: dict) -> list[tuple[str, str]]:
    b = bundle
    return [
        ("markdown", f"""
# pAIr 추론 서버 - 백엔드 연결 시험 (RunPod)

**목적:** 이 PC 의 백엔드가 RunPod 의 추론 서버를 실제로 부를 수 있는지 확인합니다. RunPod 프록시를 거쳐 `/readyz`·WebSocket(`/v1/stream`)이 되는지, 서버가 보낸 서명 콜백이 백엔드에 닿는지 봅니다.

- **Pod 만들 때:** GPU 1장, RunPod PyTorch 템플릿, 컨테이너 디스크 30GB 이상, **HTTP 포트에 8000 추가**(Expose HTTP Ports).
- 1번 칸에 구글 드라이브 링크를 넣고 **Run All** 을 누르세요. 4번 칸에서 **API 키, 콜백 주소, 콜백 비밀** 세 가지를 물어봅니다. 값은 화면이나 파일에 남지 않습니다.
- 서버는 이 노트북 커널이 살아 있는 동안 계속 켜져 있습니다. 시험이 끝나면 7번 칸의 `STOP` 을 True 로 바꿔 실행하고 **Pod 를 Stop/Terminate** 하세요(켜 두면 과금).
- 묶음 번호: `{b['code_version']}` · 규칙 `{b['rules_version']}` · zip {b['bytes']:,} 바이트 · sha256 `{b['sha256'][:16]}…` (GPU 합격 시험과 같은 파일)
"""),
        ("markdown", "## 1. 설정 (여기만 고칩니다)"),
        ("code", f"""
# 구글 드라이브 공유 링크('링크가 있는 모든 사용자'). 압축 파일을 JupyterLab 에 직접 올렸다면 비워 둬도 됩니다.
DRIVE_URL = ""

# --- 아래는 고치지 않습니다(압축 파일과 짝) ---
STUDENTS, DURATION_S, WARMUP_S = 0, 0, 0   # 공통 칸이 쓰는 이름(연결 시험에서는 부하를 돌리지 않음)
BUNDLE_NAME = "pair-vision-gpu-test.zip"
BUNDLE_BYTES = {b['bytes']}
BUNDLE_SHA256 = "{b['sha256']}"
CODE_VERSION = "{b['code_version']}"
"""),
        *gpu_test_cells(bundle)[_REUSED],
        ("markdown", "## 4. 키·콜백 정보 입력\n백엔드 `application-secret.yml` 의 `PAIR_VISION_INFERENCE_KEY` 와 `PAIR_VISION_EVENT_HMAC_SECRET` 값, 그리고 백엔드 터널 주소를 넣습니다."),
        ("code", r'''
import getpass

API_KEY = getpass.getpass("API 키 (백엔드 PAIR_VISION_INFERENCE_KEY): ").strip()
CB_SECRET = getpass.getpass("콜백 비밀 (백엔드 PAIR_VISION_EVENT_HMAC_SECRET): ").strip()
CB_BASE = input("백엔드 터널 주소 (예: https://xxxx.trycloudflare.com): ").strip().rstrip("/")
if len(API_KEY) < 16 or len(CB_SECRET) < 16:
    fail("키·비밀이 너무 짧습니다(16자 이상). 백엔드 application-secret.yml 의 값을 그대로 붙여 넣으세요.")
if not CB_BASE.startswith("https://"):
    fail("터널 주소는 https:// 로 시작해야 합니다.")
CALLBACK_URL = CB_BASE + "/internal/vision/events"
print("입력 확인 | 콜백 주소:", CALLBACK_URL, "| 키·비밀은 출력하지 않습니다")
'''),
        ("markdown", "## 5. 서버 실행 (Pod 밖에서 8000 포트로 접속 가능)"),
        ("code", r'''
stop_all()
base_env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
CPUS_PREP = str(max(2, min(8, CPUS)))
SERVER_ENV = {
    "VISION_API_KEY": API_KEY, "VISION_DETECTOR": "real", "VISION_MODELS_DIR": str(ROOT / "models"), "VISION_VERIFY_MODELS": "1",
    "VISION_BATCH": "1", "VISION_WORKERS": "1", "VISION_MAX_SESSIONS": "40", "VISION_PREP_THREADS": CPUS_PREP,
    "VISION_HOST": "0.0.0.0", "VISION_PORT": "8000",
    "VISION_CALLBACK_URL": CALLBACK_URL, "VISION_CALLBACK_SECRET": CB_SECRET, "VISION_CALLBACK_KEY_ID": "k1",
}
server = subprocess.Popen([VENV_PY, "-m", "pair_vision"], cwd=ROOT, env={**base_env, **SERVER_ENV}, stdout=open(LOG, "w"),
                          stderr=subprocess.STDOUT, start_new_session=True)
PROCS.append(server)


def readyz():
    req = ur.Request("http://127.0.0.1:8000/readyz", headers={"Authorization": f"Bearer {API_KEY}"})
    return json.load(ur.urlopen(req, timeout=5))


READY, t0 = None, time.time()
while time.time() - t0 < 900:
    time.sleep(3)
    if server.poll() is not None:
        break
    try:
        READY = readyz()
        if READY.get("modelsLoaded"):
            break
    except Exception:
        continue
if not READY or not READY.get("modelsLoaded"):
    print("".join(LOG.read_text(errors="replace").splitlines(keepends=True)[-25:]))
    fail("서버가 준비되지 않았습니다. 위 로그를 보내 주세요.")
print(f"서버 준비({time.time() - t0:.0f}초):", {k: READY[k] for k in ("modelsLoaded", "gpu", "rulesVersion", "maxSessions")})
if not READY["gpu"] and not ALLOW_CPU:
    fail("/readyz 가 gpu:false 입니다. 서버 로그의 '모델 적재 완료' 줄을 보내 주세요.")
POD_ID = os.environ.get("RUNPOD_POD_ID", "")
PROXY = f"https://{POD_ID}-8000.proxy.runpod.net" if POD_ID else "(RUNPOD_POD_ID 없음 - RunPod 화면의 Connect > HTTP 8000 주소)"
print("\n" + "=" * 70)
print("백엔드 PAIR_VISION_INFERENCE_URL 에 넣을 주소:", PROXY)
print("=" * 70)
'''),
        ("markdown", "## 6. 상태 보기 (여러 번 실행해도 됩니다)\n백엔드를 켠 뒤 이 칸을 실행하면 세션 수, 처리한 사진, 콜백 결과가 나옵니다. 콜백 거절·실패 로그도 함께 보여 줍니다."),
        ("code", r'''
print("readyz:", readyz())
req = ur.Request("http://127.0.0.1:8000/metrics", headers={"Authorization": f"Bearer {API_KEY}"})
keep = ("pair_vision_sessions", "pair_vision_frames_", "pair_vision_events_total", "pair_vision_callback")
for line in ur.urlopen(req, timeout=5).read().decode().splitlines():
    if line.startswith(keep):
        print(line)
print("\n서버 로그(콜백·세션 관련 마지막 줄):")
print("\n".join([l for l in LOG.read_text(errors="replace").splitlines() if any(w in l for w in ("콜백", "session", "세션", "ERROR"))][-20:]))
'''),
        ("markdown", "## 7. 서버 종료\nRun All 로는 끄지 않습니다. 끝낼 때 아래 `STOP` 을 `True` 로 바꿔 이 칸만 실행하고, **RunPod 화면에서 Pod 를 Stop/Terminate** 하세요."),
        ("code", r'''
STOP = False   # 끝낼 때만 True 로 바꿔 이 칸을 실행
if STOP:
    stop_all()
    print("서버 종료")
else:
    print("서버는 켜져 있습니다. 끝낼 때 STOP = True 로 바꿔 이 칸만 다시 실행하세요.")
'''),
    ]
