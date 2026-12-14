"""최대 수용 인원 측정 노트북 만들기: 합격 시험 노트북(notebook_cells.py)의 설치·서버 실행 칸을 그대로 쓰고,
본 시험 칸만 '인원을 늘려 가며 단계별로 재는' 칸으로 바꾼다. 같은 zip(make_bundle.py 가 만든 bundle.json) 을 쓴다.

  python tools/gpu_test/make_sweep_notebook.py --bundle-dir C:/dev/pAIr/dist/vision-gpu-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_cells import cells as gpu_test_cells  # noqa: E402

# notebook_cells.cells() 순서: 0 제목 · 1~13 설정/받기/설치/예비 점검/서버 실행/짧은 부하 확인 · 14~17 본 시험·요약 · 18~19 종료
_SETUP = slice(1, 14)
_SHUTDOWN = slice(18, 20)

SWEEP_CODE = r'''
# 인원을 늘려 가며 같은 도구(load_test.py)로 단계마다 잰다. 기준: 버린 사진 <=1%, 지연 p95 <=3초, 끊김 초과 <=1%, 정합성 OK.
# 처음 불합격(또는 판정 무효)이 나오면 거기서 멈추고, 마지막 합격과 그 사이를 10명 단위로 한 번 더 좁힌다.
STEPS = [20, 40, 60, 80, 100, 120, 140]
STEP_S, STEP_WARMUP = 240, 30   # 단계마다 4분(앞 30초 제외). 합성 부하.
ROWS = {}


def run_step(n):
    r = load_test(n, STEP_S, STEP_WARMUP, WORK / f"sweep-{n}.json", progress=60)
    c, k, g = r["criteria"], r["counts"], r["gpu_util"]
    gap = max((v["over_ratio"] for v in c["gap_over"]["by_channel"].values()), default=0.0)
    ok = bool(r["passed"] and r["valid"])
    ROWS[n] = dict(n=n, 보낸=k["received"], 처리=k["processed"], 버림=k["dropped"], 버림률=c["drop"]["value"],
                   p95=c["latency_p95"]["value"], 끊김초과=gap, gpu_avg=g["avg"], gpu_max=g["max"], load1=r["load1_avg"],
                   valid=r["valid"], ok=ok)
    print(f"\n>>> {n}명: {'합격' if ok else '불합격/무효'} | 버림률 {c['drop']['value']:.2%} p95 {c['latency_p95']['value']}초 "
          f"GPU {g['avg']}%/{g['max']}% load1 {r['load1_avg']}\n", flush=True)
    return ok


last_ok, first_bad = None, None
for n in STEPS:
    if run_step(n):
        last_ok = n
    else:
        first_bad = n
        break
if last_ok and first_bad and first_bad - last_ok > 10:
    for n in range(last_ok + 10, first_bad, 10):
        if run_step(n):
            last_ok = n
        else:
            break

print("\n| 인원 | 보낸 사진 | 버린 사진(비율) | 경고 p95(초) | 끊김 초과 | GPU 평균/최대 | load1 | 판정 |\n|---|---|---|---|---|---|---|---|")
for n in sorted(ROWS):
    x = ROWS[n]
    p = "-" if x["p95"] is None else round(x["p95"], 2)
    print(f"| {n} | {x['보낸']} | {x['버림']} ({x['버림률']:.2%}) | {p} | {x['끊김초과']:.2%} | {x['gpu_avg']}% / {x['gpu_max']}% | "
          f"{x['load1']} | {'합격' if x['ok'] else '불합격' if x['valid'] else '무효'} |")
print(f"\n기준을 지키는 최대 인원: {last_ok}명 (GPU {GPU_NAME or '없음'}, 단계당 {STEP_S}초, 합성 사진·Pod 내부 부하)")
(WORK / "sweep-summary.json").write_text(json.dumps(ROWS, ensure_ascii=False, indent=1, default=str))
'''


def cells(bundle: dict) -> list[tuple[str, str]]:
    base = gpu_test_cells(bundle)
    setup = [(k, s.replace('"VISION_MAX_SESSIONS": "100"', '"VISION_MAX_SESSIONS": "400"')) for k, s in base[_SETUP]]
    head = ("markdown", "# pAIr 추론 서버 최대 수용 인원 측정 (GPU 1장)\n\n**Run All 한 번**. 인원을 20→40→60…으로 늘리며 단계마다 4분씩 재고 "
                        "처음 기준을 못 지키는 곳에서 멈춥니다(약 설치 15분 + 단계 N x 5분). 끝나면 **마지막 표와 '최대 인원' 줄을 복사해 보내고 Pod 를 Stop/Terminate** 하세요(켜 두면 과금).\n")
    return [head, *setup, ("markdown", "## 7. 인원 늘리기 측정"), ("code", SWEEP_CODE), *base[_SHUTDOWN]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", required=True)
    args = ap.parse_args()
    d = Path(args.bundle_dir)
    bundle = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    nb = {
        "cells": [
            {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if kind == "code" else {})}
            for i, (kind, src) in enumerate(cells(bundle))
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = d / "pair_vision_capacity_sweep.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
