"""UPNA Head Pose Database(웹캠 영상 + 센서 정답 각도)로 고개 각도 정확도와 임계값을 잰다. 비상업 연구용 데이터라 사진은 git 에 올리지 않는다.

  # 1) 영상 -> 초당 1장 사진 + 라벨 CSV + 정답 각도 CSV
  uv run python -m tools.eval.upna extract --src C:/dev/eval-photos/upna/Head_Pose_Database_UPNA --out C:/dev/eval-photos/upna/frames
  # 2) 모델 각도 오차와 보정 배율, 임계값 오탐·미탐
  uv run python -m tools.eval.upna angles --out C:/dev/eval-photos/upna/frames --augment original,contract

정답은 `*_groundtruth3D_zeroed.txt`(첫 프레임 회전 = 0, 열: Tx Ty Tz Roll Yaw Pitch). 우리 규칙도 '보정 자세 대비 차이'라 그대로 비교된다.
영상마다 subject 를 따로 둔다(영상 첫 구간이 그 영상의 기준 자세). 첫 3초에 3도 넘게 움직인 영상은 기준 사진을 만들지 않아 판정 불가로 빠진다.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pair_vision.models.base import WEBCAM
from pair_vision.rules.config import load_rules
from pair_vision.rules.webcam import build_baseline

from .labels import LabeledImage, read_labels

ROOT = Path(__file__).resolve().parents[2]
STEP = 30  # 30fps 영상에서 초당 1장
CALIB_FRAMES = (0, 30, 60)
STILL_DEG = 3.0  # 기준 구간에서 이 각도 넘게 움직인 영상은 기준을 못 만든다
BAND_DEG = 3.0  # 임계값 근처(±)는 정답 자체가 흔들려 지표에서 뺀다


@dataclass(frozen=True)
class Gt:
    yaw: float
    pitch: float


def _gt(path: Path) -> np.ndarray:
    return np.loadtxt(path)[:, 3:6]  # roll yaw pitch


def _labels(g: Gt, t, pitch_sign: float) -> frozenset[str] | None:
    """정답 각도 -> 라벨. 임계값 ±BAND_DEG 안이면 None(애매해서 뺀다)."""
    p = g.pitch * pitch_sign
    margins = (abs(abs(g.yaw) - t.yaw_deg), abs(p + t.pitch_up_deg), abs(p - t.pitch_down_deg))
    if min(margins) < BAND_DEG:
        return None
    out = set()
    if abs(g.yaw) > t.yaw_deg or p < -t.pitch_up_deg:
        out.add("head_turn")
    if p > t.pitch_down_deg:
        out.add("head_down")
    return frozenset(out)


def extract(src: Path, out: Path, rules: Path, pitch_sign: float) -> None:
    import cv2

    t = load_rules(rules).profile("default").webcam.thresholds
    out.mkdir(parents=True, exist_ok=True)
    rows, gts = [], []
    for mp4 in sorted(src.glob("User_*/*.mp4")):
        stem = mp4.stem
        gt = _gt(mp4.with_name(f"{stem}_groundtruth3D_zeroed.txt"))
        subject = stem.replace("user_", "u").replace("_video_", "v")
        still = all(np.abs(gt[i, 1:]).max() < STILL_DEG for i in range(CALIB_FRAMES[-1] + 1))
        cap = cv2.VideoCapture(str(mp4))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % STEP == 0 and idx < len(gt):
                rel = f"{subject}/f{idx:03d}.jpg"
                (out / subject).mkdir(exist_ok=True)
                cv2.imwrite(str(out / rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                g = Gt(yaw=float(gt[idx, 1]), pitch=float(gt[idx, 2]))
                gts.append([rel, subject, idx, g.yaw, g.pitch])
                if idx in CALIB_FRAMES:
                    if still:
                        rows.append([rel, WEBCAM, subject, "", "1"])
                else:
                    lab = _labels(g, t, pitch_sign)
                    if lab is not None:
                        rows.append([rel, WEBCAM, subject, ";".join(sorted(lab)), ""])
            idx += 1
        cap.release()
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("path", "channel", "subject", "labels", "calib"))
        w.writerows(rows)
    with (out / "gt.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("path", "subject", "frame", "yaw", "pitch"))
        w.writerows(gts)
    print(f"사진 {len(gts)}장, 라벨 행 {len(rows)}개 -> {out}")


def _percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q))


def _fit_scale(model: list[float], truth: list[float]) -> float:
    """truth ≈ k * model 의 원점 지나는 최소제곱 기울기. 현재 scale 에 곱하면 권장 scale."""
    m, t = np.asarray(model), np.asarray(truth)
    return float((m * t).sum() / (m * m).sum())


def angles(out: Path, rules: Path, models_dir: str, augment: str, no_verify: bool) -> dict:
    from .augment import plan
    from .run import _detect, _make_detector

    items = read_labels(out / "labels.csv")
    gt_rows = list(csv.DictReader((out / "gt.csv").open(encoding="utf-8")))
    cfg = load_rules(rules)
    profile = cfg.profile("default")
    detector = _make_detector("real", rules, models_dir, not no_verify)
    all_items = [LabeledImage(out / r["path"], WEBCAM, r["subject"], frozenset(), r["frame"] != "" and int(r["frame"]) in CALIB_FRAMES)
                 for r in gt_rows]
    result = {}
    for name, level in plan(augment):
        dets = _detect(all_items, detector, name, level)
        feats: dict[str, dict] = {}
        for r in gt_rows:
            det = dets.get(out / r["path"])
            if det is not None and det.webcam is not None and det.webcam.face_count == 1 and det.webcam.yaw is not None:
                feats.setdefault(r["subject"], {})[int(r["frame"])] = det.webcam
        dy, dp, gy, gp = [], [], [], []
        keys: list[tuple[str, int]] = []
        rows_by_subject: dict[str, list] = {}
        for r in gt_rows:
            rows_by_subject.setdefault(r["subject"], []).append(r)
        skipped = 0
        for subject, rs in rows_by_subject.items():
            by_frame = feats.get(subject, {})
            calib = [by_frame[i] for i in CALIB_FRAMES if i in by_frame]
            b = build_baseline(calib, min_samples=profile.webcam.calibration_min_samples) if calib else None
            if b is None:
                skipped += len(rs)
                continue
            for r in rs:
                f = by_frame.get(int(r["frame"]))
                if f is None or int(r["frame"]) in CALIB_FRAMES:
                    continue
                dy.append(f.yaw - b.yaw)
                dp.append(f.pitch - b.pitch)
                gy.append(float(r["yaw"]))
                gp.append(float(r["pitch"]))
                keys.append((subject, int(r["frame"])))
        # UPNA 와 우리 모델의 각도 부호 규칙이 다를 수 있다. 기울기가 음수면 정답 부호를 뒤집어 비교하고 그 사실을 남긴다.
        yaw_flip = -1.0 if _fit_scale(dy, gy) < 0 else 1.0
        pitch_flip = -1.0 if _fit_scale(dp, gp) < 0 else 1.0
        gy = [yaw_flip * v for v in gy]
        gp = [pitch_flip * v for v in gp]
        ey = [abs(a - b) for a, b in zip(dy, gy, strict=True)]
        ep = [abs(a - b) for a, b in zip(dp, gp, strict=True)]
        result[f"{name}:{level}"] = {
            "n": len(dy), "skipped_frames": skipped, "sign_flipped": {"yaw": yaw_flip < 0, "pitch": pitch_flip < 0},
            "yaw": {"mae": round(statistics.fmean(ey), 2), "p95": round(_percentile(ey, 95), 2), "fit_k": round(_fit_scale(dy, gy), 3)},
            "pitch": {"mae": round(statistics.fmean(ep), 2), "p95": round(_percentile(ep, 95), 2), "fit_k": round(_fit_scale(dp, gp), 3)},
            "_raw": {"d_yaw": dy, "d_pitch": dp, "gt_yaw": gy, "gt_pitch": gp, "keys": keys},
        }
    return result


def sweep(raw: dict, ranges: dict[str, list[float]]) -> dict:
    """임계값 후보별 오탐·미탐률. '정답이 임계값을 넘었다'를 정답 라벨로 본다(정답 각도 그 자체 기준)."""
    dy, dp = np.abs(raw["d_yaw"]), np.asarray(raw["d_pitch"])
    gy, gp = np.abs(raw["gt_yaw"]), np.asarray(raw["gt_pitch"])
    out = {}
    for key, cands in ranges.items():
        rows = []
        for th in cands:
            pred, truth = (dy > th, gy > th) if key == "yaw" else (dp > th, gp > th)
            tp, fn, fp = int((pred & truth).sum()), int((~pred & truth).sum()), int((pred & ~truth).sum())
            rows.append({"threshold": th, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                         "false_alarm": round(fp / int((~truth).sum()), 3) if (~truth).sum() else None})
        out[key] = rows
    return out


def _write_raw(base: Path, step: str, raw: dict) -> None:
    path = base.with_name(f"{base.stem}-{step.split(':')[0]}{base.suffix}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("subject", "frame", "gt_yaw", "gt_pitch", "d_yaw", "d_pitch"))
        for (subject, frame), a, b, c, d in zip(raw["keys"], raw["gt_yaw"], raw["gt_pitch"], raw["d_yaw"], raw["d_pitch"], strict=True):
            w.writerow((subject, frame, a, b, c, d))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rules_default = str(ROOT / "configs" / "rules.default.yaml")
    e = sub.add_parser("extract")
    e.add_argument("--src", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--rules", default=rules_default)
    e.add_argument("--pitch-sign", type=float, default=1.0, help="UPNA pitch 부호가 우리 pitch(아래가 +)와 반대면 -1")
    a = sub.add_parser("angles")
    a.add_argument("--out", required=True)
    a.add_argument("--rules", default=rules_default)
    a.add_argument("--models-dir", default=str(ROOT / "models"))
    a.add_argument("--augment", default="original,contract")
    a.add_argument("--no-verify", action="store_true")
    a.add_argument("--json")
    a.add_argument("--raw-csv", help="프레임별 모델·정답 각도 CSV(부호는 정답을 모델에 맞춰 뒤집은 뒤). 효과 이름이 파일명 뒤에 붙는다")
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        extract(Path(args.src), Path(args.out), Path(args.rules), args.pitch_sign)
        return 0
    res = angles(Path(args.out), Path(args.rules), args.models_dir, args.augment, args.no_verify)
    summary = {}
    for k, v in res.items():
        raw = v.pop("_raw")
        if args.raw_csv:
            _write_raw(Path(args.raw_csv), k, raw)
        v["sweep"] = sweep(raw, {"yaw": [10, 15, 20, 25, 30], "pitch": [8, 10, 15, 20, 25]})
        summary[k] = v
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
