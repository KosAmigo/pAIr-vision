"""정답 라벨 사진으로 모델+규칙 판정의 정확도를 잰다(1단계), 효과를 입혀 강건성도 잰다(2단계).

  # 라벨 틀 만들기(사진 바로 위 폴더 이름이 subject). 만든 CSV 의 labels·calib 열을 사람이 채운다
  uv run python -m tools.eval.run template --images C:/dev/eval-photos/webcam --channel webcam --out C:/dev/eval-photos/webcam.csv

  # 1단계(원본) + 2단계(효과 전부). 실제 모델은 `uv sync --extra real --extra eval` 뒤
  uv run python -m tools.eval.run eval --labels C:/dev/eval-photos/webcam.csv --augment original,contract --report out.md --json out.json
  uv run python -m tools.eval.run eval --labels <csv> --augment all --detector real

사진은 git 에 올리지 않는다. 판정은 서버 규칙과 같은 함수를 프레임 단위로 쓴다(지속 시간 규칙은 3단계에서 따로 잰다).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections.abc import Sequence
from pathlib import Path

from pair_vision.models.base import Detection, Detector, Frame
from pair_vision.rules.config import Profile, load_rules

from .augment import apply, plan
from .labels import LabeledImage, read_labels, write_template
from .metrics import score
from .predict import predict_labels

ROOT = Path(__file__).resolve().parents[2]
BATCH = 8


def _seed(item: LabeledImage, name: str, level: object) -> int:
    """PC 가 달라도 같은 효과가 나오게 파일 이름·사람으로만 만든다(절대 경로는 쓰지 않는다)."""
    return zlib.crc32(f"{item.subject}|{item.path.name}|{name}|{level}".encode())


def _frame_key(index: int, item: LabeledImage, name: str, level: object) -> str:
    """사진마다 고유 key: 주기 실행 모델(D-FINE·포즈)도 매 사진 돈다."""
    return f"eval-{index}-{name}-{level}"


def _detect(items: Sequence[LabeledImage], detector: Detector, name: str, level: object) -> dict[Path, Detection]:
    """실제 감지기는 읽지 못한 사진을 결과에서 빼고 돌려주므로 key 로 맞춘다. 빠진 사진은 판정 불가가 된다."""
    dets: dict[Path, Detection] = {}
    for start in range(0, len(items), BATCH):
        chunk = items[start:start + BATCH]
        by_key = {_frame_key(start + i, item, name, level): item for i, item in enumerate(chunk)}
        frames = [
            Frame(key=key, channel=item.channel, seq=start + i, recv_ms=0,
                  jpeg=apply(item.path.read_bytes(), name, level, seed=_seed(item, name, level)))
            for i, (key, item) in enumerate(by_key.items())
        ]
        try:
            results = detector.run(frames)
        except RuntimeError as exc:  # 실제 감지기는 묶음 전체가 실패하면 이것을 던진다. 그 사진들만 판정 불가로 두고 계속 잰다
            print(f"경고: {name} {level} 사진 {len(frames)}장 분석 실패: {exc}", file=sys.stderr)
            results = []
        for det in results:
            if det.key in by_key:
                dets[by_key[det.key].path] = det
        for key in by_key:
            detector.forget(key)  # 사진마다 쌓이는 세션별 상태를 비운다
    return dets


def evaluate(items: Sequence[LabeledImage], detector: Detector, profile: Profile, steps: Sequence[tuple[str, object]]) -> dict:
    rows = []
    for name, level in steps:
        t0 = time.perf_counter()
        dets = _detect(items, detector, name, level)
        pred, unjudged = predict_labels(items, dets, profile)
        rows.append({"augment": name, "level": level, "seconds": round(time.perf_counter() - t0, 2),
                     "channels": score(items, pred, skip=unjudged)})
    return {"detector": detector.name, "images": len(items), "rows": rows}


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def render_markdown(report: dict) -> str:
    lines = [f"# 정확도 측정 (모델 {report['detector']}, 사진 {report['images']}장)", ""]
    channels = sorted({ch for r in report["rows"] for ch in r["channels"]})
    for ch in channels:
        stats = [r["channels"][ch] for r in report["rows"] if ch in r["channels"]]
        # 어느 행에서든 정답에 있거나 잘못 잡힌 라벨은 열로 둔다(효과를 입혀야만 오탐이 나는 라벨도 보이게)
        labels = [lb for lb in stats[0]["labels"] if any(s["labels"][lb]["support"] or s["labels"][lb]["fp"] for s in stats)]
        lines += [f"## {ch} (재현율 / 정밀도, 정상 사진 오탐률)", "",
                  "| " + " | ".join(["효과", "강도", *labels, "오탐률", "판정 불가"]) + " |",
                  "|" + "---|" * (len(labels) + 4)]
        for r in report["rows"]:
            s = r["channels"].get(ch)
            if s is None:
                continue
            cells = [f"{_fmt(s['labels'][lb]['recall'])} / {_fmt(s['labels'][lb]['precision'])}" for lb in labels]
            level = "" if r["level"] is None else r["level"]
            row = [r["augment"], str(level), *cells, _fmt(s["false_alarm_rate"]), str(s["unjudged_frames"])]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("- 판정 불가: 모델이 결과를 내지 못했거나, 웹캠은 그 사람의 보정 사진이 없거나 부족한 사진. 지표에서 뺍니다.")
    lines.append("- `-` 는 정답에 그 라벨이 없거나 판정이 한 번도 없어 계산할 수 없는 값입니다.")
    lines.append("- 시선(`gaze_away`)은 RTMW 백엔드가 값을 내지 않아 판정되지 않습니다(서버도 기본 꺼짐).")
    return "\n".join(lines) + "\n"


def _make_detector(kind: str, rules_path: Path, models_dir: str, verify: bool) -> Detector:
    from pair_vision.models.fake import create_detector

    cfg = load_rules(rules_path)
    lock = str(ROOT / "configs" / "models.lock")
    detector = create_detector(kind, "normal", models_dir=models_dir, model_rules=cfg.models, lock_path=lock, verify=verify)
    if hasattr(detector, "load"):
        detector.load()
    return detector


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template", help="사진 폴더로 라벨이 빈 CSV 만들기")
    t.add_argument("--images", required=True)
    t.add_argument("--channel", choices=("webcam", "phone"), required=True)
    t.add_argument("--out", required=True)
    e = sub.add_parser("eval", help="정확도·강건성 측정")
    e.add_argument("--labels", required=True)
    e.add_argument("--augment", default="original", help="original,contract,downscale,jpeg,blur,brightness,noise,occlusion 또는 all")
    e.add_argument("--detector", choices=("real", "fake"), default="real")
    e.add_argument("--rules", default=str(ROOT / "configs" / "rules.default.yaml"))
    e.add_argument("--profile", default="default")
    e.add_argument("--models-dir", default=str(ROOT / "models"))
    e.add_argument("--no-verify", action="store_true", help="모델 파일 해시 검사를 건너뛴다")
    e.add_argument("--report", help="마크다운 보고서 경로")
    e.add_argument("--json", help="JSON 결과 경로")
    args = ap.parse_args(argv)

    if args.cmd == "template":
        n = write_template(args.images, args.out, args.channel)
        print(f"{n}장 -> {args.out} (labels·calib 열을 채우세요)")
        return 0
    items = read_labels(args.labels)
    missing = [str(i.path) for i in items if not i.path.exists()]
    if missing:
        print(f"사진 파일이 없습니다: {missing[:5]}{' 외' if len(missing) > 5 else ''}", file=sys.stderr)
        return 2
    profile = load_rules(args.rules).profile(args.profile)
    if profile is None:
        print(f"규칙 파일에 프로필이 없습니다: {args.profile}", file=sys.stderr)
        return 2
    detector = _make_detector(args.detector, Path(args.rules), args.models_dir, not args.no_verify)
    report = evaluate(items, detector, profile, plan(args.augment))
    md = render_markdown(report)
    print(md)
    if args.report:
        Path(args.report).write_text(md, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
