"""정확도 측정 도구(tools/eval) 시험: 라벨 읽기, 판정, 지표, 효과 처리, 실행. 실제 모델 없이 돈다."""

import io
import json
from pathlib import Path

import pytest

from pair_vision.models.base import (
    Box,
    Detection,
    Detector,
    FaceDet,
    HandDet,
    ObjectDet,
    Shoulders,
    WebcamFeatures,
)
from tools.eval.labels import LabeledImage, read_labels, write_template
from tools.eval.metrics import score
from tools.eval.predict import predict_labels

PIL = pytest.importorskip("PIL")
from PIL import Image

from tools.eval.augment import AUGMENTS, apply, plan
from tools.eval.run import evaluate, render_markdown

SH = Shoulders(0.5, 0.7, 0.4)
FACE = (FaceDet(0.42, 0.25, 0.58, 0.5),)


def front(**over) -> WebcamFeatures:
    d = {"face_count": 1, "yaw": 0.0, "pitch": 0.0, "gaze_x": 0.0, "gaze_y": 0.0, "blink": 0.0, "shoulders": SH, "faces": FACE}
    d.update(over)
    return WebcamFeatures(**d)


def img(path: str, channel: str = "webcam", labels: tuple[str, ...] = (), subject: str = "a", calib: bool = False):
    return LabeledImage(Path(path), channel, subject, frozenset(labels), calib)


# --- 라벨 ---

def test_read_labels_resolves_paths_and_validates(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text(
        "path,channel,subject,labels,calib\n"
        "w/1.jpg,webcam,kim,,1\n"
        "w/2.jpg,webcam,kim,head_turn;torso_turn,\n"
        "p/1.jpg,phone,kim,hands_out,\n",
        encoding="utf-8",
    )
    items = read_labels(csv)
    assert [i.path for i in items] == [tmp_path / "w/1.jpg", tmp_path / "w/2.jpg", tmp_path / "p/1.jpg"]
    assert items[0].calib and items[1].labels == {"head_turn", "torso_turn"} and items[2].channel == "phone"
    bad = tmp_path / "bad.csv"
    bad.write_text("path,channel,subject,labels,calib\nx.jpg,webcam,kim,cat,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cat"):
        read_labels(bad)
    bad.write_text("path,channel,subject,labels,calib\nx.jpg,phone,kim,head_turn,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="head_turn"):  # 채널에 맞지 않는 라벨
        read_labels(bad)


def test_duplicate_path_is_rejected(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("path,channel,subject,labels,calib\na.jpg,webcam,kim,,\na.jpg,webcam,kim,head_turn,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="a.jpg"):
        read_labels(csv)


def test_write_template_lists_images_with_empty_labels(tmp_path):
    (tmp_path / "kim").mkdir()
    for name in ("b.jpg", "a.png", "note.txt"):
        (tmp_path / "kim" / name).write_bytes(b"x")
    out = tmp_path / "labels.csv"
    assert write_template(tmp_path, out, "webcam") == 2
    items = read_labels(out)
    assert [(i.path.name, i.subject, i.labels) for i in items] == [("a.png", "kim", frozenset()), ("b.jpg", "kim", frozenset())]


# --- 판정 ---

def test_webcam_prediction_uses_subject_baseline():
    calib = [img("c1", calib=True), img("c2", calib=True), img("c3", calib=True)]
    test = [img("t1"), img("t2", labels=("head_turn",))]
    feats = {"c1": front(), "c2": front(), "c3": front(), "t1": front(), "t2": front(yaw=40.0)}
    dets = {i.path: Detection("k", "webcam", 0, 0, webcam=feats[str(i.path)]) for i in calib + test}
    pred, unjudged = predict_labels(calib + test, dets, _profile())
    assert pred[Path("t1")] == frozenset() and pred[Path("t2")] == {"head_turn"}
    assert not unjudged


def test_webcam_without_baseline_judges_only_face_count():
    items = [img("t1"), img("t2")]
    dets = {Path("t1"): Detection("k", "webcam", 0, 0, webcam=front(yaw=60.0)),
            Path("t2"): Detection("k", "webcam", 0, 0, webcam=front(face_count=0, yaw=None, pitch=None))}
    pred, unjudged = predict_labels(items, dets, _profile())
    assert pred[Path("t1")] == frozenset() and pred[Path("t2")] == {"no_face"}
    assert unjudged == {Path("t1"), Path("t2")}  # 보정 사진이 없어 자세 조건을 판정하지 못한 사진


def test_phone_prediction_hands_and_objects():
    kb = Box(0.2, 0.5, 0.6, 0.8)
    items = [img("p1", "phone"), img("p2", "phone"), img("p3", "phone")]
    dets = {
        Path("p1"): Detection("k", "phone", 0, 0, keyboard=kb, hands=(HandDet("left", 0.3, 0.6), HandDet("right", 0.5, 0.7))),
        Path("p2"): Detection("k", "phone", 0, 0, keyboard=kb, hands=(HandDet("left", 0.3, 0.6), HandDet("right", 0.9, 0.1)),
                              objects=(ObjectDet("tablet", 0.6, Box(0, 0, 0.1, 0.1)),)),
        Path("p3"): Detection("k", "phone", 0, 0, keyboard=kb),
    }
    pred, _ = predict_labels(items, dets, _profile())
    assert pred[Path("p1")] == frozenset()
    assert pred[Path("p2")] == {"hand_out_one", "tablet"}
    assert pred[Path("p3")] == {"hands_out"}  # 안 보이는 손은 밖(서버 규칙과 같음)


# --- 지표 ---

def test_score_counts_per_label_and_false_alarms_on_normal_frames():
    items = [img("1", labels=("head_turn",)), img("2", labels=("head_turn",)), img("3"), img("4"), img("c", calib=True)]
    pred = {Path("1"): frozenset({"head_turn"}), Path("2"): frozenset(), Path("3"): frozenset({"head_turn"}),
            Path("4"): frozenset(), Path("c"): frozenset({"no_face"})}
    s = score(items, pred)["webcam"]
    ht = s["labels"]["head_turn"]
    assert (ht["tp"], ht["fp"], ht["fn"], ht["tn"]) == (1, 1, 1, 1)
    assert ht["precision"] == 0.5 and ht["recall"] == 0.5 and ht["f1"] == 0.5
    assert s["normal_frames"] == 2 and s["false_alarm_frames"] == 1 and s["false_alarm_rate"] == 0.5
    assert s["frames"] == 4  # 보정 사진은 빼고 센다
    skipped = score(items, pred, skip={Path("3")})["webcam"]  # 판정 불가 사진은 분모에서도 뺀다
    assert skipped["frames"] == 3 and skipped["false_alarm_rate"] == 0.0 and skipped["unjudged_frames"] == 1
    assert s["labels"]["no_face"]["recall"] is None  # 정답에 한 번도 없으면 재현율을 낼 수 없다


# --- 효과 처리 ---

def jpeg(size=(800, 600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 160, 200)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


@pytest.mark.parametrize(("name", "level"), [(name, level) for name, levels in AUGMENTS.items() for level in levels])
def test_every_augment_returns_valid_jpeg(name, level):
    out = apply(jpeg(), name, level, seed=1)
    with Image.open(io.BytesIO(out)) as im:
        assert im.format == "JPEG"


def test_downscale_and_contract_shrink_long_side():
    with Image.open(io.BytesIO(apply(jpeg(), "downscale", 320, seed=0))) as im:
        assert max(im.size) == 320
    with Image.open(io.BytesIO(apply(jpeg(), "contract", 400, seed=0))) as im:
        assert max(im.size) == 400


def test_augment_is_deterministic_per_seed():
    assert apply(jpeg(), "noise", 15, seed=3) == apply(jpeg(), "noise", 15, seed=3)


def test_plan_parses_names_and_rejects_unknown():
    assert plan("original") == [("original", None)]
    assert [lv for _, lv in plan("blur")] == list(AUGMENTS["blur"])
    assert len(plan("all")) == sum(len(v) for v in AUGMENTS.values())
    with pytest.raises(ValueError, match="cat"):
        plan("blur,cat")


# --- 실행 ---

class StubDetector(Detector):
    """사진 색으로 고개 돌림을 흉내 낸다: 긴 변이 500px 이하이면 고개 돌림을 못 알아본다(축소에 약한 모델)."""

    name = "stub"

    def run(self, frames):
        out = []
        for f in frames:
            with Image.open(io.BytesIO(f.jpeg)) as im:
                small = max(im.size) <= 500
                turned = im.getpixel((0, 0))[0] > 200
            feats = front(yaw=40.0 if turned and not small else 0.0)
            out.append(Detection(f.key, f.channel, f.seq, f.recv_ms, webcam=feats))
        return out


def _save(path: Path, color) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (800, 600), color).save(path, "JPEG", quality=95)


def test_evaluate_reports_original_and_augmented_rows(tmp_path):
    for i in range(3):
        _save(tmp_path / f"c{i}.jpg", (10, 10, 10))
    _save(tmp_path / "n.jpg", (10, 10, 10))
    _save(tmp_path / "t.jpg", (250, 10, 10))
    items = [img(str(tmp_path / f"c{i}.jpg"), calib=True) for i in range(3)]
    items += [img(str(tmp_path / "n.jpg")), img(str(tmp_path / "t.jpg"), labels=("head_turn",))]
    report = evaluate(items, StubDetector(), _profile(), plan("original,downscale"))
    rows = {(r["augment"], r["level"]): r for r in report["rows"]}
    orig = rows[("original", None)]["channels"]["webcam"]
    assert orig["labels"]["head_turn"]["recall"] == 1.0 and orig["false_alarm_rate"] == 0.0
    small = rows[("downscale", 320)]["channels"]["webcam"]
    assert small["labels"]["head_turn"]["recall"] == 0.0  # 축소하면 고개 돌림을 놓친다
    assert small["false_alarm_rate"] == 0.0 and small["unjudged_frames"] == 0
    md = render_markdown(report)
    assert "head_turn" in md and "downscale" in md
    json.dumps(report)  # 보고서는 JSON 으로 저장할 수 있어야 한다


class SkippingDetector(StubDetector):
    """실제 감지기처럼 읽지 못한 사진은 결과에서 빼고 돌려준다(목록이 짧아진다)."""

    def run(self, frames):
        return [d for d in super().run(frames) if not d.key.endswith("-bad")]


def test_failed_frame_is_unjudged_not_fatal(tmp_path, monkeypatch):
    import tools.eval.run as run_mod

    for i in range(3):
        _save(tmp_path / f"c{i}.jpg", (10, 10, 10))
    _save(tmp_path / "n.jpg", (10, 10, 10))
    _save(tmp_path / "bad.jpg", (10, 10, 10))
    items = [img(str(tmp_path / f"c{i}.jpg"), calib=True) for i in range(3)]
    items += [img(str(tmp_path / "n.jpg")), img(str(tmp_path / "bad.jpg"), labels=("head_turn",))]
    monkeypatch.setattr(run_mod, "_frame_key", lambda i, item, name, level: f"k{i}" + ("-bad" if item.path.name == "bad.jpg" else ""))
    report = evaluate(items, SkippingDetector(), _profile(), plan("original"))
    row = report["rows"][0]
    assert row["channels"]["webcam"]["unjudged_frames"] == 1
    assert row["channels"]["webcam"]["frames"] == 1  # 판정한 정상 사진 1장만 지표에 들어간다


def test_report_columns_include_labels_seen_only_in_augmented_rows():
    stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 1, "support": 0, "precision": None, "recall": None, "f1": None}
    noisy = dict(stats, fp=1, precision=0.0)
    base = {"frames": 1, "normal_frames": 1, "false_alarm_frames": 0, "false_alarm_rate": 0.0, "unjudged_frames": 0}
    report = {"detector": "x", "images": 1, "rows": [
        {"augment": "original", "level": None, "channels": {"webcam": dict(base, labels={"no_face": stats})}},
        {"augment": "noise", "level": 30, "channels": {"webcam": dict(base, labels={"no_face": noisy})}},
    ]}
    assert "no_face" in render_markdown(report)


def _profile():
    from pair_vision.rules.config import Profile

    return Profile(name="default")


def test_phone_prediction_uses_configured_min_points():
    from dataclasses import replace

    from pair_vision.rules.config import HandRules, Profile

    mouse = Box(0.73, 0.40, 0.87, 0.46)
    hand = HandDet("right", 0.95, 0.43, points=((0.80, 0.42), (0.82, 0.43), (0.84, 0.44)))  # 손바닥은 마우스 뒤, 손가락 3점은 위
    items = [img("p", "phone")]
    dets = {Path("p"): Detection("k", "phone", 0, 0, mouse=mouse, hands=(hand,))}
    assert predict_labels(items, dets, _profile())[0][Path("p")] == {"hand_out_one"}  # 안 1 + 안 보이는 손 1
    # 손바닥이 마우스 상자에서 0.08 이라 마우스 여유에 걸리므로, 손 점 개수 기준만 보려고 마우스 여유는 끈다
    strict = Profile(name="default", hands=replace(HandRules(), min_points_in_area=4, mouse_margin=0.0))
    assert predict_labels(items, dets, strict)[0][Path("p")] == {"hands_out"}
