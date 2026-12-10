"""가중치 없이 도는 모델 보조 코드 시험: 후처리·lock 검증·detector 선택. 실제 모델 통합 시험은 test_real_models.py."""

import hashlib
from pathlib import Path

import pytest
import yaml

from pair_vision.config import Settings
from pair_vision.models.base import Box, HandDet, ObjectDet
from pair_vision.models.fake import FakeDetector, create_detector
from pair_vision.models.lock import (
    ModelLockError,
    build_lock_entry,
    load_lock,
    sha256_of,
    verify_lock,
)
from pair_vision.models.postprocess import (
    OBJ365_LABELS,
    best_objects,
    best_per_label,
    box_in_image,
    coco_best,
    extra_objects,
    merge_close_hands,
)
from pair_vision.models.real import RealDetector


def test_merge_close_hands_keeps_higher_score():
    hands = [HandDet("left", 0.50, 0.50, 0.7), HandDet("right", 0.52, 0.51, 0.95), HandDet("left", 0.1, 0.1, 0.8)]
    merged = merge_close_hands(hands, 0.06)
    assert [(h.x, h.score) for h in merged] == [(0.52, 0.95), (0.1, 0.8)]


def test_merge_keeps_three_far_hands_sorted_by_score():
    hands = [HandDet("left", 0.1, 0.1, 0.6), HandDet("right", 0.5, 0.5, 0.9), HandDet("left", 0.9, 0.9, 0.7)]
    assert [h.score for h in merge_close_hands(hands, 0.06)] == [0.9, 0.7, 0.6]


def test_box_in_image_divides_by_photo_size_and_clips():
    assert box_in_image([0, 0, 200, 150], 100, 100) == Box(0.0, 0.0, 1.0, 1.0)
    assert box_in_image([10, 20, 50, 60], 100, 200) == Box(0.1, 0.1, 0.5, 0.3)


def test_best_per_label():
    best = best_per_label([ObjectDet("note", 0.4, Box(0, 0, 1, 1)), ObjectDet("note", 0.9, Box(0, 0, 0.5, 0.5))])
    assert best["note"].score == 0.9


def test_lock_roundtrip_and_tamper_detection(tmp_path):
    (tmp_path / "m1").mkdir()
    (tmp_path / "m1" / "w.bin").write_bytes(b"weights")
    (tmp_path / "single.task").write_bytes(b"task")
    entries = [
        build_lock_entry(tmp_path, {"name": "a", "role": "r", "repo": "x/y", "license": "Apache-2.0", "directory": "m1"}),
        build_lock_entry(tmp_path, {"name": "b", "role": "r", "repo": "u", "license": "L", "directory": "single.task"}),
    ]
    assert entries[0]["files"]["w.bin"] == hashlib.sha256(b"weights").hexdigest()
    lock = tmp_path / "models.lock"
    lock.write_text(yaml.safe_dump({"models": entries}), encoding="utf-8")
    locked = load_lock(lock)
    verify_lock(tmp_path, locked)  # 통과
    (tmp_path / "m1" / "w.bin").write_bytes(b"tampered")
    with pytest.raises(ModelLockError, match="불일치"):
        verify_lock(tmp_path, locked)
    (tmp_path / "single.task").unlink()
    with pytest.raises(ModelLockError, match="파일 없음"):
        verify_lock(tmp_path, locked)
    assert sha256_of(tmp_path / "m1" / "w.bin") == hashlib.sha256(b"tampered").hexdigest()


def test_committed_lock_lists_the_confirmed_models():
    locked = load_lock(Path(__file__).resolve().parents[1] / "configs" / "models.lock")
    assert {m.name for m in locked} == {"dfine-s", "dfine-s-obj365", "rtmw-yolox-tiny", "rtmw-dw-l-m", "mediapipe-hands", "mediapipe-face", "mediapipe-pose-lite"}
    for m in locked:
        assert m.license and m.repo and all(len(h) == 64 for h in m.files.values())


def test_create_detector_selection(rules):
    assert isinstance(create_detector("fake", "normal"), FakeDetector)
    assert isinstance(create_detector("real", "normal", model_rules=rules.models), RealDetector)
    with pytest.raises(ValueError):
        create_detector("nope", "normal")


def test_real_detector_missing_weights_fails_clearly(tmp_path, rules):
    with pytest.raises(FileNotFoundError, match="모델 파일 없음"):
        RealDetector(tmp_path, rules.models).load()


def test_settings_models_env():
    s = Settings.from_env(
        {"VISION_API_KEY": "k", "VISION_DETECTOR": "real", "VISION_MODELS_DIR": "/m", "VISION_VERIFY_MODELS": "0"}
    )
    assert (s.detector, s.models_dir, s.verify_models) == ("real", "/m", False)
    assert Settings.from_env({"VISION_API_KEY": "k"}).models_dir == "models"


MOUSE = Box(0.70, 0.22, 0.80, 0.30)
PAD_TABLET = ObjectDet("tablet", 0.53, Box(0.63, 0.18, 0.96, 0.38))  # 마우스패드: 마우스를 품고 있다
REAL_TABLET = ObjectDet("tablet", 0.40, Box(0.10, 0.30, 0.45, 0.55))


def test_extra_objects_drops_tablet_containing_mouse() -> None:
    coco = {"mouse": ObjectDet("mouse", 0.9, MOUSE), "note": ObjectDet("note", 0.5, Box(0.1, 0.6, 0.3, 0.8))}

    labels = [o.label for o in extra_objects(coco, [PAD_TABLET], MOUSE)]

    assert labels == ["note"]


def test_extra_objects_keeps_lower_real_tablet_when_mouse_pad_scores_higher() -> None:
    found = extra_objects({}, [PAD_TABLET, REAL_TABLET], MOUSE)

    assert found == (REAL_TABLET,)


def test_extra_objects_keeps_tablet_when_no_mouse() -> None:
    assert extra_objects({}, [PAD_TABLET], None) == (PAD_TABLET,)


def test_extra_objects_keeps_smartwatch_over_mouse() -> None:
    watch = ObjectDet("smartwatch", 0.7, Box(0.65, 0.2, 0.85, 0.35))

    assert extra_objects({}, [watch], MOUSE) == (watch,)


def test_best_objects_drops_note_on_mouse_pad_and_keeps_lower_real_note() -> None:
    # COCO 결과: 마우스, 마우스패드를 노트(book)로 본 상자(마우스를 품음), 진짜 노트(점수는 더 낮음)
    mouse = ObjectDet("mouse", 0.9, MOUSE)
    pad_note = ObjectDet("note", 0.45, Box(0.63, 0.18, 0.96, 0.38))
    real_note = ObjectDet("note", 0.35, Box(0.0, 0.68, 0.35, 0.95))

    best = best_objects([mouse, pad_note, real_note])

    assert best["note"] == real_note
    assert best["mouse"] == mouse


def test_best_objects_without_mouse_keeps_everything() -> None:
    pad_note = ObjectDet("note", 0.45, Box(0.63, 0.18, 0.96, 0.38))

    assert best_objects([pad_note]) == {"note": pad_note}


# earbuds_glasses_0 (2026-12-08): 이어폰 케이스(0.913)가 손 밑 진짜 마우스(0.893)보다 점수가 높았다.
EARBUD_CASE = ObjectDet("mouse", 0.913, Box(0.107, 0.596, 0.236, 0.704))
HELD_MOUSE = ObjectDet("mouse", 0.893, Box(0.671, 0.281, 0.757, 0.319))
RIGHT_HAND = HandDet("right", 0.80, 0.30, 0.9, points=((0.80, 0.30), (0.72, 0.30), (0.70, 0.31)))
LEFT_HAND = HandDet("left", 0.48, 0.585, 0.9, points=((0.48, 0.585), (0.42, 0.60)))


def test_coco_best_prefers_mouse_under_hand_over_higher_scored_far_one() -> None:
    best = coco_best([EARBUD_CASE, HELD_MOUSE], [LEFT_HAND, RIGHT_HAND])

    assert best["mouse"] == HELD_MOUSE


def test_coco_best_keeps_highest_score_when_no_mouse_near_hand() -> None:
    far_hand = HandDet("left", 0.5, 0.9, 0.9, points=((0.5, 0.9),))

    assert coco_best([HELD_MOUSE, EARBUD_CASE], [far_hand])["mouse"] == EARBUD_CASE


def test_coco_best_keeps_highest_score_without_hands() -> None:
    assert coco_best([EARBUD_CASE, HELD_MOUSE], [])["mouse"] == EARBUD_CASE


def test_coco_best_keeps_highest_score_among_mice_near_hand() -> None:
    tight = ObjectDet("mouse", 0.742, Box(0.713, 0.244, 0.804, 0.297))
    loose = ObjectDet("mouse", 0.477, Box(0.697, 0.245, 0.831, 0.379))

    assert coco_best([loose, tight], [RIGHT_HAND])["mouse"] == tight


def test_coco_best_uses_palm_when_hand_has_no_points() -> None:
    palm_only = HandDet("right", 0.72, 0.30)

    assert coco_best([EARBUD_CASE, HELD_MOUSE], [palm_only])["mouse"] == HELD_MOUSE


def test_coco_best_picks_other_labels_by_score() -> None:
    notes = [ObjectDet("note", 0.4, Box(0, 0, 1, 1)), ObjectDet("note", 0.9, Box(0, 0, 0.5, 0.5))]

    assert coco_best(notes, [RIGHT_HAND]) == {"note": notes[1]}


def test_coco_best_drops_mouse_pad_note_around_mouse_chosen_by_hand() -> None:
    pad = ObjectDet("note", 0.30, Box(0.63, 0.19, 0.95, 0.38))  # 손 밑 마우스를 품은 마우스패드
    real_note = ObjectDet("note", 0.25, Box(0.05, 0.70, 0.30, 0.95))

    best = coco_best([EARBUD_CASE, HELD_MOUSE, pad, real_note], [RIGHT_HAND])

    assert best == {"mouse": HELD_MOUSE, "note": real_note}


def test_obj365_notepaper_maps_to_note() -> None:
    assert OBJ365_LABELS["Notepaper"] == "note"


def test_extra_objects_keeps_one_note_with_higher_score_across_models() -> None:
    # 포스트잇: COCO book 은 약하고 Objects365 Notepaper 가 잡는다. 노트는 하나만, 점수 높은 쪽으로.
    coco_note = ObjectDet("note", 0.31, Box(0.1, 0.6, 0.3, 0.8))
    sticky = ObjectDet("note", 0.52, Box(0.4, 0.7, 0.45, 0.75))

    found = extra_objects({"note": coco_note}, [sticky], None)

    assert found == (sticky,)


def test_extra_objects_keeps_coco_note_when_notepaper_is_lower() -> None:
    notebook = ObjectDet("note", 0.8, Box(0.1, 0.6, 0.3, 0.8))
    weak = ObjectDet("note", 0.32, Box(0.1, 0.6, 0.3, 0.8))

    assert extra_objects({"note": notebook}, [weak], None) == (notebook,)
