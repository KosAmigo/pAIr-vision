"""손이 키보드·마우스 영역 안인지: 손바닥 점이 영역 밖이어도 손 점(손가락 등) 하나가 영역 안이면 안으로 본다."""

import pytest

from pair_vision.models.base import Box, Detection, HandDet
from pair_vision.rules.check import CheckEvaluator
from pair_vision.rules.config import CheckRules, parse_rules
from pair_vision.rules.geometry import hand_in_area, to_hand_frame

MOUSE = Box(0.73, 0.40, 0.87, 0.46)  # 책상 사진 1번의 마우스 상자
MARGIN = 0.05
# 마우스를 쥔 손: 손바닥 점(0.93)은 마우스 뒤쪽이라 영역 밖, 손가락 끝은 마우스 위
ON_MOUSE = HandDet("right", 0.93, 0.41, 0.9, points=((0.97, 0.43), (0.86, 0.42), (0.85, 0.44), (0.80, 0.43)))
MIN = 3  # 손 점이 상자(여유 없이) 안에 이만큼 있어야 안


def test_fingers_on_mouse_count_inside_even_if_palm_is_behind():
    assert hand_in_area(ON_MOUSE, [MOUSE], MARGIN, MIN)


def test_hand_without_points_uses_palm_point_with_margin_as_before():
    assert not hand_in_area(HandDet("right", 0.93, 0.41), [MOUSE], MARGIN, MIN)
    assert hand_in_area(HandDet("right", 0.91, 0.43), [MOUSE], MARGIN, MIN)  # 여유(0.05) 안


def test_too_few_points_or_points_only_in_margin_do_not_count():
    # 손 끝이 상자 가장자리에 두 점만 닿거나, 여유 띠에만 걸친 손은 밖이다(키보드 옆에 둔 손)
    two = HandDet("left", 0.95, 0.55, points=((0.86, 0.45), (0.85, 0.45), (0.95, 0.55)))
    margin_only = HandDet("left", 0.95, 0.55, points=((0.90, 0.47), (0.91, 0.48), (0.89, 0.49)))
    assert not hand_in_area(two, [MOUSE], MARGIN, MIN)
    assert not hand_in_area(margin_only, [MOUSE], MARGIN, MIN)


def test_hand_frame_counts_mouse_hand_inside():
    det = Detection("k", "phone", 1, 0, mouse=MOUSE, hands=(ON_MOUSE,))
    f = to_hand_frame(det, [MOUSE], MARGIN, MIN)
    assert (f.inside, f.outside) == (1, 0)


def test_entry_check_sees_right_hand_on_mouse():
    det = Detection("k", "phone", 1, 0, mouse=MOUSE, keyboard=Box(0.25, 0.43, 0.71, 0.72), hands=(ON_MOUSE,))
    items, _ = CheckEvaluator(CheckRules(), MARGIN, MIN)._items_and_hints(det)
    assert items["rightHand"] is True


def test_min_points_in_area_config():
    def parse(hands):
        return parse_rules({"version": "v", "profiles": {"default": {"hands": hands}}}).profile("default").hands

    assert parse({}).min_points_in_area == 3
    assert parse({"min_points_in_area": 5}).min_points_in_area == 5
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="min_points_in_area"):
            parse({"min_points_in_area": bad})


# 마우스를 쥔 손은 손바닥 점이 마우스 상자 바로 옆(사진 측정 0.020~0.055)에 있고 손 점은 1~2개만 상자 안이다.
NEAR_MOUSE = HandDet("right", 0.94, 0.43, 0.9, points=((0.86, 0.43), (0.95, 0.44)))  # 손바닥이 상자에서 0.07
KEYBOARD = Box(0.20, 0.40, 0.60, 0.70)
MOUSE_MARGIN = 0.08


def test_palm_next_to_mouse_counts_inside_with_mouse_margin():
    assert not hand_in_area(NEAR_MOUSE, [MOUSE], MARGIN, MIN)
    assert hand_in_area(NEAR_MOUSE, [MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)


def test_mouse_margin_does_not_widen_keyboard():
    near_keyboard = HandDet("left", 0.13, 0.55)  # 키보드 왼쪽 0.07 밖(무릎·옆에 둔 손)
    assert not hand_in_area(near_keyboard, [KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)


def test_hand_frame_and_entry_check_use_mouse_margin():
    det = Detection("k", "phone", 1, 0, mouse=MOUSE, keyboard=KEYBOARD, hands=(NEAR_MOUSE,))

    f = to_hand_frame(det, [KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)
    items, _ = CheckEvaluator(CheckRules(), MARGIN, MIN, mouse_margin=MOUSE_MARGIN)._items_and_hints(det)

    assert (f.inside, f.outside) == (1, 0)
    assert items["rightHand"] is True


def test_mouse_margin_config():
    def parse(hands):
        return parse_rules({"version": "v", "profiles": {"default": {"hands": hands}}}).profile("default").hands

    assert parse({}).mouse_margin == 0.08
    assert parse({"mouse_margin": 0.1}).mouse_margin == 0.1
    for bad in (-0.1, 0.5, "x", True):
        with pytest.raises(ValueError, match="mouse_margin"):
            parse({"mouse_margin": bad})
