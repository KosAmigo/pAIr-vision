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
    assert hand_in_area(ON_MOUSE, [MOUSE], MARGIN, MIN, mouse=MOUSE)


def test_hand_without_points_uses_palm_point_with_margin_as_before():
    assert not hand_in_area(HandDet("right", 0.93, 0.41), [MOUSE], MARGIN, MIN)
    assert hand_in_area(HandDet("right", 0.91, 0.43), [MOUSE], MARGIN, MIN)  # 여유(0.05) 안


def test_too_few_points_or_points_only_in_margin_do_not_count():
    # 손 끝이 상자 가장자리에 두 점만 닿거나, 여유 띠에만 걸친 손은 밖이다(키보드 옆에 둔 손)
    two = HandDet("left", 0.95, 0.55, points=((0.86, 0.45), (0.85, 0.45), (0.95, 0.55)))
    margin_only = HandDet("left", 0.95, 0.55, points=((0.90, 0.47), (0.91, 0.48), (0.89, 0.49)))
    assert not hand_in_area(two, [MOUSE], MARGIN, MIN, mouse=MOUSE)
    assert not hand_in_area(margin_only, [MOUSE], MARGIN, MIN, mouse=MOUSE)


def test_hand_frame_counts_mouse_hand_inside():
    det = Detection("k", "phone", 1, 0, mouse=MOUSE, hands=(ON_MOUSE,))
    f = to_hand_frame(det, [MOUSE], MARGIN, MIN, mouse=MOUSE)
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


# 무릎에 둔 손(2026-12-08 휴대폰 사진 hands_out_정상손0·1). 키보드가 비스듬히 놓여 축 정렬 상자가 키보드 아래 빈 책상까지 덮고,
# 무릎 손의 손가락 끝이 상자 오른쪽 아래 모서리에 들어간다. 손바닥 점은 상자+여유 밖이다.
LAP_KEYBOARD_0 = Box(0.05, 0.25, 0.70, 0.64)
LAP_HAND_0 = HandDet("right", 0.79, 0.65, 0.89, points=(
    (0.83, 0.67), (0.8, 0.7), (0.76, 0.7), (0.72, 0.7), (0.68, 0.69), (0.75, 0.64), (0.7, 0.64), (0.67, 0.64),
    (0.65, 0.66), (0.76, 0.62), (0.71, 0.61), (0.67, 0.62), (0.65, 0.64), (0.76, 0.6), (0.72, 0.59), (0.69, 0.6),
    (0.66, 0.62), (0.77, 0.6), (0.73, 0.58), (0.71, 0.59), (0.69, 0.6),
))  # 21개 중 7개 상자 안
LAP_KEYBOARD_1 = Box(0.04, 0.22, 0.72, 0.64)
LAP_HAND_1 = HandDet("right", 0.78, 0.59, 0.92, points=(
    (0.83, 0.61), (0.8, 0.64), (0.75, 0.66), (0.72, 0.65), (0.68, 0.65), (0.73, 0.59), (0.68, 0.59), (0.66, 0.61),
    (0.64, 0.62), (0.73, 0.57), (0.69, 0.57), (0.66, 0.58), (0.63, 0.6), (0.74, 0.56), (0.7, 0.56), (0.67, 0.57),
    (0.65, 0.58), (0.74, 0.55), (0.71, 0.55), (0.7, 0.56), (0.68, 0.56),
))  # 21개 중 12개 상자 안
# 키보드 위 손(normal_정상손0 왼손): 21개 중 20개 상자 안
TYPING_KEYBOARD = Box(0.07, 0.25, 0.72, 0.64)
TYPING_HAND = HandDet("left", 0.31, 0.61, 0.96, points=(
    (0.34, 0.67), (0.37, 0.62), (0.39, 0.57), (0.38, 0.53), (0.36, 0.5), (0.32, 0.54), (0.3, 0.49), (0.29, 0.48),
    (0.29, 0.48), (0.29, 0.55), (0.26, 0.5), (0.25, 0.49), (0.24, 0.49), (0.26, 0.57), (0.23, 0.52), (0.22, 0.51),
    (0.22, 0.51), (0.24, 0.6), (0.21, 0.57), (0.2, 0.56), (0.19, 0.55),
))


@pytest.mark.parametrize(("keyboard", "hand"), [(LAP_KEYBOARD_0, LAP_HAND_0), (LAP_KEYBOARD_1, LAP_HAND_1)])
def test_lap_hand_with_fingertips_in_keyboard_box_corner_is_outside(keyboard, hand):
    assert not hand_in_area(hand, [keyboard, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)


def test_typing_hand_stays_inside_even_with_palm_outside_box():
    # 손바닥 점만 키보드 상자+여유 밖으로 옮겨도 손 점 20/21 이 상자 안이면 안이다(손 점 비율로 판정)
    palm_out = HandDet("left", 0.31, 0.75, 0.96, points=TYPING_HAND.points)
    assert hand_in_area(TYPING_HAND, [TYPING_KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)
    assert hand_in_area(palm_out, [TYPING_KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)


def test_mouse_box_still_counts_few_fingertips():
    # 마우스 상자는 손 점 개수(min_points)로 본다: 마우스를 쥐면 손가락 몇 개만 상자 위에 있다
    assert hand_in_area(ON_MOUSE, [KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=0.0)


def test_lap_hands_make_hands_out_frame():
    det = Detection("k", "phone", 1, 0, mouse=MOUSE, keyboard=LAP_KEYBOARD_1, hands=(LAP_HAND_1,))
    f = to_hand_frame(det, [LAP_KEYBOARD_1, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)
    items, _ = CheckEvaluator(CheckRules(), MARGIN, MIN, mouse_margin=MOUSE_MARGIN)._items_and_hints(det)
    assert (f.inside, f.outside) == (0, 1)
    assert items["rightHand"] is False


# 가림 0.2 변형(desk/normal/distractors): 가림 상자가 키보드 아래쪽을 덮어 키보드 상자가 짧게(아래 끝 0.49) 잡히고,
# 키보드 위 왼손도 일부 가려 점수가 낮다(0.59). 손 점 21개 중 8개만 상자 안이지만 정상 사진이다.
SHORT_KEYBOARD = Box(0.20, 0.28, 0.60, 0.49)
OCCLUDED_TYPING_HAND = HandDet("left", 0.46, 0.62, 0.59, points=(
    (0.5, 0.66), (0.5, 0.62), (0.48, 0.57), (0.46, 0.52), (0.42, 0.49), (0.43, 0.55), (0.41, 0.5), (0.39, 0.48),
    (0.37, 0.46), (0.42, 0.57), (0.4, 0.51), (0.38, 0.48), (0.35, 0.46), (0.4, 0.57), (0.38, 0.52), (0.36, 0.49),
    (0.34, 0.47), (0.39, 0.57), (0.36, 0.53), (0.35, 0.5), (0.34, 0.49),
))


def test_low_score_hand_keeps_point_count_rule_for_keyboard():
    # 점수가 낮은(일부 가려진) 손은 손 점이 추정값이라 비율을 믿지 않고 예전처럼 손 점 3개 이상이면 안으로 본다
    assert hand_in_area(OCCLUDED_TYPING_HAND, [SHORT_KEYBOARD, MOUSE], MARGIN, MIN, mouse=MOUSE, mouse_margin=MOUSE_MARGIN)
