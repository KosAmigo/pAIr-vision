"""Detection -> 규칙 엔진 입력(HandFrame) 변환. 영역 = 키보드 영역 ∪ 마우스 영역."""

from __future__ import annotations

from collections.abc import Iterable

from pair_vision.models.base import Box, Detection, HandDet
from pair_vision.rules.hands import HandFrame

MAX_HANDS = 2
DEFAULT_MIN_POINTS = 3  # HandRules.min_points_in_area 기본값과 같다
# 키보드 상자는 손 점 개수가 아니라 비율로 본다. 2026-12-08 휴대폰 사진 32장: 키보드 위 손은 21개 중 20~21개(0.95 이상)가
# 상자 안, 무릎에 둔 손은 키보드가 비스듬해 상자가 덮은 빈 책상 모서리에 손가락 끝 5~12개(0.57 이하)가 들어갔다. 그 가운데.
KEYBOARD_MIN_POINTS_RATIO = 0.75
# 손 점 비율은 점수가 이만큼 이상인 손에만 쓴다. 점수가 낮은 손은 일부가 가려져 손 점이 추정값이고, 가린 물체에 키보드 상자도
# 짧게 잡힌다(가림 0.2 변형의 키보드 위 손 0.57~0.66, 손 점 4~8개만 상자 안). 무릎 손은 가림 0.1 을 빼면 모든 변형에서 0.82 이상.
RATIO_MIN_HAND_SCORE = 0.75


def hand_in_area(
    hand: HandDet,
    area: Iterable[Box],
    margin: float,
    min_points: int = DEFAULT_MIN_POINTS,
    *,
    mouse: Box | None = None,
    mouse_margin: float = 0.0,
) -> bool:
    """손이 키보드·마우스 영역 안인지. 넷 중 하나면 안:
    - 손바닥 점이 여유(margin)를 더한 상자 안(예전 기준)
    - 손바닥 점이 마우스 상자에 mouse_margin 을 더한 안. 마우스를 쥐면 손이 마우스를 가려 상자가 작게 잡히고
      손바닥 점은 상자 바로 옆(2026-12-08 사진 측정 0.020~0.055)에 있다. 영역 밖 손은 0.26 이상 떨어져 있었다
    - 손 점이 여유 없는 마우스 상자 안에 min_points 개 이상(마우스를 쥐면 손바닥은 마우스 뒤로 빠지고 손가락만 위에 있다)
    - 손 점의 KEYBOARD_MIN_POINTS_RATIO 이상이 여유 없는 키보드 상자(area 중 mouse 가 아닌 상자) 안.
      키보드가 비스듬하면 상자가 키보드 아래 빈 책상까지 덮어, 무릎 손의 손가락 끝 몇 개가 상자 안에 든다.
      점수가 RATIO_MIN_HAND_SCORE 보다 낮은(일부 가려진) 손은 예전처럼 손 점 min_points 개 이상이면 안.
    여유 띠에 걸친 점은 세지 않는다(키보드 바로 옆·아래에 둔 손가락이 안으로 잡히지 않게).
    손 점이 없는 검출(가짜 모델 등)은 손바닥 점만 본다."""
    boxes = list(area)
    if any(b.expanded(margin).contains(hand.x, hand.y) for b in boxes):
        return True
    if mouse is not None and mouse.expanded(mouse_margin).contains(hand.x, hand.y):
        return True
    if mouse is not None and _points_in(hand, [mouse]) >= min_points:
        return True
    in_keyboard = _points_in(hand, [b for b in boxes if b != mouse])
    if hand.score < RATIO_MIN_HAND_SCORE:
        return in_keyboard >= min_points
    return bool(hand.points) and in_keyboard / len(hand.points) >= KEYBOARD_MIN_POINTS_RATIO


def _points_in(hand: HandDet, boxes: list[Box]) -> int:
    """여유 없이 상자 중 하나에 든 손 점 수."""
    return sum(1 for x, y in hand.points if any(b.contains(x, y) for b in boxes))


def to_hand_frame(
    det: Detection,
    area: Iterable[Box],
    margin: float,
    min_points: int = DEFAULT_MIN_POINTS,
    *,
    mouse: Box | None = None,
    mouse_margin: float = 0.0,
) -> HandFrame:
    boxes = list(area)
    hands = det.hands[:MAX_HANDS]
    inside = sum(1 for h in hands if hand_in_area(h, boxes, margin, min_points, mouse=mouse, mouse_margin=mouse_margin))
    return HandFrame(recv_ms=det.recv_ms, inside=inside, outside=len(hands) - inside)
