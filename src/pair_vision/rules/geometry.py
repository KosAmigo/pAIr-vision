"""Detection -> 규칙 엔진 입력(HandFrame) 변환. 영역 = 키보드 영역 ∪ 마우스 영역."""

from __future__ import annotations

from collections.abc import Iterable

from pair_vision.models.base import Box, Detection, HandDet
from pair_vision.rules.hands import HandFrame

MAX_HANDS = 2
DEFAULT_MIN_POINTS = 3  # HandRules.min_points_in_area 기본값과 같다


def hand_in_area(hand: HandDet, area: Iterable[Box], margin: float, min_points: int = DEFAULT_MIN_POINTS) -> bool:
    """손이 키보드·마우스 영역 안인지. 둘 중 하나면 안:
    - 손바닥 점이 여유(margin)를 더한 상자 안(예전 기준)
    - 손 점이 여유 없는 상자 안에 min_points 개 이상(마우스를 쥐면 손바닥은 마우스 뒤로 빠지고 손가락만 위에 있다).
      여유 띠에 걸친 점은 세지 않는다(키보드 바로 옆·아래에 둔 손가락이 안으로 잡히지 않게).
    손 점이 없는 검출(가짜 모델 등)은 손바닥 점만 본다."""
    boxes = list(area)
    if any(b.expanded(margin).contains(hand.x, hand.y) for b in boxes):
        return True
    return sum(1 for x, y in hand.points if any(b.contains(x, y) for b in boxes)) >= min_points


def to_hand_frame(det: Detection, area: Iterable[Box], margin: float, min_points: int = DEFAULT_MIN_POINTS) -> HandFrame:
    boxes = list(area)
    hands = det.hands[:MAX_HANDS]
    inside = sum(1 for h in hands if hand_in_area(h, boxes, margin, min_points))
    return HandFrame(recv_ms=det.recv_ms, inside=inside, outside=len(hands) - inside)
