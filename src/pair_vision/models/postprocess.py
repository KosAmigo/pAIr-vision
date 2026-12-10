"""모델 출력 후처리(순수 파이썬 - torch·mediapipe 없이 시험된다)."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Sequence

from pair_vision.models.base import Box, HandDet, ObjectDet

# RTMW 모델 파일(모델 폴더 아래). 사람 검출기(YOLOX-tiny)와 손·얼굴·몸 한 모델(RTMW)
RTMW_DET_FILE = "rtmw/yolox_tiny.onnx"
RTMW_POSE_FILE = "rtmw/rtmw-dw-l-m_256x192.onnx"

# D-FINE(COCO) 라벨 -> 서버 라벨. 노트는 COCO book.
COCO_LABELS = {"keyboard": "keyboard", "mouse": "mouse", "book": "note"}
# D-FINE(Objects365) 라벨 -> 서버 라벨 (2026-12-03, OWLv2 대신). 다른 휴대폰은 이벤트 유형 없이 기록만.
# Notepaper 는 COCO book 이 못 잡는 포스트잇용(2026-12-09 휴대폰 원본: 포스트잇 0.44·0.52, 노트 없는 사진 18장 0.00).
OBJ365_LABELS = {"Tablet": "tablet", "Watch": "smartwatch", "Cell Phone": "phone", "Notepaper": "note"}


class Cadence:
    """세션(key)마다 N ms 주기로만 실행하게 하는 판단. interval_ms 가 0 이면 항상 실행."""

    def __init__(self, interval_ms: int) -> None:
        self.interval_ms = interval_ms
        self._last: dict[str, int] = {}

    def due(self, key: str, now_ms: int) -> bool:
        last = self._last.get(key)
        return self.interval_ms <= 0 or last is None or now_ms - last >= self.interval_ms

    def mark(self, key: str, now_ms: int) -> None:
        self._last[key] = now_ms

    def forget(self, key: str) -> None:
        self._last.pop(key, None)


class StageTimer:
    """단계별 (호출 수, 누적 초). 어느 단계가 시간을 먹는지 /metrics 와 용량 측정 표로 보려고 쓴다.

    묶음 추론에서는 한 번 실행에 프레임 n 장을 세므로(calls += n) 누적 초 / 호출 수 = 프레임당 평균 시간이다.
    여러 스레드(엔진·전처리 풀)에서 부르므로 잠근다."""

    def __init__(self) -> None:
        self._data: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def add(self, stage: str, seconds: float, count: int = 1) -> None:
        with self._lock:
            item = self._data.setdefault(stage, [0.0, 0.0])
            item[0] += count
            item[1] += seconds

    def snapshot(self) -> dict[str, tuple[float, float]]:
        with self._lock:
            return {k: (v[0], v[1]) for k, v in self._data.items()}


def box_in_image(box: Sequence[float], width: int, height: int) -> Box:
    """픽셀 박스를 사진 크기로 나눠 0~1 로 바꾼다(사진 밖은 잘라낸다)."""
    x0, y0, x1, y1 = (
        min(1.0, max(0.0, v))
        for v in (box[0] / width, box[1] / height, box[2] / width, box[3] / height)
    )
    return Box(x0, y0, x1, y1)


def merge_close_hands(hands: Iterable[HandDet], distance: float) -> list[HandDet]:
    """가까운 손 중복을 하나로 합친다(점수 높은 쪽 유지). 결과는 점수 내림차순."""
    kept: list[HandDet] = []
    for hand in sorted(hands, key=lambda h: h.score, reverse=True):
        if all(math.hypot(hand.x - k.x, hand.y - k.y) >= distance for k in kept):
            kept.append(hand)
    return kept


def best_per_label(objects: Iterable[ObjectDet]) -> dict[str, ObjectDet]:
    best: dict[str, ObjectDet] = {}
    for obj in objects:
        if obj.label not in best or obj.score > best[obj.label].score:
            best[obj.label] = obj
    return best


# 마우스를 품은 태블릿·노트 상자는 마우스패드다(2026-12-08 사진 측정). 태블릿 오탐 11건(0.31~0.53)과 노트 오탐 1건(0.30)이
# 모두 마우스 중심을 품었고, 진짜 태블릿 11건·노트 17건은 하나도 품지 않았다. 기준값을 올리면 낮게 나오는
# 진짜 태블릿(0.32)·노트(0.35)까지 놓쳐서 위치로 거른다.
MOUSE_PAD_LABELS = frozenset({"tablet", "note"})


def _is_mouse_pad(obj: ObjectDet, mouse: Box | None) -> bool:
    if mouse is None or obj.label not in MOUSE_PAD_LABELS:
        return False
    return obj.box.contains((mouse.x0 + mouse.x1) / 2, (mouse.y0 + mouse.y1) / 2)


def best_objects(objects: Iterable[ObjectDet], mouse: Box | None = None) -> dict[str, ObjectDet]:
    """라벨별 최고점 물체. 마우스패드로 보이는 상자는 고르기 전에 뺀다(더 낮은 진짜 물체가 남게).
    mouse 를 안 주면 같은 결과 안의 최고점 마우스를 쓴다(COCO 결과는 마우스와 노트가 같이 나온다)."""
    found = list(objects)
    if mouse is None:
        best_mouse = best_per_label(found).get("mouse")
        mouse = best_mouse.box if best_mouse is not None else None
    return best_per_label(o for o in found if not _is_mouse_pad(o, mouse))


# 손 점(또는 손바닥 점)이 마우스 상자에서 이만큼 안에 있으면 '손이 닿은 마우스'로 본다(상자 밖 거리, 가로·세로 중 큰 쪽).
# 2026-12-08 휴대폰 사진 40장의 0.4 이상 마우스 후보 측정: 진짜 마우스는 0~0.002, 마우스로 잘못 잡힌 이어폰 케이스 등은
# 0.105~0.145, 손을 뗀 사진의 진짜 마우스는 0.229 이상. 두 무리 사이 가운데쯤으로 둔다.
MOUSE_HAND_REACH = 0.05


def _hand_reaches(box: Box, hands: Iterable[HandDet]) -> bool:
    reach = box.expanded(MOUSE_HAND_REACH)
    return any(reach.contains(x, y) for h in hands for x, y in ((h.x, h.y), *h.points))


def _pick_mouse(mice: Sequence[ObjectDet], hands: Sequence[HandDet]) -> ObjectDet | None:
    """마우스 후보 중 손이 닿은 것의 최고점, 없으면 전체 최고점. 이어폰 케이스처럼 마우스로 잘못 잡힌 물체가
    손 밑 진짜 마우스보다 점수가 높게 나오는 일이 있어서다(earbuds_glasses_0: 0.913 대 0.893)."""
    touched = [m for m in mice if _hand_reaches(m.box, hands)]
    return max(touched or mice, key=lambda m: m.score, default=None)


def coco_best(objects: Iterable[ObjectDet], hands: Iterable[HandDet]) -> dict[str, ObjectDet]:
    """COCO 검출에서 라벨별 하나씩 고른다. 마우스는 손 위치를 보고 먼저 고르고, 나머지는 그 마우스로
    마우스패드를 거른 뒤 최고점."""
    found = tuple(objects)
    mouse = _pick_mouse([o for o in found if o.label == "mouse"], tuple(hands))
    rest = best_objects((o for o in found if o.label != "mouse"), mouse.box if mouse is not None else None)
    return rest if mouse is None else {**rest, "mouse": mouse}


def extra_objects(coco_best: dict[str, ObjectDet], obj365: Iterable[ObjectDet], mouse: Box | None) -> tuple[ObjectDet, ...]:
    """키보드·마우스 외에 Detection.objects 로 넘길 물체. Objects365 결과도 마우스패드를 빼고 라벨별 최고점을 고른다.
    두 모델이 같은 라벨을 내면(노트: COCO book·Objects365 Notepaper) 점수 높은 하나만 남긴다."""
    kept = best_objects(obj365, mouse)
    merged = best_per_label((*coco_best.values(), *kept.values()))
    return tuple(o for o in merged.values() if o.label not in ("keyboard", "mouse"))
