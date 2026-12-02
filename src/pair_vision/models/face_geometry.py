"""얼굴 박스 계산 공용 부분 (MediaPipe·RTMW 가 같이 쓴다). 순수 파이썬."""

from __future__ import annotations

from collections.abc import Iterable

MAX_FACES = 3  # 증거사진에 싣는 얼굴 수 상한(프론트 numFaces 와 같다)
FACE_BOX_MARGIN = 0.1  # 점 범위의 가로·세로에 각각 더하는 여백 비율


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def box_from_points(points: Iterable[tuple[float, float]], margin: float = FACE_BOX_MARGIN) -> tuple[float, float, float, float] | None:
    """점들의 최소·최대 범위에 여백을 더한 (x0, y0, x1, y1). 0~1 로 자른다. 점이 없으면 None."""
    pts = list(points)
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return clamp01(x0 - mx), clamp01(y0 - my), clamp01(x1 + mx), clamp01(y1 + my)


def inside_frame(x: float, y: float) -> bool:
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
