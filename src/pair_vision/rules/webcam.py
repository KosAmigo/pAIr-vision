"""웹캠 규칙 판정 (프론트 `core/pcRules.ts` 포팅): 보정 자세 대비 차이로 조건을 만든다.

조건 키 = 규칙 라벨: no_face multi_face head_turn head_down gaze_away torso_shift torso_turn.
조건이 일정 시간 이어지면 이벤트로 만드는 부분은 `rules/objects.py` 의 ObjectRuleEngine 을 재사용한다.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pair_vision.models.base import FaceDet, Shoulders, WebcamFeatures

# 규칙 라벨 -> 이벤트 유형 (모두 source=PC_CAM)
WEBCAM_EVENT_TYPES = {
    "no_face": "NO_FACE",
    "multi_face": "MULTI_FACE",
    "head_turn": "HEAD_TURN",
    "head_down": "HEAD_DOWN",
    "gaze_away": "GAZE_AWAY",
    "torso_shift": "TORSO_SHIFT",
    "torso_turn": "TORSO_TURN",
}


# 증거사진에 좌표를 싣는 규칙: 얼굴 계열은 faces, 몸통 계열은 shoulders. no_face 는 얼굴이 없어 싣지 않는다.
FACE_LABELS = ("multi_face", "head_turn", "head_down", "gaze_away")
SHOULDER_LABELS = ("torso_shift", "torso_turn")


def _face_item(recv_ms: int, face: FaceDet) -> dict:
    def ear(p: tuple[float, float] | None) -> dict | None:
        return None if p is None else {"x": p[0], "y": p[1]}

    return {
        "recvMs": recv_ms, "x0": face.x0, "y0": face.y0, "x1": face.x1, "y1": face.y1,
        "yaw": face.yaw, "pitch": face.pitch, "leftEar": ear(face.left_ear), "rightEar": ear(face.right_ear),
    }


def webcam_extras(
    recv_ms: int, features: WebcamFeatures | None, present: Mapping[str, float]
) -> dict[str, dict[str, list[dict]]]:
    """이번 프레임에서 성립한 규칙 라벨 -> {faces|shoulders: 항목들}. 이벤트 detail 에 구간 동안 모인다(계약 §3-4)."""
    if features is None:
        return {}
    faces = [_face_item(recv_ms, f) for f in features.faces]
    shoulders = (
        [{"recvMs": recv_ms, "cx": features.shoulders.cx, "cy": features.shoulders.cy, "width": features.shoulders.width}]
        if features.shoulders is not None
        else []
    )
    extras: dict[str, dict[str, list[dict]]] = {}
    for label in present:
        if label in FACE_LABELS and faces:
            extras[label] = {"faces": faces}
        elif label in SHOULDER_LABELS and shoulders:
            extras[label] = {"shoulders": shoulders}
    return extras


@dataclass(frozen=True)
class WebcamThresholds:
    """프론트 PC_THRESHOLDS 와 같은 값."""

    yaw_deg: float = 25
    pitch_up_deg: float = 20
    pitch_down_deg: float = 25
    gaze_x: float = 0.45
    gaze_down: float = 0.45
    blink_ignore: float = 0.5
    torso_shift: float = 0.12
    torso_width_min: float = 0.72
    torso_width_max: float = 1.35
    torso_tilt_deg: float = 4.0  # 몸돌림 인정에 필요한 어깨선 기울기 변화(도). 처음 값이라 실측으로 조정한다


@dataclass(frozen=True)
class WebcamBaseline:
    yaw: float
    pitch: float
    gaze_x: float
    gaze_y: float
    shoulders: Shoulders | None
    tilt_deg: float = 0.0  # 보정 때 어깨선 기울기(도)
    face_height: float | None = None  # 보정 때 얼굴 박스 높이(프레임 비율). 어깨 폭의 스케일 기준


def face_height(f: WebcamFeatures) -> float | None:
    """가장 큰 얼굴 박스의 높이. 거리(스케일) 기준으로 쓴다. 높이는 고개 좌우 회전에 폭보다 덜 변한다."""
    heights = [face.y1 - face.y0 for face in f.faces if face.y1 > face.y0]
    return max(heights) if heights else None


def normalized_shoulder_ratio(f: WebcamFeatures, b: WebcamBaseline) -> float | None:
    """(어깨 폭 / 얼굴 높이) 를 보정 때 값으로 나눈 비율. 카메라에 가까워지거나 멀어지면 어깨와 얼굴이 같은 배율로
    변해 1 에 머물고, 몸을 돌려 어깨만 좁아질 때만 1 에서 벗어난다. 스케일 기준(얼굴)이 없으면 None."""
    fh = face_height(f)
    if f.shoulders is None or b.shoulders is None or fh is None or not b.face_height or b.shoulders.width <= 0:
        return None
    return (f.shoulders.width / fh) / (b.shoulders.width / b.face_height)


def angle_diff(a: float, b: float) -> float:
    """각도 차이를 -180~180 으로."""
    d = a - b
    while d > 180:
        d -= 360
    while d < -180:
        d += 360
    return d


def webcam_conditions(f: WebcamFeatures, b: WebcamBaseline, t: WebcamThresholds) -> dict[str, bool]:
    cond = {"no_face": f.face_count == 0, "multi_face": f.face_count > 1}
    if f.face_count >= 1 and f.yaw is not None and f.pitch is not None:
        d_yaw = angle_diff(f.yaw, b.yaw)
        d_pitch = angle_diff(f.pitch, b.pitch)
        cond["head_turn"] = abs(d_yaw) > t.yaw_deg or d_pitch < -t.pitch_up_deg
        cond["head_down"] = d_pitch > t.pitch_down_deg
    eyes_open = (f.blink if f.blink is not None else 0.0) < t.blink_ignore
    if f.face_count >= 1 and eyes_open and f.gaze_x is not None and f.gaze_y is not None:
        cond["gaze_away"] = abs(f.gaze_x - b.gaze_x) > t.gaze_x or f.gaze_y - b.gaze_y > t.gaze_down
    if b.shoulders is not None:
        if f.shoulders is None:
            cond["torso_shift"] = True
        else:
            shift = math.hypot(f.shoulders.cx - b.shoulders.cx, f.shoulders.cy - b.shoulders.cy)
            cond["torso_shift"] = shift > t.torso_shift
            # 몸돌림은 얼굴 크기로 정규화한 어깨 폭 비율로만 본다(거리 변화는 무시). 얼굴 기준이 없으면 판정하지 않는다.
            ratio = normalized_shoulder_ratio(f, b)
            if ratio is not None:
                # 폭 변화(스케일 보정 뒤)와 어깨선 좌우 비대칭이 함께일 때만 몸돌림
                width_off = ratio < t.torso_width_min or ratio > t.torso_width_max
                asym = abs(f.shoulders.tilt_deg - b.tilt_deg) > t.torso_tilt_deg
                cond["torso_turn"] = width_off and asym
    return cond


def build_baseline(
    samples: Sequence[WebcamFeatures], *, min_samples: int, min_face_ratio: float = 0.6
) -> WebcamBaseline | None:
    """보정 구간 샘플의 중앙값으로 기준 자세를 만든다. 정면 얼굴(1개)이 충분히 안 잡히면 None.

    프론트는 최소 5개를 요구하지만 서버는 초당 1장이라 3초 보정에 4장쯤 모이므로 `min_samples` 를 설정으로 받는다.
    """
    faces = [s for s in samples if s.face_count == 1 and s.yaw is not None and s.pitch is not None]
    if len(faces) < max(min_samples, len(samples) * min_face_ratio):
        return None
    shoulders = [s.shoulders for s in samples if s.shoulders is not None]
    heights = [h for h in (face_height(s) for s in faces) if h is not None]
    return WebcamBaseline(
        tilt_deg=statistics.median(s.tilt_deg for s in shoulders) if shoulders else 0.0,
        face_height=statistics.median(heights) if heights else None,
        yaw=statistics.median(s.yaw for s in faces),
        pitch=statistics.median(s.pitch for s in faces),
        gaze_x=statistics.median(s.gaze_x or 0.0 for s in faces),
        gaze_y=statistics.median(s.gaze_y or 0.0 for s in faces),
        shoulders=(
            Shoulders(
                cx=statistics.median(s.cx for s in shoulders),
                cy=statistics.median(s.cy for s in shoulders),
                width=statistics.median(s.width for s in shoulders),
            )
            if len(shoulders) >= len(samples) * 0.5
            else None
        ),
    )
