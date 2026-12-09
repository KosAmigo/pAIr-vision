"""웹캠 규칙 판정 (프론트 `core/pcRules.ts` 포팅): 보정 자세 대비 차이로 조건을 만든다.

조건 키 = 규칙 라벨: no_face multi_face head_turn head_down gaze_away torso_shift torso_turn.
조건이 일정 시간 이어지면 이벤트로 만드는 부분은 `rules/objects.py` 의 ObjectRuleEngine 을 재사용한다.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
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
    # 서버에만 있는 값: 폭 비율이 이보다 작으면 기울기 변화 없이도 몸돌림. 어깨선이 수평인 채로 돌리는 경우.
    # torso_width_min 이하여야 한다. 기본값은 보수적으로 낮게, 실측 값은 설정 파일에 둔다
    torso_width_turn: float = 0.6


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


# 측정값 이름 -> 그 값으로 판정하는 조건들. 같은 묶음은 함께 잡히고 함께 없어진다(얼굴·눈·어깨).
HEAD_MEASURES = ("d_yaw", "d_pitch")
GAZE_MEASURES = ("d_gaze_x", "d_gaze_y")
SHIFT_MEASURES = ("shift",)
TURN_MEASURES = ("width_ratio", "d_tilt")


def webcam_measures(f: WebcamFeatures, b: WebcamBaseline, t: WebcamThresholds) -> dict[str, float]:
    """보정 자세 대비 차이값. 이번 프레임에서 잴 수 없는 값(얼굴·눈·어깨가 안 잡힘)은 넣지 않는다."""
    m: dict[str, float] = {}
    if f.face_count >= 1 and f.yaw is not None and f.pitch is not None:
        m["d_yaw"] = angle_diff(f.yaw, b.yaw)
        m["d_pitch"] = angle_diff(f.pitch, b.pitch)
    eyes_open = (f.blink if f.blink is not None else 0.0) < t.blink_ignore
    if f.face_count >= 1 and eyes_open and f.gaze_x is not None and f.gaze_y is not None:
        m["d_gaze_x"] = f.gaze_x - b.gaze_x
        m["d_gaze_y"] = f.gaze_y - b.gaze_y
    # 어깨가 안 잡힌 프레임은 '몸 이동'이 아니라 판정 불가다(포즈 모델이 한 장 놓친 것). 자리 이탈은 no_face 가 잡는다.
    if b.shoulders is not None and f.shoulders is not None:
        m["shift"] = math.hypot(f.shoulders.cx - b.shoulders.cx, f.shoulders.cy - b.shoulders.cy)
        # 몸돌림은 얼굴 크기로 정규화한 어깨 폭 비율로만 본다(거리 변화는 무시). 얼굴 기준이 없으면 판정하지 않는다.
        ratio = normalized_shoulder_ratio(f, b)
        if ratio is not None:
            m["width_ratio"] = ratio
            m["d_tilt"] = f.shoulders.tilt_deg - b.tilt_deg
    return m


def conditions_from_measures(
    face_count: int, m: Mapping[str, float], t: WebcamThresholds, release: Mapping[str, float] | None = None
) -> dict[str, bool]:
    """차이값으로 조건을 만든다. release: 라벨 -> 임계값에 곱할 비율(켜져 있던 조건을 끄는 기준, 없으면 1)."""
    k = dict(release or {})
    cond = {"no_face": face_count == 0, "multi_face": face_count > 1}
    if "d_yaw" in m:
        r = k.get("head_turn", 1.0)
        cond["head_turn"] = abs(m["d_yaw"]) > t.yaw_deg * r or m["d_pitch"] < -t.pitch_up_deg * r
        cond["head_down"] = m["d_pitch"] > t.pitch_down_deg * k.get("head_down", 1.0)
    if "d_gaze_x" in m:
        r = k.get("gaze_away", 1.0)
        cond["gaze_away"] = abs(m["d_gaze_x"]) > t.gaze_x * r or m["d_gaze_y"] > t.gaze_down * r
    if "shift" in m:
        cond["torso_shift"] = m["shift"] > t.torso_shift * k.get("torso_shift", 1.0)
    if "width_ratio" in m:
        # 폭 변화(스케일 보정 뒤)와 어깨선 좌우 비대칭이 함께이면 몸돌림. 끄는 기준은 기울기에만 둔다.
        # 폭이 torso_width_turn 보다 더 좁아지면 기울기 없이도 몸돌림(어깨선이 수평인 채로 돌린 경우)
        width_off = m["width_ratio"] < t.torso_width_min or m["width_ratio"] > t.torso_width_max
        tilted = abs(m["d_tilt"]) > t.torso_tilt_deg * k.get("torso_turn", 1.0)
        cond["torso_turn"] = (width_off and tilted) or m["width_ratio"] < t.torso_width_turn
    return cond


def webcam_conditions(f: WebcamFeatures, b: WebcamBaseline, t: WebcamThresholds) -> dict[str, bool]:
    """한 프레임만 보고 판정(흔들림 줄이기 없음). 판정할 수 없는 조건은 키가 없다."""
    return conditions_from_measures(f.face_count, webcam_measures(f, b, t), t)


class WebcamConditionTracker:
    """응시자 한 명의 웹캠 조건 판정기: 한 장씩 튀는 값과 기준값 근처 깜빡임을 줄인다.

    - 각도·어깨 차이값은 최근 `smooth_frames` 장의 중앙값으로 판정한다. 값이 안 잡힌 프레임이 오면 그 묶음의
      기록을 비운다(사라지기 전 값을 다시 쓰지 않는다).
    - 켜진 조건은 임계값 x `release_ratio` 아래로 내려와야 꺼진다.
    """

    _GROUPS = (HEAD_MEASURES, GAZE_MEASURES, SHIFT_MEASURES, TURN_MEASURES)

    def __init__(self, baseline: WebcamBaseline, thresholds: WebcamThresholds, *, smooth_frames: int, release_ratio: float) -> None:
        self.baseline, self.thresholds, self.release_ratio = baseline, thresholds, release_ratio
        self._history: dict[str, deque[float]] = {
            name: deque(maxlen=smooth_frames) for group in self._GROUPS for name in group
        }
        self._active: frozenset[str] = frozenset()

    def update(self, f: WebcamFeatures) -> dict[str, bool]:
        raw = webcam_measures(f, self.baseline, self.thresholds)
        smoothed: dict[str, float] = {}
        for group in self._GROUPS:
            if group[0] not in raw:
                for name in group:
                    self._history[name].clear()
                continue
            for name in group:
                self._history[name].append(raw[name])
                smoothed[name] = statistics.median(self._history[name])
        release = {label: self.release_ratio for label in self._active}
        cond = conditions_from_measures(f.face_count, smoothed, self.thresholds, release)
        self._active = frozenset(label for label, on in cond.items() if on)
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
