"""웹캠 증거사진용 좌표(detail.faces · detail.shoulders) 시험: 얼굴 박스·귀 계산, 이벤트 구간 모으기·상한·reset, 콜백 본문.

모델 없이 돈다. RTMW 계산은 numpy 가 있을 때만(rtmw_features 와 같은 조건).
"""

import itertools
from types import SimpleNamespace

import pytest

from pair_vision.evidence.events import build_callback_event
from pair_vision.models.base import Detection, FaceDet, WebcamFeatures
from pair_vision.models.fake import WEBCAM_STATES
from pair_vision.models.webcam_features import faces_from_landmarks, webcam_features
from pair_vision.rules.config import ObjectRule
from pair_vision.rules.objects import MAX_EVENT_FRAMES, ObjectRuleEngine
from pair_vision.session.session import Session

# --- MediaPipe: 얼굴 랜드마크 -> 얼굴 박스, 포즈 귀 ---


def lm(x, y, visibility=None):
    return SimpleNamespace(x=x, y=y, visibility=visibility) if visibility is not None else SimpleNamespace(x=x, y=y)


def face_landmarks(x0, y0, x1, y1):
    """네 모서리와 가운데 점(박스 계산은 min/max 만 본다)."""
    return [lm(x0, y0), lm(x1, y0), lm(x0, y1), lm(x1, y1), lm((x0 + x1) / 2, (y0 + y1) / 2)]


def pose(nose=(0.5, 0.5), left_ear=(0.44, 0.5), right_ear=(0.56, 0.5), ear_visibility=0.9):
    lms = [lm(0.0, 0.0, 0.0) for _ in range(13)]
    lms[0] = lm(*nose, 0.95)
    lms[7] = lm(*left_ear, ear_visibility)
    lms[8] = lm(*right_ear, ear_visibility)
    return lms


IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_face_box_is_landmark_extent_with_margin():
    faces = faces_from_landmarks([face_landmarks(0.4, 0.3, 0.6, 0.7)], [IDENTITY], None)
    assert len(faces) == 1
    f = faces[0]
    # 가로 0.2·세로 0.4 의 10% 여백
    assert (f.x0, f.y0, f.x1, f.y1) == pytest.approx((0.38, 0.26, 0.62, 0.74))
    assert f.yaw == pytest.approx(0.0, abs=1e-6) and f.pitch == pytest.approx(0.0, abs=1e-6)


def test_face_box_is_clamped_to_frame():
    f = faces_from_landmarks([face_landmarks(0.0, 0.0, 0.2, 0.2)], [], None)[0]
    assert (f.x0, f.y0) == (0.0, 0.0) and f.yaw is None  # 행렬이 없으면 각도는 None


def test_ears_come_from_pose_and_belong_to_the_face_around_the_nose():
    faces = faces_from_landmarks(
        [face_landmarks(0.1, 0.3, 0.3, 0.7), face_landmarks(0.4, 0.3, 0.6, 0.7)], [IDENTITY, IDENTITY], pose(),
    )
    assert faces[0].left_ear is None and faces[0].right_ear is None  # 코가 이 얼굴 밖이라 귀를 붙이지 않는다
    assert faces[1].left_ear == pytest.approx((0.44, 0.5)) and faces[1].right_ear == pytest.approx((0.56, 0.5))


def test_ears_are_none_when_not_visible_or_pose_missing():
    f = faces_from_landmarks([face_landmarks(0.4, 0.3, 0.6, 0.7)], [IDENTITY], pose(ear_visibility=0.2))[0]
    assert f.left_ear is None and f.right_ear is None
    f = faces_from_landmarks([face_landmarks(0.4, 0.3, 0.6, 0.7)], [IDENTITY], None)[0]
    assert f.left_ear is None and f.right_ear is None
    outside = pose(left_ear=(1.4, 0.5))  # 프레임 밖으로 추정된 귀는 쓰지 않는다
    f = faces_from_landmarks([face_landmarks(0.4, 0.3, 0.6, 0.7)], [IDENTITY], outside)[0]
    assert f.left_ear is None and f.right_ear is not None


def test_at_most_three_faces_and_webcam_features_carries_them():
    many = [face_landmarks(0.1 * i, 0.3, 0.1 * i + 0.08, 0.6) for i in range(5)]
    assert len(faces_from_landmarks(many, [], None)) == 3
    f = webcam_features(2, IDENTITY, None, None, face_landmarks=many[:2])
    assert f.face_count == 2 and len(f.faces) == 2
    assert webcam_features(0, None, None, None).faces == ()  # 기존 호출 방식은 그대로


# --- 규칙 엔진: 구간 동안 모으기·상한·reset ---
RULE = ObjectRule(min_ms=2000, gap_ms=3000, cooldown_ms=0)


def engine():
    return ObjectRuleEngine({"head_turn": RULE}, {"head_turn": "HEAD_TURN"}, with_boxes=False)


def face_item(t):
    return {"recvMs": t, "x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.3, "yaw": 1.0, "pitch": 2.0,
            "leftEar": None, "rightEar": None}


def feed_frames(e, times):
    out = []
    for t in times:
        out += e.feed(t, {"head_turn": 1.0}, extras={"head_turn": {"faces": [face_item(t)]}})
    return out


def test_webcam_event_has_extras_and_no_boxes_key():
    events = feed_frames(engine(), [0, 1000, 2000])
    detail = events[0].detail
    assert "boxes" not in detail
    assert [f["recvMs"] for f in detail["faces"]] == [0, 1000, 2000]


def test_extras_thinned_evenly_to_the_frame_cap():
    e = engine()
    feed_frames(e, [i * 1000 for i in range(60)])
    (final,) = e.flush()
    times = [f["recvMs"] for f in final.detail["faces"]]
    assert len(times) == MAX_EVENT_FRAMES
    assert times[0] == 0 and times[-1] == 59_000 and times == sorted(times)
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert max(gaps) - min(gaps) <= 2000  # 균등 간격


def test_faces_per_frame_stay_together_when_thinning():
    e = engine()
    for t in range(0, 40_000, 1000):
        e.feed(t, {"head_turn": 1.0}, extras={"head_turn": {"faces": [face_item(t), face_item(t)]}})
    (final,) = e.flush()
    assert len(final.detail["faces"]) == MAX_EVENT_FRAMES * 2  # 한 프레임의 얼굴은 같이 남거나 같이 빠진다


def test_extras_cleared_after_event_closes():
    e = engine()
    feed_frames(e, [0, 1000, 2000])
    feed_frames(e, [20_000, 21_000, 22_000])  # gap_ms 를 넘겨 새 구간
    (ev,) = [x for x in e.flush()]
    assert [f["recvMs"] for f in ev.detail["faces"]] == [20_000, 21_000, 22_000]


def test_frames_without_extras_are_fine():
    e = engine()
    for t in (0, 1000, 2000):
        e.feed(t, {"head_turn": 1.0})
    (final,) = e.flush()
    assert "faces" not in final.detail


# --- 세션: 웹캠 이벤트 detail ---
def det(t, name="FRONT", webcam=None):
    return Detection("K", "webcam", 1, t, webcam=webcam or WEBCAM_STATES[name])


def calibrated(rules):
    s = Session("K", "exam", 0, rules.profile("default"))
    for t in range(0, 4000, 1000):
        s.on_detection(det(t))
    assert s.calibration == "done"
    return s


FACE = FaceDet(0.4, 0.3, 0.6, 0.7, 40.0, 0.0, (0.38, 0.5), None)


def run_state(rules, base: WebcamFeatures, seconds=4, start=4000):
    s = calibrated(rules)
    events = []
    for k in range(seconds + 1):
        webcam = WebcamFeatures(**{**base.__dict__, "faces": (FACE,)})
        events += s.on_detection(det(start + k * 1000, webcam=webcam)).events
    return events


def test_head_turn_event_carries_faces(rules):
    events = run_state(rules, WEBCAM_STATES["HEAD_TURN"])
    ev = next(e for e in events if e.type == "HEAD_TURN")
    assert "boxes" not in ev.detail and "shoulders" not in ev.detail
    face = ev.detail["faces"][0]
    assert face == {"recvMs": 4000, "x0": 0.4, "y0": 0.3, "x1": 0.6, "y1": 0.7, "yaw": 40.0, "pitch": 0.0,
                    "leftEar": {"x": 0.38, "y": 0.5}, "rightEar": None}


def test_torso_event_carries_shoulders_not_faces(rules):
    events = run_state(rules, WEBCAM_STATES["TORSO_SHIFT"])
    ev = next(e for e in events if e.type == "TORSO_SHIFT")
    assert "faces" not in ev.detail
    assert ev.detail["shoulders"][0] == {"recvMs": 4000, "cx": 0.75, "cy": 0.7, "width": 0.4}


def test_multi_face_event_carries_every_face_of_the_frame(rules):
    two = (FACE, FaceDet(0.1, 0.3, 0.2, 0.5))
    s = calibrated(rules)
    events = []
    for k in range(3):
        webcam = WebcamFeatures(**{**WEBCAM_STATES["MULTI_FACE"].__dict__, "faces": two})
        events += s.on_detection(det(4000 + k * 1000, webcam=webcam)).events
    ev = next(e for e in events if e.type == "MULTI_FACE")
    assert [f["recvMs"] for f in ev.detail["faces"]] == [4000, 4000, 5000, 5000, 6000, 6000][: len(ev.detail["faces"])]
    assert len(ev.detail["faces"]) % 2 == 0 and ev.detail["faces"][1]["x0"] == 0.1


def test_no_face_event_has_neither(rules):
    events = run_state(rules, WEBCAM_STATES["NO_FACE"])
    ev = next(e for e in events if e.type == "NO_FACE")
    assert "faces" not in ev.detail and "shoulders" not in ev.detail and "boxes" not in ev.detail


def test_callback_body_carries_faces(rules):
    events = run_state(rules, WEBCAM_STATES["HEAD_TURN"])
    ev = next(e for e in events if e.type == "HEAD_TURN")
    body = build_callback_event("K" * 22, ev, rules.version)
    assert body["detail"]["faces"][0]["x1"] == 0.6 and body["source"] == "PC_CAM"
