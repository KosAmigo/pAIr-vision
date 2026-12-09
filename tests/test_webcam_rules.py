"""웹캠 규칙(프론트 pcRules.ts 포팅) 시험: 조건 판정, 보정, 이벤트, 특징값 변환. 모델 없이 돈다."""

import math
from types import SimpleNamespace

import pytest

from pair_vision.evidence.events import SOURCE_BY_TYPE
from pair_vision.models.base import Detection, FaceDet, Shoulders, WebcamFeatures, shoulder_tilt_deg
from pair_vision.models.fake import WEBCAM_STATES
from pair_vision.models.webcam_features import (
    gaze_from_blendshapes,
    head_pose_from_matrix,
    shoulders_from_pose,
    webcam_features,
)
from pair_vision.rules.config import parse_rules
from pair_vision.rules.webcam import (
    WebcamBaseline,
    WebcamConditionTracker,
    WebcamThresholds,
    angle_diff,
    build_baseline,
    conditions_from_measures,
    webcam_conditions,
)
from pair_vision.session.session import Session

T = WebcamThresholds()
SH = Shoulders(0.5, 0.7, 0.4)
FACE_H = 0.25  # 보정 때 얼굴 박스 높이
BASE = WebcamBaseline(yaw=2.0, pitch=5.0, gaze_x=0.0, gaze_y=0.0, shoulders=SH, face_height=FACE_H)


def face(height: float = FACE_H) -> tuple[FaceDet, ...]:
    return (FaceDet(0.4, 0.3, 0.6, 0.3 + height),)


def feat(**over):
    d = dict(face_count=1, yaw=2.0, pitch=5.0, gaze_x=0.0, gaze_y=0.0, blink=0.0, shoulders=SH, faces=face())
    d.update(over)
    return WebcamFeatures(**d)


def scaled(k: float) -> WebcamFeatures:
    """카메라에 가까워지면(k>1) 어깨와 얼굴이 같은 배율로 커진다. 어깨 중심은 그대로 둔다."""
    return feat(shoulders=Shoulders(SH.cx, SH.cy, SH.width * k), faces=face(FACE_H * k))


def test_front_pose_has_no_active_condition():
    assert not any(webcam_conditions(feat(), BASE, T).values())


@pytest.mark.parametrize(
    ("over", "label"),
    [
        ({"face_count": 0}, "no_face"),
        ({"face_count": 2}, "multi_face"),
        ({"yaw": 40.0}, "head_turn"),
        ({"pitch": -20.0}, "head_turn"),  # 고개를 20도 넘게 듦
        ({"pitch": 40.0}, "head_down"),
        ({"gaze_x": 0.6}, "gaze_away"),
        ({"gaze_y": 0.6}, "gaze_away"),
        ({"shoulders": Shoulders(0.7, 0.7, 0.4)}, "torso_shift"),
        ({"shoulders": Shoulders(0.5, 0.7, 0.2, tilt_deg=8.0)}, "torso_turn"),  # 얼굴 크기는 그대로, 어깨만 절반 + 기울기 변화
        ({"shoulders": Shoulders(0.5, 0.7, 0.6, tilt_deg=-8.0)}, "torso_turn"),
    ],
)
def test_each_condition_triggers(over, label):
    assert webcam_conditions(feat(**over), BASE, T)[label] is True


@pytest.mark.parametrize("k", [0.5, 0.6, 0.8, 1.25, 1.5, 2.0])
def test_moving_closer_or_farther_is_not_torso_turn(k):
    # 거리 변화만으로는 어깨 폭 비율이 크게 변해도(0.5~2배) 몸돌림이 아니다
    assert webcam_conditions(scaled(k), BASE, T)["torso_turn"] is False


def test_real_rotation_is_caught_even_when_also_moving_closer():
    # 가까이 오면서(1.5배) 어깨만 절반으로 좁아짐 -> 정규화 비율 0.5 -> 몸돌림
    f = feat(shoulders=Shoulders(SH.cx, SH.cy, SH.width * 1.5 * 0.5, tilt_deg=8.0), faces=face(FACE_H * 1.5))
    assert webcam_conditions(f, BASE, T)["torso_turn"] is True


def test_width_change_without_shoulder_asymmetry_is_not_torso_turn():
    # 폭이 조금(폭만 인정 기준과 torso_width_min 사이) 줄고 어깨선 기울기 변화가 임계값(4도) 이하면 몸돌림이 아니다.
    # 경계: 4도는 아니고 5도는 맞다
    w = SH.width * (T.torso_width_turn + T.torso_width_min) / 2
    narrow = Shoulders(SH.cx, SH.cy, w)
    assert webcam_conditions(feat(shoulders=narrow), BASE, T)["torso_turn"] is False
    assert webcam_conditions(feat(shoulders=Shoulders(SH.cx, SH.cy, w, tilt_deg=4.0)), BASE, T)["torso_turn"] is False
    assert webcam_conditions(feat(shoulders=Shoulders(SH.cx, SH.cy, w, tilt_deg=5.0)), BASE, T)["torso_turn"] is True


def test_much_narrower_shoulders_alone_are_torso_turn():
    # 어깨선이 거의 수평인 채로 돌리면 기울기 변화가 없다. 폭이 torso_width_turn 아래면 기울기 없이도 몸돌림이다
    below = Shoulders(SH.cx, SH.cy, SH.width * (T.torso_width_turn - 0.01))
    above = Shoulders(SH.cx, SH.cy, SH.width * (T.torso_width_turn + 0.01))
    assert webcam_conditions(feat(shoulders=below), BASE, T)["torso_turn"] is True
    assert webcam_conditions(feat(shoulders=above), BASE, T)["torso_turn"] is False


def test_wider_shoulders_alone_are_not_torso_turn():
    # 넓어지는 쪽은 폭만으로 인정하지 않는다(몸을 돌리면 좁아진다)
    wide = Shoulders(SH.cx, SH.cy, SH.width * (T.torso_width_max + 0.2))
    assert webcam_conditions(feat(shoulders=wide), BASE, T)["torso_turn"] is False


def test_tilt_is_compared_with_baseline_tilt():
    base = WebcamBaseline(yaw=2.0, pitch=5.0, gaze_x=0.0, gaze_y=0.0, shoulders=SH, tilt_deg=6.0, face_height=FACE_H)
    # 처음부터 6도 기울어 있었다. 폭은 기울기가 필요한 범위(torso_width_turn~torso_width_min)에서 본다
    narrow = Shoulders(SH.cx, SH.cy, SH.width * (T.torso_width_turn + T.torso_width_min) / 2, tilt_deg=6.0)
    assert webcam_conditions(feat(shoulders=narrow), base, T)["torso_turn"] is False


def test_shoulder_tilt_deg_is_independent_of_which_side_is_which():
    assert shoulder_tilt_deg(0.4, 0.7, 0.6, 0.7) == 0
    assert shoulder_tilt_deg(0.6, 0.8, 0.4, 0.7) == pytest.approx(shoulder_tilt_deg(0.4, 0.7, 0.6, 0.8))
    assert shoulder_tilt_deg(0.4, 0.7, 0.6, 0.8) > 0  # 화면 오른쪽이 아래


def test_torso_turn_is_not_judged_without_face_scale():
    # 얼굴 박스가 없으면(스케일 기준 없음) 어깨 폭만으로 추측하지 않는다
    cond = webcam_conditions(feat(faces=(), shoulders=Shoulders(0.5, 0.7, 0.2)), BASE, T)
    assert "torso_turn" not in cond
    no_base = WebcamBaseline(yaw=2.0, pitch=5.0, gaze_x=0.0, gaze_y=0.0, shoulders=SH)
    assert "torso_turn" not in webcam_conditions(feat(shoulders=Shoulders(0.5, 0.7, 0.2)), no_base, T)


def test_blink_suppresses_gaze_and_no_face_has_no_head_conditions():
    assert "gaze_away" not in webcam_conditions(feat(gaze_x=0.9, blink=0.8), BASE, T)
    cond = webcam_conditions(feat(face_count=0, yaw=None, pitch=None), BASE, T)
    assert "head_turn" not in cond and cond["no_face"]


def test_angle_diff_wraps():
    assert angle_diff(179, -179) == -2
    assert angle_diff(-179, 179) == 2


def test_baseline_median_and_rejects_poor_samples():
    samples = [feat(yaw=y) for y in (1.0, 3.0, 2.0, 100.0)]
    b = build_baseline(samples, min_samples=3)
    assert b is not None and b.yaw == 2.5 and b.shoulders == SH
    assert build_baseline([feat(), feat(face_count=0, yaw=None, pitch=None)], min_samples=3) is None
    assert build_baseline([feat(), feat(), feat(face_count=2)], min_samples=3) is None  # 정면 1얼굴 3개 미만
    no_sh = build_baseline([feat(shoulders=None)] * 4, min_samples=3)
    assert no_sh is not None and no_sh.shoulders is None
    assert b.face_height == pytest.approx(FACE_H) and b.tilt_deg == 0.0


def test_head_pose_from_identity_and_rotation():
    ident = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert head_pose_from_matrix(ident) == (0.0, 0.0, 0.0)
    a = math.radians(30)  # x축 회전 30도: pitch 30 (프론트와 같은 식: atan2(r21, r22))
    pitch_m = [[1, 0, 0, 0], [0, math.cos(a), -math.sin(a), 0], [0, math.sin(a), math.cos(a), 0], [0, 0, 0, 1]]
    yaw, pitch, _ = head_pose_from_matrix(pitch_m)
    assert round(pitch) == 30 and round(yaw) == 0
    yaw_m = [[math.cos(a), 0, math.sin(a), 0], [0, 1, 0, 0], [-math.sin(a), 0, math.cos(a), 0], [0, 0, 0, 1]]
    assert round(head_pose_from_matrix(yaw_m)[0]) == 30  # asin(-r20) = asin(sin a)


def test_gaze_from_blendshapes_directions():
    right = {"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.8}
    gx, gy, blink = gaze_from_blendshapes(right)
    assert gx == pytest.approx(0.8) and gy == 0 and blink == 0
    down = gaze_from_blendshapes({"eyeLookDownLeft": 0.6, "eyeLookDownRight": 0.4, "eyeBlinkLeft": 1.0})
    assert down[1] == pytest.approx(0.5) and down[2] == pytest.approx(0.5)


def test_shoulders_need_both_visible_inside_frame():
    lms = [SimpleNamespace(x=0.0, y=0.0, visibility=1.0) for _ in range(13)]
    lms[11] = SimpleNamespace(x=0.4, y=0.7, visibility=0.9)
    lms[12] = SimpleNamespace(x=0.6, y=0.7, visibility=0.9)
    sh = shoulders_from_pose(lms)
    assert sh is not None and sh.cx == pytest.approx(0.5) and sh.width == pytest.approx(0.2)
    lms[12] = SimpleNamespace(x=0.6, y=0.7, visibility=0.2)
    assert shoulders_from_pose(lms) is None
    assert shoulders_from_pose(None) is None and shoulders_from_pose(lms[:5]) is None


def test_webcam_features_without_face_skips_head_and_gaze():
    f = webcam_features(0, [[1, 0, 0, 0]] * 4, {"eyeBlinkLeft": 1.0}, None)
    assert f.face_count == 0 and f.yaw is None and f.gaze_x is None and f.shoulders is None


# --- 세션: 보정 -> 이벤트 ---
def det(t, name="FRONT"):
    return Detection("K", "webcam", 1, t, webcam=WEBCAM_STATES[name])


def exam(rules):
    return Session("K", "exam", 0, rules.profile("default"))


def calibrate(s, start=0):
    for t in range(start, start + 4000, 1000):
        s.on_detection(det(t))
    assert s.calibration == "done"
    return start + 4000


def test_calibration_completes_with_front_faces_and_events_follow(rules):
    s = exam(rules)
    assert s.on_detection(det(0)).events == [] and s.calibration == "pending"
    t = calibrate(s)
    events = []
    for k in range(4):  # 얼굴 없음 3초 -> NO_FACE(2초 이상)
        events += s.on_detection(det(t + k * 1000, "NO_FACE")).events
    assert [(e.type, e.final) for e in events] == [("NO_FACE", False)]
    assert SOURCE_BY_TYPE["NO_FACE"] == "PC_CAM"
    closing = s.on_detection(det(t + 10000)).events  # 정상으로 돌아와 끊김 허용을 넘김 -> final
    assert [(e.type, e.final) for e in closing] == [("NO_FACE", True)]
    assert s.end() == []


@pytest.mark.parametrize(
    ("state", "etype", "seconds"),
    [("MULTI_FACE", "MULTI_FACE", 2), ("HEAD_TURN", "HEAD_TURN", 3), ("HEAD_DOWN", "HEAD_DOWN", 6),
     ("TORSO_SHIFT", "TORSO_SHIFT", 3), ("TORSO_TURN", "TORSO_TURN", 3)],
)
def test_each_rule_fires_after_its_duration(rules, state, etype, seconds):
    s = exam(rules)
    t = calibrate(s)
    events = []
    for k in range(seconds + 1):
        events += s.on_detection(det(t + k * 1000, state)).events
    assert etype in [e.type for e in events]


def test_gaze_away_is_disabled_by_default_but_can_be_enabled(rules):
    assert "gaze_away" not in rules.profile("default").webcam.rules
    s = exam(rules)
    t = calibrate(s)
    assert all(s.on_detection(det(t + k * 1000, "GAZE_AWAY")).events == [] for k in range(8))
    on = parse_rules({"version": "v", "profiles": {"default": {"webcam": {"rules": {"gaze_away": {"enabled": True}}}}}})
    s2 = Session("K", "exam", 0, on.profile("default"))
    t2 = calibrate(s2)
    events = []
    for k in range(7):
        events += s2.on_detection(det(t2 + k * 1000, "GAZE_AWAY")).events
    assert [e.type for e in events] == ["GAZE_AWAY"]


def test_no_event_before_duration_and_none_in_check_mode(rules):
    s = exam(rules)
    t = calibrate(s)
    assert s.on_detection(det(t, "HEAD_DOWN")).events == []
    assert s.on_detection(det(t + 1000, "HEAD_DOWN")).events == []  # 5초 전
    check = Session("K", "check", 0, rules.profile("default"))
    assert all(check.on_detection(det(i * 1000, "NO_FACE")).events == [] for i in range(10))


def test_calibration_retries_when_no_front_face(rules):
    s = exam(rules)
    for t in range(0, 5000, 1000):
        s.on_detection(det(t, "NO_FACE"))
    assert s.calibration == "pending"  # 정면 얼굴이 안 잡히면 끝내지 않고 다시 모은다
    calibrate(s, start=5000)


def test_frames_without_features_never_count_as_anomaly(rules):
    s = exam(rules)
    t = calibrate(s)
    blank = Detection("K", "webcam", 1, t + 1000)  # 웹캠 모델이 없는 프레임
    assert all(s.on_detection(Detection("K", "webcam", 1, t + i * 1000)).events == [] for i in range(10))
    assert blank.webcam is None


def test_recalibrate_resets_webcam_state(rules):
    s = exam(rules)
    t = calibrate(s)
    for k in range(3):
        s.on_detection(det(t + k * 1000, "NO_FACE"))
    s.recalibrate()
    assert s.calibration == "pending" and s.end() == []


def test_webcam_rule_config_validation():
    base = {"version": "v", "profiles": {"default": {}}}
    with pytest.raises(ValueError, match="알 수 없는"):
        parse_rules({"version": "v", "profiles": {"default": {"webcam": {"rules": {"cat": {}}}}}})
    with pytest.raises(ValueError, match="yaw_deg"):
        parse_rules({"version": "v", "profiles": {"default": {"webcam": {"thresholds": {"yaw_deg": 0}}}}})
    assert parse_rules(base).profile("default").webcam.rules["head_down"].min_ms == 5000


def test_missing_shoulders_are_unknown_not_torso_shift():
    # 포즈 모델이 어깨를 한 장 놓친 것은 '몸 이동'이 아니라 판정 불가다
    cond = webcam_conditions(feat(shoulders=None), BASE, T)
    assert "torso_shift" not in cond and "torso_turn" not in cond


def tracker(**over):
    kw = {"smooth_frames": 3, "release_ratio": 0.8, **over}
    return WebcamConditionTracker(BASE, T, **kw)


def test_single_spike_frame_is_smoothed_out():
    tr = tracker()
    assert tr.update(feat())["head_turn"] is False
    assert tr.update(feat())["head_turn"] is False
    assert tr.update(feat(yaw=60.0))["head_turn"] is False  # 3장 중앙값은 정면
    assert tr.update(feat())["head_turn"] is False


def test_sustained_turn_activates_after_median_moves():
    tr = tracker()
    tr.update(feat())
    assert tr.update(feat(yaw=40.0))["head_turn"] is False  # [0, 38] 중앙값 19도
    assert tr.update(feat(yaw=40.0))["head_turn"] is True


def test_hysteresis_keeps_active_until_below_release_threshold():
    # 켜는 기준 25도, 끄는 기준 25 x 0.8 = 20도 (기준 자세 yaw 2도 대비 차이)
    tr = tracker(smooth_frames=1)
    assert tr.update(feat(yaw=2.0 + 22))["head_turn"] is False  # 꺼져 있으면 22도로는 안 켜진다
    assert tr.update(feat(yaw=2.0 + 30))["head_turn"] is True
    assert tr.update(feat(yaw=2.0 + 22))["head_turn"] is True  # 켜져 있으면 20도 아래로 내려와야 꺼진다
    assert tr.update(feat(yaw=2.0 + 18))["head_turn"] is False


def test_history_resets_when_face_disappears():
    tr = tracker()
    tr.update(feat(yaw=60.0))
    tr.update(feat(yaw=60.0))
    cond = tr.update(feat(face_count=0, yaw=None, pitch=None))
    assert "head_turn" not in cond
    assert tr.update(feat())["head_turn"] is False  # 얼굴 없기 전 값은 다시 쓰지 않는다


def test_tracker_matches_pure_conditions_without_smoothing_or_hysteresis():
    tr = tracker(smooth_frames=1, release_ratio=1.0)
    for f in (feat(), feat(yaw=40.0), feat(pitch=40.0), feat(shoulders=Shoulders(0.7, 0.7, 0.4)), feat(face_count=2)):
        assert tr.update(f) == webcam_conditions(f, BASE, T)


def test_session_flicker_between_front_and_turn_makes_no_event(rules):
    # 정면과 고개 돌림이 1초씩 번갈아 오면(모델 흔들림) 예전엔 HEAD_TURN 이 났다
    s = exam(rules)
    t = calibrate(s)
    events = []
    for k in range(20):
        events += s.on_detection(det(t + k * 1000, "HEAD_TURN" if k % 2 else "FRONT")).events
    assert events == []


def test_session_missing_shoulders_make_no_torso_event(rules):
    s = exam(rules)
    t = calibrate(s)
    events = []
    for k in range(10):
        events += s.on_detection(det(t + k * 1000, "NO_SHOULDERS")).events
    assert events == []


def test_webcam_stability_config_validation():
    def parse(webcam):
        return parse_rules({"version": "v", "profiles": {"default": {"webcam": webcam}}}).profile("default").webcam

    d = parse({})
    assert (d.smooth_frames, d.release_ratio, d.min_ratio) == (3, 0.8, 0.8)
    assert all(r.min_ratio == 0.8 for r in d.rules.values())
    assert parse({"min_ratio": 0.6}).rules["head_turn"].min_ratio == 0.6
    for bad in ({"smooth_frames": 0}, {"smooth_frames": 1.5}, {"release_ratio": 0}, {"release_ratio": 1.2},
                {"min_ratio": 0}, {"min_ratio": 1.5}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            parse(bad)


# 2026-12-08 평가 사진 실측값(원본). 기본 설정 기준값이 몸돌림·몸이동은 잡고 몸을 안 움직인 사진은 넘기는지 본다.
MEASURED_TORSO = [
    # (사진, shift, width_ratio, d_tilt, 기대 라벨)
    ("person1 body_rotated", 0.015, 0.768, -3.613, "torso_turn"),
    ("person2 torso_turn_1", 0.024, 0.789, 3.346, "torso_turn"),
    ("person2 torso_turn_2 (기울기 없음)", 0.030, 0.719, -0.300, "torso_turn"),
    ("person2 torso_turn_2 가장 넓게 잡힌 변형", 0.030, 0.750, 0.300, "torso_turn"),
    ("person2 torso_shift_1", 0.120, 1.040, 17.654, "torso_shift"),
    ("몸 안 움직인 사진 최대 shift", 0.018, 1.0, 0.0, None),
    ("몸 안 움직인 사진 최소 폭 + 최대 기울기", 0.0, 0.971, 1.88, None),
    ("가림 변형: 기울기만 크게 튐", 0.0, 0.905, 5.25, None),
]


@pytest.mark.parametrize(("name", "shift", "ratio", "tilt", "label"), MEASURED_TORSO, ids=[m[0] for m in MEASURED_TORSO])
def test_default_torso_thresholds_against_measured_photos(rules, name, shift, ratio, tilt, label):
    t = rules.profile("default").webcam.thresholds
    cond = conditions_from_measures(1, {"shift": shift, "width_ratio": ratio, "d_tilt": tilt}, t)
    on = {k for k in ("torso_shift", "torso_turn") if cond[k]}
    assert on == ({label} if label else set())


def test_default_torso_release_stays_above_still_photos(rules):
    """켜진 조건이 꺼지는 기준(임계값 x release_ratio)도 몸 안 움직인 사진 값보다 위여야 한다."""
    w = rules.profile("default").webcam
    assert w.thresholds.torso_shift * w.release_ratio > 0.018
    assert w.thresholds.torso_tilt_deg * w.release_ratio > 1.88


def test_width_turn_must_not_exceed_width_min():
    with pytest.raises(ValueError, match="torso_width_turn"):
        parse_rules({"version": "v", "profiles": {"default": {"webcam": {"thresholds": {"torso_width_turn": 0.9, "torso_width_min": 0.85}}}}})
