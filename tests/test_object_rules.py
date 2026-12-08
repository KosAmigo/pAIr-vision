"""물체 규칙(TABLET·NOTE·SMARTWATCH·그림자 MANY_HANDS)과 규칙 설정 검증."""

import pytest

from pair_vision.evidence.events import SOURCE_BY_TYPE, build_callback_event
from pair_vision.models.base import Box, Detection, HandDet, ObjectDet
from pair_vision.rules.config import DEFAULT_OBJECT_RULES, ObjectRule, parse_rules
from pair_vision.rules.objects import ObjectRuleEngine
from pair_vision.session.session import Session


def engine(**over):
    rules = dict(DEFAULT_OBJECT_RULES)
    rules.update(over)
    return ObjectRuleEngine(rules)


def test_tablet_event_after_min_duration_sampled_every_3s():
    e = engine()
    out = []
    for t in range(0, 13000, 3000):  # 0·3·6·9·12초: Objects365 주기 샘플(3초)
        out += e.feed(t, {"tablet": 0.7})
    assert [(v.type, v.final, v.duration_ms) for v in out] == [("TABLET", False, 12000)]
    assert out[0].confidence == 0.7


def test_gap_longer_than_tolerance_restarts_count():
    e = engine()
    assert e.feed(0, {"tablet": 0.6}) == []
    assert e.feed(3000, {}) == []
    assert e.feed(10000, {"tablet": 0.6}) == []  # 10초 만에 다시 보임(끊김 허용 9초 초과) -> 새로 센다
    assert e.feed(16000, {"tablet": 0.6}) == []
    out = e.feed(22000, {"tablet": 0.6})
    assert len(out) == 1 and out[0].started_at_ms == 10000


def test_final_event_and_cooldown():
    e = engine(note=ObjectRule(min_ms=3000, gap_ms=2000, cooldown_ms=10000))
    out = []
    for t in range(0, 5000, 1000):
        out += e.feed(t, {"note": 0.5})
    out += e.feed(7000, {})  # 마지막으로 본 4000 + 2000 < 7000 -> 끊김
    assert [(v.final, v.duration_ms) for v in out] == [(False, 3000), (True, 4000)]
    # 쿨다운(끝난 4000 + 10000 = 14000) 안에서는 새 이벤트 없음
    again = []
    for t in range(8000, 13000, 1000):
        again += e.feed(t, {"note": 0.5})
    assert again == []


def test_flush_closes_running_event():
    e = engine(note=ObjectRule(min_ms=1000, gap_ms=2000, cooldown_ms=0))
    e.feed(0, {"note": 0.5})
    e.feed(1000, {"note": 0.9})
    out = e.flush()
    assert len(out) == 1 and out[0].final and out[0].detail["maxScore"] == 0.9


def test_out_of_order_frame_ignored():
    e = engine(note=ObjectRule(min_ms=1000, gap_ms=2000, cooldown_ms=0))
    e.feed(5000, {"note": 0.5})
    assert e.feed(4000, {"note": 0.5}) == []


def test_object_events_use_phone_cam_source():
    for t in ("TABLET", "NOTE", "SMARTWATCH"):
        assert SOURCE_BY_TYPE[t] == "PHONE_CAM"
    assert "MANY_HANDS" not in SOURCE_BY_TYPE  # 계약 밖 유형은 콜백으로 나가지 않는다


def test_callback_body_for_tablet(rules):
    e = engine(tablet=ObjectRule(min_ms=0, gap_ms=10000, cooldown_ms=0))
    ev = e.feed(1_764_000_000_000, {"tablet": 0.8})[0]
    body = build_callback_event("K" * 22, ev, rules.version)
    assert body["type"] == "TABLET" and body["source"] == "PHONE_CAM"
    assert body["rulesVersion"] == rules.version and body["confidence"] == 0.8


def phone_det(t, hands=2, objects=()):
    hs = tuple(HandDet("left", 0.3, 0.7) for _ in range(min(hands, 2)))
    return Detection(
        "K", "phone", 1, t, keyboard=Box(0.2, 0.5, 0.6, 0.9), mouse=Box(0.65, 0.6, 0.8, 0.8),
        hands=hs, objects=tuple(objects), hand_count=hands,
    )


def test_session_emits_tablet_in_exam_but_not_in_check(rules):
    profile = rules.profile("default")
    tablet = ObjectDet("tablet", 0.8, Box(0, 0, 0.2, 0.2))
    exam = Session("K", "exam", 0, profile)
    events = []
    for t in range(0, 13000, 3000):
        events += exam.on_detection(phone_det(t, objects=[tablet])).events
    assert [e.type for e in events] == ["TABLET"]
    check = Session("K", "check", 0, profile)
    assert all(check.on_detection(phone_det(t, objects=[tablet])).events == [] for t in range(0, 13000, 3000))


def test_three_hands_make_shadow_event_only_in_engine(rules):
    s = Session("K", "exam", 0, rules.profile("default"))
    events = []
    for t in range(0, 7000, 1000):
        events += s.on_detection(phone_det(t, hands=3)).events
    assert [e.type for e in events] == ["MANY_HANDS"]


def test_config_defaults_and_validation(rules):
    p = rules.profile("default")
    # Objects365 3초 주기(2026-12-03): 태블릿·스마트워치는 주기 3배의 끊김 허용, 표본 5·6번
    assert rules.models.obj365_interval_ms == 3000
    assert (p.objects["tablet"].min_ms, p.objects["tablet"].gap_ms) == (12000, 9000)
    assert (p.objects["smartwatch"].min_ms, p.objects["smartwatch"].gap_ms) == (15000, 9000)
    assert p.check.smartwatch_hold_ms == 9000
    assert (rules.models.tablet_threshold, rules.models.smartwatch_threshold, rules.models.phone_threshold) == (0.3, 0.5, 0.25)
    assert rules.version == "2026-12-08.4"
    assert rules.models.hand_threshold == 0.5 and rules.models.max_hands == 4
    base = {"version": "v", "profiles": {"default": {}}}
    with pytest.raises(ValueError, match="gap_ms"):
        parse_rules({**base, "models": {"obj365_interval_ms": 5000}})  # 기본 gap 9000 < 2*5000
    with pytest.raises(ValueError, match="smartwatch_hold_ms"):
        parse_rules({"version": "v", "profiles": {"default": {"check": {"smartwatch_hold_ms": 5000}}}})  # 5000 < 2*3000
    with pytest.raises(ValueError, match="obj365_interval_ms"):
        parse_rules({**base, "models": {"owl_interval_ms": 10000}})  # 옛 키는 조용히 무시하지 않고 막는다
    with pytest.raises(ValueError, match="알 수 없는"):
        parse_rules({"version": "v", "profiles": {"default": {"objects": {"cat": {}}}}})
    with pytest.raises(ValueError, match="tablet_threshold"):
        parse_rules({**base, "models": {"tablet_threshold": 1.5}})


def test_tablet_event_from_obj365_samples_every_three_seconds(rules):
    """Objects365 D-FINE 이 3초마다만 태블릿을 볼 때(사이 프레임은 물체 없음) 5번째 표본(12초)에서 이벤트가 난다."""
    s = Session("K", "exam", 0, rules.profile("default"))
    tablet = ObjectDet("tablet", 0.8, Box(0.1, 0.1, 0.4, 0.3))
    events = []
    for t in range(0, 16000, 1000):
        seen = t % 3000 == 0  # 0·3·6·9·12·15초에만 Objects365 결과
        events += s.on_detection(phone_det(t, objects=[tablet] if seen else [])).events
    assert [e.type for e in events] == ["TABLET"]
    assert events[0].duration_ms == 12000


def test_model_engine_flags_parse_and_validate():
    base = {"version": "v", "profiles": {"default": {}}}
    m = parse_rules(base).models
    assert (m.fp16, m.fast_preprocess, m.person_box_interval_ms) == (True, True, 3000)
    m = parse_rules({**base, "models": {"fp16": False, "fast_preprocess": False, "person_box_interval_ms": 0}}).models
    assert (m.fp16, m.fast_preprocess, m.person_box_interval_ms) == (False, False, 0)
    with pytest.raises(ValueError, match="fp16"):
        parse_rules({**base, "models": {"fp16": "yes"}})


# --- 증거사진용 박스(detail.boxes) ---

def box_engine():
    return engine(tablet=ObjectRule(min_ms=0, gap_ms=10000, cooldown_ms=0))


def test_event_detail_has_boxes_with_recv_ms_and_score():
    e = box_engine()
    ev = e.feed(1000, {"tablet": 0.8}, {"tablet": Box(0.1, 0.2, 0.3, 0.4)})[0]
    assert ev.detail["boxes"] == [{"recvMs": 1000, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "score": 0.8}]
    assert ev.detail["label"] == "tablet" and ev.detail["samples"] == 1 and ev.detail["maxScore"] == 0.8


def test_boxes_default_empty_when_none_given():
    ev = box_engine().feed(1000, {"tablet": 0.8})[0]
    assert ev.detail["boxes"] == []


def test_final_event_has_all_boxes_in_time_order():
    e = box_engine()
    first = e.feed(0, {"tablet": 0.5}, {"tablet": Box(0, 0, 0.1, 0.1)})[0]
    e.feed(2000, {"tablet": 0.6}, {"tablet": Box(0.1, 0.1, 0.2, 0.2)})
    final = e.flush()[0]
    assert len(first.detail["boxes"]) == 1  # 처음 이벤트는 그 시점까지만
    assert [b["recvMs"] for b in final.detail["boxes"]] == [0, 2000] and final.final


def test_boxes_capped_keeping_highest_scores():
    from pair_vision.rules.objects import MAX_EVENT_BOXES

    e = box_engine()
    for i in range(MAX_EVENT_BOXES + 4):
        e.feed(i * 1000, {"tablet": round(0.1 + i * 0.01, 2)}, {"tablet": Box(0, 0, 0.1, 0.1)})
    boxes = e.flush()[0].detail["boxes"]
    assert len(boxes) == MAX_EVENT_BOXES
    assert min(b["score"] for b in boxes) == round(0.1 + 4 * 0.01, 2)  # 점수 낮은 앞쪽 4개가 빠진다
    assert [b["recvMs"] for b in boxes] == sorted(b["recvMs"] for b in boxes)


def test_boxes_cleared_after_event_closes():
    e = engine(tablet=ObjectRule(min_ms=0, gap_ms=2000, cooldown_ms=0))
    e.feed(0, {"tablet": 0.5}, {"tablet": Box(0, 0, 0.1, 0.1)})
    e.feed(10000, {})  # 끊김 -> final 로 닫힘
    ev = e.feed(20000, {"tablet": 0.5}, {"tablet": Box(0.5, 0.5, 0.6, 0.6)})[0]
    assert [b["recvMs"] for b in ev.detail["boxes"]] == [20000]
    e.reset()
    ev = e.feed(30000, {"tablet": 0.5}, {"tablet": Box(0.7, 0.7, 0.8, 0.8)})[0]
    assert [b["recvMs"] for b in ev.detail["boxes"]] == [30000]


def test_session_passes_best_box_per_label(rules):
    s = Session("K", "exam", 0, rules.profile("default"))
    low = ObjectDet("tablet", 0.4, Box(0, 0, 0.1, 0.1))
    high = ObjectDet("tablet", 0.9, Box(0.5, 0.5, 0.7, 0.7))
    events = []
    for t in range(0, 13000, 3000):
        events += s.on_detection(phone_det(t, objects=[low, high])).events
    boxes = events[0].detail["boxes"]
    assert [b["recvMs"] for b in boxes] == [0, 3000, 6000, 9000, 12000]
    assert all((b["x0"], b["y0"], b["x1"], b["y1"], b["score"]) == (0.5, 0.5, 0.7, 0.7, 0.9) for b in boxes)


def test_many_hands_has_no_boxes(rules):
    s = Session("K", "exam", 0, rules.profile("default"))
    events = []
    for t in range(0, 7000, 1000):
        events += s.on_detection(phone_det(t, hands=3)).events
    assert events[0].detail.get("boxes", []) == []


def test_callback_body_carries_boxes(rules):
    ev = box_engine().feed(1_764_000_000_000, {"tablet": 0.8}, {"tablet": Box(0.1, 0.2, 0.3, 0.4)})[0]
    body = build_callback_event("K" * 22, ev, rules.version)
    assert body["detail"]["boxes"][0] == {
        "recvMs": 1_764_000_000_000, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "score": 0.8}


# --- min_ratio: 구간 안 '맞은 프레임 비율' (웹캠 규칙용. 물체 규칙은 None 이라 예전 그대로) ---

RATIO_RULE = ObjectRule(min_ms=2000, gap_ms=2500, cooldown_ms=8000, min_ratio=0.8)


def ratio_engine():
    return ObjectRuleEngine({"tablet": RATIO_RULE})


def test_flicker_does_not_fire_when_ratio_rule_is_set():
    # 1초 간격으로 맞음·안 맞음이 번갈아 오면 끊김 허용(2.5초) 안이라도 비율 50% 라 이벤트가 아니다
    e = ratio_engine()
    out = []
    for k in range(12):
        out += e.feed(k * 1000, {"tablet": 1.0} if k % 2 == 0 else {})
    assert out == []


def test_flicker_still_counts_without_ratio_rule():
    # 물체 규칙(min_ratio 없음)은 예전처럼 안 보인 프레임을 세지 않는다(주기 검출 모델용)
    e = ObjectRuleEngine({"tablet": ObjectRule(min_ms=2000, gap_ms=2500, cooldown_ms=8000)})
    out = []
    for k in range(5):
        out += e.feed(k * 1000, {"tablet": 1.0} if k % 2 == 0 else {})
    assert [v.type for v in out] == ["TABLET"]


def test_sustained_condition_fires_and_one_miss_in_long_run_is_tolerated():
    e = ratio_engine()
    out = []
    for k in range(5):  # 0~4초 계속 맞음 -> 2초에 이벤트
        out += e.feed(k * 1000, {"tablet": 1.0})
    assert [(v.type, v.final, v.duration_ms) for v in out] == [("TABLET", False, 2000)]
    e2 = ratio_engine()
    out2 = []
    for k, seen in enumerate([1, 1, 1, 1, 0, 1]):  # 4장 맞고 1장 놓침(80%) -> 같은 구간으로 이어 센다
        out2 += e2.feed(k * 1000, {"tablet": 1.0} if seen else {})
    assert [v.duration_ms for v in out2] == [2000]


def test_miss_at_start_discards_run_and_count_restarts():
    e = ratio_engine()
    out = []
    for k, seen in enumerate([1, 0, 1, 1, 1]):  # 0초 맞음, 1초 놓침 -> 버림. 2초부터 다시 세어 4초에 이벤트
        out += e.feed(k * 1000, {"tablet": 1.0} if seen else {})
    assert [(v.started_at_ms, v.duration_ms) for v in out] == [(2000, 2000)]


def test_unknown_frames_are_neither_seen_nor_missed():
    e = ratio_engine()
    out = []
    out += e.feed(0, {"tablet": 1.0})
    out += e.feed(1000, {}, unknown={"tablet"})  # 판정 불가 프레임: 비율에 넣지 않는다
    out += e.feed(2000, {"tablet": 1.0})
    assert [(v.started_at_ms, v.duration_ms) for v in out] == [(0, 2000)]


def test_emitted_event_ends_by_gap_not_by_single_miss():
    e = ratio_engine()
    out = []
    for k in range(3):
        out += e.feed(k * 1000, {"tablet": 1.0})
    out += e.feed(3000, {})  # 이벤트가 난 뒤 한 장 놓침 -> 아직 끝나지 않는다
    assert [v.final for v in out] == [False]
    out += e.feed(6000, {})  # 마지막으로 맞은 2초 + 끊김 허용 2.5초를 넘김 -> final
    assert [v.final for v in out] == [False, True]
