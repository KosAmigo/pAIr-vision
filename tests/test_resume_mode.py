"""같은 키로 start 가 다시 올 때의 모드 처리: check 로 만든 세션에 start(exam) 이 와도 웹캠 규칙이 돌아야 한다."""

from conftest import new_key
from pair_vision.models.base import Detection
from pair_vision.models.fake import WEBCAM_STATES
from pair_vision.session.registry import SessionRegistry


def det(key, t, name="FRONT"):
    return Detection(key, "webcam", 1, t, webcam=WEBCAM_STATES[name])


def feed(session, key, start_ms, name, count):
    events = []
    for i in range(count):
        events += session.on_detection(det(key, start_ms + i * 1000, name)).events
    return events


def test_start_exam_on_check_session_switches_and_runs_webcam_rules(rules):
    registry = SessionRegistry(rules, max_sessions=2)
    key = new_key()
    registry.start(key, "check", 1000, "default", False)

    result = registry.start(key, "exam", 2000, "default", False)  # 백엔드 재시작 뒤 방이 처음부터 exam 으로 만들어진 경우

    session = result.session
    assert result.resumed is True and session.mode == "exam" and session.started_at_ms == 2000
    feed(session, key, 0, "FRONT", 4)  # 기준 자세 보정
    assert session.calibration == "done"
    events = feed(session, key, 4000, "HEAD_TURN", 5)
    assert [e.type for e in events] == ["HEAD_TURN"]


def test_start_exam_on_exam_session_keeps_calibration(rules):
    registry = SessionRegistry(rules, max_sessions=2)
    key = new_key()
    session = registry.start(key, "exam", 1000, "default", False).session
    feed(session, key, 0, "FRONT", 4)
    assert session.calibration == "done"

    registry.start(key, "exam", 9999, "default", False)

    assert session.calibration == "done" and session.started_at_ms == 1000


def test_start_check_on_exam_session_never_goes_back(rules):
    registry = SessionRegistry(rules, max_sessions=2)
    key = new_key()
    session = registry.start(key, "exam", 1000, "default", False).session

    result = registry.start(key, "check", 2000, "default", False)

    assert result.resumed is True and session.mode == "exam"


def test_start_check_on_check_session_stays_check(rules):
    registry = SessionRegistry(rules, max_sessions=2)
    key = new_key()
    session = registry.start(key, "check", 1000, "default", False).session
    registry.start(key, "check", 2000, "default", False)
    assert session.mode == "check"
