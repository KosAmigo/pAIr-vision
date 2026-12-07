"""입장 점검(check 모드) 판정: 스마트워치 항목 (noSmartwatch)."""

from pair_vision.models.base import Box, Detection, HandDet, ObjectDet
from pair_vision.rules.check import CheckEvaluator
from pair_vision.rules.config import CheckRules

RULES = CheckRules(pass_hold_ms=3000, min_interval_ms=0, smartwatch_hold_ms=9000)
KEYBOARD = Box(0.2, 0.5, 0.6, 0.8)
MOUSE = Box(0.65, 0.55, 0.75, 0.75)
WATCH = ObjectDet("smartwatch", 0.8, Box(0.3, 0.6, 0.35, 0.65))


def frame(recv_ms: int, *, watch: bool = False) -> Detection:
    """키보드·마우스·두 손이 정상으로 보이는 휴대폰 프레임. watch=True 면 Objects365 D-FINE 이 스마트워치를 낸 프레임."""
    return Detection(
        key="s", channel="phone", seq=0, recv_ms=recv_ms,
        keyboard=KEYBOARD, mouse=MOUSE,
        hands=(HandDet("left", 0.4, 0.65), HandDet("right", 0.7, 0.65)),
        objects=(WATCH,) if watch else (),
    )


def evaluator() -> CheckEvaluator:
    return CheckEvaluator(RULES, area_margin=0.05)


def test_스마트워치가_없으면_항목이_참이고_통과한다():
    ev = evaluator()
    out = ev.evaluate(frame(0))
    assert out["items"]["noSmartwatch"] is True
    assert "SMARTWATCH_DETECTED" not in out["hints"]
    assert ev.evaluate(frame(3000))["passed"] is True


def test_스마트워치가_보이면_항목이_거짓이고_통과하지_못한다():
    ev = evaluator()
    out = ev.evaluate(frame(0, watch=True))
    assert out["items"]["noSmartwatch"] is False
    assert "SMARTWATCH_DETECTED" in out["hints"]
    assert ev.evaluate(frame(5000, watch=True))["passed"] is False


def test_스마트워치는_마지막으로_본_뒤_일정_시간_있음으로_유지된다():
    # Objects365 D-FINE 은 3초 주기로만 돌아서 스마트워치 결과가 없는 프레임이 이어진다(유지 9초)
    ev = evaluator()
    ev.evaluate(frame(0, watch=True))
    assert ev.evaluate(frame(3_000))["items"]["noSmartwatch"] is False
    assert ev.evaluate(frame(9_000))["items"]["noSmartwatch"] is False
    assert ev.evaluate(frame(9_001))["items"]["noSmartwatch"] is True


def test_스마트워치를_풀면_유지_시간이_지난_뒤_다시_통과한다():
    ev = evaluator()
    ev.evaluate(frame(0, watch=True))
    assert ev.evaluate(frame(10_000))["passed"] is False  # 방금 참으로 돌아와 아직 통과 시간(3초)이 안 찼다
    assert ev.evaluate(frame(13_000))["passed"] is True


def test_reset_하면_마지막으로_본_기록을_잊는다():
    ev = evaluator()
    ev.evaluate(frame(0, watch=True))
    ev.reset()
    assert ev.evaluate(frame(1000))["items"]["noSmartwatch"] is True


def test_유지_시간_기본값은_오브젝트365_주기의_두_배_이상이다():
    from pair_vision.rules.config import ModelRules

    assert CheckRules().smartwatch_hold_ms >= 2 * ModelRules().obj365_interval_ms
