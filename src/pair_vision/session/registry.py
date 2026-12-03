"""세션 등록부: 멱등 start, 용량·drain 처리."""

from __future__ import annotations

from dataclasses import dataclass

from pair_vision.rules.config import RulesConfig
from pair_vision.session.session import Session


class OverCapacityError(Exception):
    pass


class DrainingError(Exception):
    pass


class UnknownProfileError(Exception):
    pass


@dataclass(frozen=True)
class StartResult:
    session: Session
    resumed: bool


class SessionRegistry:
    def __init__(self, rules: RulesConfig, max_sessions: int) -> None:
        self._rules = rules
        self.max_sessions = max_sessions
        self.draining = False
        self._sessions: dict[str, Session] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, key: str) -> Session | None:
        return self._sessions.get(key)

    def all(self) -> list[Session]:
        return list(self._sessions.values())

    def start(
        self, key: str, mode: str, started_at_ms: int | None, profile_name: str, recalibrate: bool
    ) -> StartResult:
        existing = self._sessions.get(key)
        if existing is not None:  # 멱등: 보정·타이머 유지
            if mode == "exam" and existing.mode == "check":
                # 백엔드가 새로 만든 방이 처음부터 exam 이면 /mode 없이 start(exam) 만 온다. check 에 머물면 시험 판정이 안 돈다
                existing.switch_to_exam(started_at_ms)
            elif recalibrate:  # exam -> check 로는 되돌리지 않는다
                existing.recalibrate()
            return StartResult(existing, resumed=True)
        profile = self._rules.profile(profile_name)
        if profile is None:
            raise UnknownProfileError(profile_name)
        if self.draining:
            raise DrainingError
        if len(self._sessions) >= self.max_sessions:
            raise OverCapacityError
        session = Session(key, mode, started_at_ms, profile)
        self._sessions[key] = session
        return StartResult(session, resumed=False)

    def remove(self, key: str) -> Session | None:
        return self._sessions.pop(key, None)

    def summary(self) -> dict[str, int]:
        """모드·보정 상태별 세션 수(키 없이 개수만): 운영에서 check 에 머문 세션이나 보정이 안 끝나는 세션을 찾는 용도."""
        counts = {"check": 0, "examCalibrating": 0, "examCalibrated": 0}
        for s in self._sessions.values():
            if s.mode != "exam":
                counts["check"] += 1
            elif s.calibration == "done":
                counts["examCalibrated"] += 1
            else:
                counts["examCalibrating"] += 1
        return counts
