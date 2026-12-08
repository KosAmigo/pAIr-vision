"""물체 규칙 엔진: 태블릿·노트·스마트워치(그리고 그림자 모드의 손 3개 이상)가 연속으로 보이면 이벤트.

손 규칙과 같은 방식이다(시각은 프레임 recvMs 만, 이벤트는 성립한 순간 한 번 + 끝나면 final 로 한 번 더).
- 규칙은 라벨마다 따로 센다. "보임" 관측이 들어올 때만 길이가 늘고, 마지막으로 보인 뒤 `gap_ms` 가
  지나면 끊긴 것으로 본다(D-FINE 처럼 몇 초 주기로만 검출해도 같은 규칙으로 센다).
- 쿨다운은 이벤트가 끝난(마지막으로 보인) 시점부터.
- 규칙에 `min_ratio` 가 있으면(웹캠) '안 맞음' 프레임도 센다. 이벤트가 나기 전에 구간의 맞음 비율이 그 아래로
  떨어지면 구간을 버린다(모델 흔들림으로 맞음·안 맞음이 번갈아 와도 이벤트가 나지 않게). 판정 불가 프레임
  (`feed(unknown=...)`)은 비율에 넣지 않는다. 이벤트가 난 뒤의 끝은 예전처럼 끊김 허용으로만 정한다.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from pair_vision.models.base import Box
from pair_vision.rules.config import ObjectRule
from pair_vision.rules.hands import RuleEvent

# 규칙 라벨 -> 이벤트 유형. MANY_HANDS 는 계약(§3-4)에 없는 유형이라 그림자 모드로만 쓴다.
EVENT_TYPE_BY_LABEL = {
    "tablet": "TABLET",
    "note": "NOTE",
    "smartwatch": "SMARTWATCH",
    "many_hands": "MANY_HANDS",
}

# 이벤트 하나에 싣는 박스 개수 상한(콜백 본문 크기 제한). 넘으면 점수 낮은 것부터 뺀다.
MAX_EVENT_BOXES = 8
# 웹캠 이벤트 하나에 싣는 프레임 수 상한(얼굴·어깨 좌표). 넘으면 처음·끝을 남기고 균등 간격으로 솎는다.
MAX_EVENT_FRAMES = 16
_KEEP_FRAMES = 4 * MAX_EVENT_FRAMES  # 이벤트가 길어져도 메모리가 늘지 않게 모으는 중에도 절반씩 줄인다


def _thin(frames: list[tuple[int, list[dict]]], cap: int) -> list[tuple[int, list[dict]]]:
    """프레임 묶음을 cap 개 이하로 균등 간격으로 솎는다(처음·끝 유지)."""
    n = len(frames)
    if n <= cap:
        return frames
    return [frames[round(i * (n - 1) / (cap - 1))] for i in range(cap)]


class _Track:
    def __init__(self, label: str, rule: ObjectRule, event_type: str, with_boxes: bool = True) -> None:
        self.label, self.rule, self.event_type, self.with_boxes = label, rule, event_type, with_boxes
        self.reset()

    def reset(self) -> None:
        self.start_ms: int | None = None
        self.last_seen_ms = 0
        self.emitted = False
        self.max_score = 0.0
        self.samples = 0
        self.misses = 0
        self.cooldown_until = 0
        self.last_t: int | None = None
        self.boxes: list[dict] = []
        self.extra: dict[str, list[tuple[int, list[dict]]]] = {}

    def _add_box(self, t: int, score: float, box: Box) -> None:
        self.boxes.append({"recvMs": t, "x0": box.x0, "y0": box.y0, "x1": box.x1, "y1": box.y1, "score": score})
        if len(self.boxes) > MAX_EVENT_BOXES:
            # 점수 가장 낮은 것(같으면 오래된 것)을 뺀다
            worst = min(range(len(self.boxes)), key=lambda i: (self.boxes[i]["score"], self.boxes[i]["recvMs"]))
            del self.boxes[worst]

    def _add_extra(self, t: int, extra: Mapping[str, list[dict]]) -> None:
        """프레임마다 항목 묶음(얼굴들·어깨 등)을 이름별로 모은다. 같은 프레임의 항목은 한 묶음."""
        for name, items in extra.items():
            if not items:
                continue
            frames = self.extra.setdefault(name, [])
            frames.append((t, list(items)))
            if len(frames) > _KEEP_FRAMES:
                self.extra[name] = _thin(frames, _KEEP_FRAMES // 2)

    def _event(self, duration: int, *, final: bool) -> RuleEvent:
        assert self.start_ms is not None
        detail = {"label": self.label, "samples": self.samples, "maxScore": round(self.max_score, 3)}
        if self.with_boxes:
            detail["boxes"] = sorted(self.boxes, key=lambda b: b["recvMs"])
        for name, frames in self.extra.items():
            detail[name] = [item for _, items in _thin(frames, MAX_EVENT_FRAMES) for item in items]
        return RuleEvent(
            type=self.event_type,
            started_at_ms=self.start_ms,
            duration_ms=duration,
            final=final,
            detail=detail,
            confidence=round(self.max_score, 3),
        )

    def close(self) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        if self.start_ms is not None and self.emitted:
            events.append(self._event(self.last_seen_ms - self.start_ms, final=True))
            self.cooldown_until = self.last_seen_ms + self.rule.cooldown_ms
        self.start_ms, self.emitted, self.max_score, self.samples, self.misses = None, False, 0.0, 0, 0
        self.boxes = []
        self.extra = {}
        return events

    def seen(
        self, t: int, score: float, box: Box | None = None, extra: Mapping[str, list[dict]] | None = None
    ) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        if self.start_ms is not None and t - self.last_seen_ms > self.rule.gap_ms:
            events += self.close()  # 한참 안 보였다 -> 이어 세지 않는다
        if self.start_ms is None:
            self.start_ms = t
        self.last_seen_ms = t
        self.samples += 1
        self.max_score = max(self.max_score, score)
        if box is not None:
            self._add_box(t, score, box)
        if extra:
            self._add_extra(t, extra)
        duration = t - self.start_ms
        if not self.emitted and duration >= self.rule.min_ms and t >= self.cooldown_until:
            self.emitted = True
            events.append(self._event(duration, final=False))
        return events

    def tick(self, now_ms: int) -> list[RuleEvent]:
        if self.start_ms is not None and now_ms - self.last_seen_ms > self.rule.gap_ms:
            return self.close()
        return []

    def missed(self, now_ms: int) -> list[RuleEvent]:
        """조건이 판정됐는데 맞지 않은 프레임(min_ratio 규칙만). 이벤트 전이면 비율이 떨어질 때 구간을 버린다."""
        events = self.tick(now_ms)
        if self.start_ms is None or self.rule.min_ratio is None:
            return events
        self.misses += 1
        if not self.emitted and self.samples / (self.samples + self.misses) < self.rule.min_ratio:
            events += self.close()  # 이벤트 전이라 final 은 나가지 않고 구간만 비운다
        return events


class ObjectRuleEngine:
    def __init__(
        self, rules: Mapping[str, ObjectRule], types: Mapping[str, str] | None = None, *, with_boxes: bool = True
    ) -> None:
        """with_boxes=False 면 이벤트 detail 에 `boxes` 키를 넣지 않는다(웹캠: 물체 박스가 아니라 faces·shoulders)."""
        types = types or EVENT_TYPE_BY_LABEL
        self._tracks = {label: _Track(label, rule, types[label], with_boxes) for label, rule in rules.items()}

    def reset(self) -> None:
        for track in self._tracks.values():
            track.reset()

    def feed(
        self,
        recv_ms: int,
        present: Mapping[str, float],
        boxes: Mapping[str, Box] | None = None,
        extras: Mapping[str, Mapping[str, list[dict]]] | None = None,
        unknown: Collection[str] = (),
    ) -> list[RuleEvent]:
        """present: 이번 프레임에서 보인 라벨 -> 점수. boxes: 라벨 -> 그 검출의 박스(증거사진 표시용, 없어도 된다).
        extras: 라벨 -> {이름: 이 프레임의 항목들}(웹캠 얼굴·어깨 좌표).
        unknown: 이번 프레임에서 판정할 수 없던 라벨(얼굴·어깨가 안 잡힘). 맞음·안 맞음 어느 쪽으로도 세지 않는다.
        순서가 뒤집힌 프레임은 무시한다."""
        boxes = boxes or {}
        extras = extras or {}
        events: list[RuleEvent] = []
        for label, track in self._tracks.items():
            if track.last_t is not None and recv_ms <= track.last_t:
                continue
            track.last_t = recv_ms
            if label in present:
                events += track.seen(recv_ms, present[label], boxes.get(label), extras.get(label))
            elif label in unknown:
                events += track.tick(recv_ms)
            else:
                events += track.missed(recv_ms)
        return events

    def tick(self, now_ms: int) -> list[RuleEvent]:
        return [e for track in self._tracks.values() for e in track.tick(now_ms)]

    def flush(self) -> list[RuleEvent]:
        return [e for track in self._tracks.values() for e in track.close()]
