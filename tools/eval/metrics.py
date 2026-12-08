"""정답과 판정을 비교해 라벨별 정밀도·재현율·F1, 정상 사진 오탐률을 낸다(보정 사진은 뺀다)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .labels import LABELS_BY_CHANNEL, LabeledImage


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _label_stats(pairs: Sequence[tuple[frozenset[str], frozenset[str]]], label: str) -> dict:
    tp = sum(1 for truth, pred in pairs if label in truth and label in pred)
    fp = sum(1 for truth, pred in pairs if label not in truth and label in pred)
    fn = sum(1 for truth, pred in pairs if label in truth and label not in pred)
    tn = len(pairs) - tp - fp - fn
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": tp + fn,
            "precision": precision, "recall": recall, "f1": f1}


def score(
    items: Sequence[LabeledImage], pred: Mapping[Path, frozenset[str]], skip: Collection[Path] = ()
) -> dict[str, dict]:
    """채널별 {frames, unjudged_frames, normal_frames, false_alarm_frames, false_alarm_rate, labels: {라벨: 지표}}.
    보정 사진과 skip(판정 불가) 사진은 분모에서도 뺀다."""
    out: dict[str, dict] = {}
    for channel, labels in LABELS_BY_CHANNEL.items():
        scored = [i for i in items if i.channel == channel and not i.calib]
        if not scored:
            continue
        pairs = [(i.labels, pred.get(i.path, frozenset())) for i in scored if i.path not in skip]
        normal = [p for truth, p in pairs if not truth]
        alarms = sum(1 for p in normal if p)
        out[channel] = {
            "frames": len(pairs),
            "unjudged_frames": len(scored) - len(pairs),
            "normal_frames": len(normal),
            "false_alarm_frames": alarms,
            "false_alarm_rate": _ratio(alarms, len(normal)),
            "labels": {label: _label_stats(pairs, label) for label in labels},
        }
    return out
