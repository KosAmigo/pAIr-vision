"""모델 출력(Detection) -> 사진 한 장의 판정 라벨. 서버 규칙과 같은 판정 함수를 쓴다(지속 시간·흔들림 줄이기는 빼고 프레임 단위).

- 웹캠: 같은 사람의 보정 사진으로 기준 자세를 만들고 `webcam_conditions` 로 판정. 보정 사진이 없으면 얼굴 수(no_face·
  multi_face)만 판정하고 나머지는 '판정 불가'로 센다.
- 휴대폰: 같은 사진의 키보드·마우스 영역으로 손 안/밖(`HandRuleEngine.classify`), 물체는 기준값을 넘긴 검출이 있으면.
  서버는 키보드·마우스 위치를 앞 프레임에서 이어 쓰지만, 여기서는 사진 한 장만 본다.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from pair_vision.models.base import PHONE, WEBCAM, Detection, WebcamFeatures
from pair_vision.rules.config import Profile
from pair_vision.rules.geometry import to_hand_frame
from pair_vision.rules.hands import HandRuleEngine, HandState
from pair_vision.rules.webcam import WebcamBaseline, build_baseline, webcam_conditions

from .labels import LabeledImage

HAND_LABEL = {HandState.BOTH_OUT: "hands_out", HandState.ONE_OUT: "hand_out_one"}
PHONE_OBJECTS = ("tablet", "note", "smartwatch")
POSE_LABELS = frozenset({"head_turn", "head_down", "gaze_away", "torso_shift", "torso_turn"})


def _baselines(items: Sequence[LabeledImage], dets: Mapping[Path, Detection], profile: Profile) -> dict[str, WebcamBaseline]:
    samples: dict[str, list[WebcamFeatures]] = defaultdict(list)
    for item in items:
        det = dets.get(item.path)
        if item.channel == WEBCAM and item.calib and det is not None and det.webcam is not None:
            samples[item.subject].append(det.webcam)
    out = {}
    for subject, feats in samples.items():
        b = build_baseline(feats, min_samples=profile.webcam.calibration_min_samples)
        if b is not None:
            out[subject] = b
    return out


def _webcam(det: Detection, baseline: WebcamBaseline | None, profile: Profile) -> tuple[frozenset[str], bool]:
    """(판정 라벨, 자세 조건을 판정 못 했는지)."""
    f = det.webcam
    if f is None:
        return frozenset(), True
    if baseline is None:
        face_only = {"no_face": f.face_count == 0, "multi_face": f.face_count > 1}
        return frozenset(k for k, v in face_only.items() if v), True
    cond = webcam_conditions(f, baseline, profile.webcam.thresholds)
    return frozenset(k for k, v in cond.items() if v), False


def _phone(det: Detection, profile: Profile, hands: HandRuleEngine) -> frozenset[str]:
    area = [b for b in (det.keyboard, det.mouse) if b is not None]
    rules = profile.hands
    frame = to_hand_frame(det, area, rules.area_margin, rules.min_points_in_area, mouse=det.mouse, mouse_margin=rules.mouse_margin)
    state = hands.classify(frame)
    labels = {HAND_LABEL[state]} if state in HAND_LABEL else set()
    labels |= {o.label for o in det.objects if o.label in PHONE_OBJECTS}
    return frozenset(labels)


def predict_labels(
    items: Sequence[LabeledImage], dets: Mapping[Path, Detection], profile: Profile
) -> tuple[dict[Path, frozenset[str]], frozenset[Path]]:
    """사진마다 판정 라벨, 그리고 판정하지 못한 사진(모델 결과 없음, 웹캠은 기준 자세 없음. 보정 사진 제외).
    판정하지 못한 사진은 지표에서 빼야 한다(빈 판정을 '정상'으로 세면 오탐률이 낮게 나온다)."""
    baselines = _baselines(items, dets, profile)
    hands = HandRuleEngine(profile.hands)
    pred: dict[Path, frozenset[str]] = {}
    unjudged: set[Path] = set()
    for item in items:
        det = dets.get(item.path)
        missing = det is None
        if det is None:
            pred[item.path] = frozenset()
        elif item.channel == PHONE:
            pred[item.path] = _phone(det, profile, hands)
        else:
            pred[item.path], missing = _webcam(det, baselines.get(item.subject), profile)
        if missing and not item.calib:
            unjudged.add(item.path)
    return pred, frozenset(unjudged)
