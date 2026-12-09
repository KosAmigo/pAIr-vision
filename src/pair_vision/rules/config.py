"""규칙 설정 YAML 로더 (계약 §9). 값은 설정 파일에서만 온다."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pair_vision.rules.webcam import WEBCAM_EVENT_TYPES, WebcamThresholds

MAX_MARGIN = 0.5  # 상자 여유가 프레임 절반을 넘으면 사실상 화면 전체라 설정 실수로 본다


@dataclass(frozen=True)
class HandRules:
    hands_out_ms: int = 7000
    hand_out_one_ms: int = 10000
    gap_tolerance_ms: int = 3000
    cooldown_ms: int = 10000
    unseen_hand_counts_as_out: bool = True
    area_margin: float = 0.05
    # 손바닥 점이 여유 안에 없어도, 손 점이 마우스 상자(여유 없이) 안에 이만큼 있으면 안(마우스를 쥔 손).
    # 키보드 상자는 개수 대신 손 점 비율(geometry.KEYBOARD_MIN_POINTS_RATIO)로 본다.
    # 2026-12-08 책상 사진 8장: 1점은 키보드 옆에 둔 손이 안으로 잡혔고 5점은 마우스 손을 놓쳤다. 실측 전 시작값.
    min_points_in_area: int = 3
    # 손바닥 점이 마우스 상자에서 이만큼(프레임 비율) 안이면 안(마우스 쥔 손). 2026-12-08 사진 측정:
    # 마우스 쥔 손 0.020~0.055, 영역 밖 손 0.26 이상. area_margin(0.05)로는 0.055 짜리를 놓쳤다.
    mouse_margin: float = 0.08


@dataclass(frozen=True)
class ObjectRule:
    """물체(태블릿·노트·스마트워치 등) 이벤트 규칙: 연속으로 보이는 시간이 min_ms 이상이면 이벤트."""

    min_ms: int
    gap_ms: int  # 안 보여도 이 시간까지는 같은 상태로 이어 센다(주기 검출 모델이면 주기의 2배 이상이어야 한다)
    cooldown_ms: int  # 이벤트가 끝난 시점부터 재발 최소 간격
    shadow: bool = False  # true 면 콜백을 보내지 않고 지표·로그에만 남긴다(그림자 모드)
    # 구간 안에서 '맞음' 프레임 비율의 하한(웹캠 규칙용). None 이면 안 보인 프레임을 세지 않는다(주기 검출 물체 규칙).
    # 값이 있으면 '안 맞음' 프레임도 세어, 이벤트가 나기 전 비율이 이 값 아래로 떨어지면 그 구간을 버리고 다시 센다.
    min_ratio: float | None = None


# 설계 문서에 값이 없어 보수적으로 둔 시작값(실측 전 임시). 근거는 README "가정한 값".
DEFAULT_OBJECT_RULES: dict[str, ObjectRule] = {
    # D-FINE Objects365 3초 주기(2026-12-03, OWLv2 10초 대신): 끊김 허용은 주기의 3배(9초, 검출 한 번 놓쳐도 이어 셈),
    # 연속 시간은 표본 5번(태블릿 0~12초)·6번(스마트워치 0~15초). OWLv2 때(20초·30초)보다 빨리 잡는다.
    "tablet": ObjectRule(min_ms=12000, gap_ms=9000, cooldown_ms=30000),
    "note": ObjectRule(min_ms=10000, gap_ms=7000, cooldown_ms=30000),  # D-FINE 주기(3초)의 2배 이상
    "smartwatch": ObjectRule(min_ms=15000, gap_ms=9000, cooldown_ms=60000),
    "many_hands": ObjectRule(min_ms=5000, gap_ms=3000, cooldown_ms=30000, shadow=True),
}


# 웹캠 규칙 시작값 = 프론트 pcRules.ts 의 PC_RULES(지속·쿨다운). 끊김 허용(gap)은 프론트의 0.4초가 아니라
# 서버가 초당 1장 분석하므로 프레임 2~3장 간격(2.5초)으로 둔 가정값.
DEFAULT_WEBCAM_RULES: dict[str, ObjectRule] = {
    "no_face": ObjectRule(min_ms=2000, gap_ms=2500, cooldown_ms=8000),
    "multi_face": ObjectRule(min_ms=1000, gap_ms=2500, cooldown_ms=8000),
    "head_turn": ObjectRule(min_ms=1500, gap_ms=2500, cooldown_ms=6000),
    "head_down": ObjectRule(min_ms=5000, gap_ms=2500, cooldown_ms=10000),
    "gaze_away": ObjectRule(min_ms=5000, gap_ms=2500, cooldown_ms=6000),
    "torso_shift": ObjectRule(min_ms=2000, gap_ms=2500, cooldown_ms=8000),
    "torso_turn": ObjectRule(min_ms=2000, gap_ms=2500, cooldown_ms=8000),
}


# 기본으로 꺼 두는 웹캠 규칙. 시선(GAZE_AWAY)은 계약 해상도(400px·q55)에서 값이 절반 아래로 줄어 믿기 어렵다고
# 측정돼(README) 2026-11-26 사용자 결정으로 끈다. 켜려면 규칙 파일에서 `enabled: true`.
DISABLED_WEBCAM_RULES = frozenset({"gaze_away"})


@dataclass(frozen=True)
class WebcamRules:
    thresholds: WebcamThresholds = field(default_factory=WebcamThresholds)
    rules: Mapping[str, ObjectRule] = field(
        default_factory=lambda: {k: v for k, v in DEFAULT_WEBCAM_RULES.items() if k not in DISABLED_WEBCAM_RULES}
    )
    calibration_min_samples: int = 3  # 프론트는 5. 초당 1장 x 3초 보정이면 4장쯤 모인다
    # 흔들림 줄이기(2026-12-08): 기준선 근처에서 깜빡이며 고개·몸 돌림이 쉽게 나던 문제. 모두 실측 전 시작값.
    smooth_frames: int = 3  # 각도·어깨 값은 최근 N장 중앙값으로 판정(한 장 튐 무시)
    release_ratio: float = 0.8  # 켜진 조건은 임계값 x 이 비율 아래로 내려와야 꺼진다(켜는·끄는 기준 분리)
    min_ratio: float = 0.8  # 이벤트 구간 안에서 조건이 맞은 프레임 비율 하한(ObjectRule.min_ratio 로 들어간다)


@dataclass(frozen=True)
class CheckRules:
    pass_hold_ms: int = 3000
    min_interval_ms: int = 500
    # 스마트워치가 마지막으로 보인 뒤 이 시간 동안은 "있음"으로 본다. Objects365 D-FINE 은 몇 초 주기로만 돌므로
    # models.obj365_interval_ms 의 2배 이상이어야 한다(설정 검사). 3초 주기의 3배.
    smartwatch_hold_ms: int = 9000


@dataclass(frozen=True)
class Profile:
    name: str
    calibration_ms: int = 3000
    hands: HandRules = field(default_factory=HandRules)
    check: CheckRules = field(default_factory=CheckRules)
    objects: Mapping[str, ObjectRule] = field(default_factory=lambda: dict(DEFAULT_OBJECT_RULES))
    webcam: WebcamRules = field(default_factory=WebcamRules)


@dataclass(frozen=True)
class ModelRules:
    """실제 모델 설정(기준값·주기). 값은 규칙 파일의 `models:` 에서 오고 rulesVersion 으로 추적된다."""

    keyboard_threshold: float = 0.3
    mouse_threshold: float = 0.4
    note_threshold: float = 0.3  # COCO book
    # D-FINE Objects365(2026-12-03 실험 점수 기준 시작값): 태블릿 0.32~0.72, 스마트워치 0.73~0.79(없는 사진 0), 휴대폰 0.24~0.43
    tablet_threshold: float = 0.3
    smartwatch_threshold: float = 0.5
    phone_threshold: float = 0.25  # 다른 휴대폰: 이벤트 유형 없음, 기록만
    obj365_interval_ms: int = 3000  # D-FINE Objects365(태블릿·스마트워치·휴대폰)를 세션마다 이 주기로
    # D-FINE(키보드·마우스·노트): 세션마다 이 주기로만 돌리고 사이에는 직전 결과를 재사용한다(0 = 매 프레임). 책상 위 물체는 거의 안 움직이고 GPU 시간의 가장 큰 몫이다.
    dfine_interval_ms: int = 3000
    hand_threshold: float = 0.5
    max_hands: int = 4
    hand_merge_distance: float = 0.06  # 이보다 가까운 두 손은 하나로(프레임 비율, 점수 높은 쪽 유지)
    # 얼굴·손·몸 모델: "rtmw"(GPU, 기본) 또는 "mediapipe"(CPU 전용, 예전 방식)
    vision_backend: str = "rtmw"
    face_threshold: float = 0.8  # RTMW: 얼굴 점 68개의 평균 점수가 이 값 이상이면 얼굴로 센다(빈 의자 0.57~0.62, 진짜 얼굴 0.98 이상)
    yaw_scale: float = 0.55  # RTMW 6점 모델의 yaw 는 실제보다 2배쯤 크게 나오고 흔들려 줄인다(본인 사진 10장 기준, 다른 사람으로 재확인 필요)
    pitch_scale: float = 1.0
    # 묶음 추론 엔진(VISION_BATCH=1)·단일 경로 공통. 검출 수치에 작게나마 영향이 있어 규칙 파일(rulesVersion)로 추적한다.
    fp16: bool = True  # D-FINE(두 판) 혼합 정밀도. GPU 일 때만 쓰고 CPU 에서는 항상 fp32
    fast_preprocess: bool = True  # D-FINE 이미지 전처리를 torch(가능하면 GPU)로. false 면 transformers 기본 전처리
    person_box_interval_ms: int = 3000  # 웹캠 사람 상자(YOLOX)를 세션마다 이 주기로만 찾고 사이에는 직전 상자 재사용(0 = 매 프레임)
    pose_every: int = 3  # 웹캠: 얼굴은 매 프레임, 포즈(어깨)는 N 프레임마다(사이에는 직전 값 재사용, CPU 절약. 프론트는 4)


@dataclass(frozen=True)
class RulesConfig:
    version: str
    profiles: Mapping[str, Profile]
    models: ModelRules = field(default_factory=ModelRules)

    def profile(self, name: str) -> Profile | None:
        return self.profiles.get(name)


def _positive(section: str, key: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"규칙 설정 {section}.{key} 는 0 이상의 정수여야 합니다: {value!r}")
    return value


def _min_points(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"규칙 설정 hands.min_points_in_area 는 1 이상의 정수여야 합니다: {value!r}")
    return value


def _margin(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value < MAX_MARGIN:
        raise ValueError(f"규칙 설정 hands.{key} 는 0 이상 {MAX_MARGIN} 미만의 수여야 합니다: {value!r}")
    return float(value)


def _parse_profile(name: str, raw: Mapping) -> Profile:
    hands_raw = raw.get("hands", {}) or {}
    check_raw = raw.get("check", {}) or {}
    defaults_h, defaults_c = HandRules(), CheckRules()
    hands = HandRules(
        hands_out_ms=_positive("hands", "hands_out_ms", hands_raw.get("hands_out_ms", defaults_h.hands_out_ms)),
        hand_out_one_ms=_positive("hands", "hand_out_one_ms", hands_raw.get("hand_out_one_ms", defaults_h.hand_out_one_ms)),
        gap_tolerance_ms=_positive("hands", "gap_tolerance_ms", hands_raw.get("gap_tolerance_ms", defaults_h.gap_tolerance_ms)),
        cooldown_ms=_positive("hands", "cooldown_ms", hands_raw.get("cooldown_ms", defaults_h.cooldown_ms)),
        unseen_hand_counts_as_out=bool(
            hands_raw.get("unseen_hand_counts_as_out", defaults_h.unseen_hand_counts_as_out)
        ),
        area_margin=float(hands_raw.get("area_margin", defaults_h.area_margin)),
        min_points_in_area=_min_points(hands_raw.get("min_points_in_area", defaults_h.min_points_in_area)),
        mouse_margin=_margin("mouse_margin", hands_raw.get("mouse_margin", defaults_h.mouse_margin)),
    )
    check = CheckRules(
        pass_hold_ms=_positive("check", "pass_hold_ms", check_raw.get("pass_hold_ms", defaults_c.pass_hold_ms)),
        min_interval_ms=_positive("check", "min_interval_ms", check_raw.get("min_interval_ms", defaults_c.min_interval_ms)),
        smartwatch_hold_ms=_positive("check", "smartwatch_hold_ms", check_raw.get("smartwatch_hold_ms", defaults_c.smartwatch_hold_ms)),
    )
    return Profile(
        name=name,
        calibration_ms=_positive("profile", "calibration_ms", raw.get("calibration_ms", 3000)),
        hands=hands,
        check=check,
        objects=_parse_objects(raw.get("objects", {}) or {}),
        webcam=_parse_webcam(raw.get("webcam", {}) or {}),
    )


def _parse_objects(raw: Mapping) -> dict[str, ObjectRule]:
    unknown = set(raw) - set(DEFAULT_OBJECT_RULES)
    if unknown:
        raise ValueError(f"규칙 설정 objects 에 알 수 없는 항목: {sorted(unknown)}")
    rules: dict[str, ObjectRule] = {}
    for label, default in DEFAULT_OBJECT_RULES.items():
        item = raw.get(label, {}) or {}
        section = f"objects.{label}"
        rules[label] = ObjectRule(
            min_ms=_positive(section, "min_ms", item.get("min_ms", default.min_ms)),
            gap_ms=_positive(section, "gap_ms", item.get("gap_ms", default.gap_ms)),
            cooldown_ms=_positive(section, "cooldown_ms", item.get("cooldown_ms", default.cooldown_ms)),
            shadow=bool(item.get("shadow", default.shadow)),
        )
    return rules


def _parse_webcam(raw: Mapping) -> WebcamRules:
    dw = WebcamRules()
    smooth_frames = raw.get("smooth_frames", dw.smooth_frames)
    if not isinstance(smooth_frames, int) or isinstance(smooth_frames, bool) or smooth_frames < 1:
        raise ValueError(f"규칙 설정 webcam.smooth_frames 는 1 이상의 정수여야 합니다: {smooth_frames!r}")
    release_ratio = _score("webcam", "release_ratio", raw.get("release_ratio", dw.release_ratio))
    min_ratio = _score("webcam", "min_ratio", raw.get("min_ratio", dw.min_ratio))
    d = WebcamThresholds()
    th_raw = raw.get("thresholds", {}) or {}
    unknown = set(th_raw) - set(vars(d))
    if unknown:
        raise ValueError(f"규칙 설정 webcam.thresholds 에 알 수 없는 항목: {sorted(unknown)}")
    values = {}
    for key, default in vars(d).items():
        value = th_raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"규칙 설정 webcam.thresholds.{key} 는 0 보다 커야 합니다: {value!r}")
        values[key] = float(value)
    if values["torso_width_turn"] > values["torso_width_min"]:
        raise ValueError(
            f"규칙 설정 webcam.thresholds.torso_width_turn({values['torso_width_turn']}) 은 "
            f"torso_width_min({values['torso_width_min']}) 이하여야 합니다"
        )
    rules_raw = raw.get("rules", {}) or {}
    unknown = set(rules_raw) - set(WEBCAM_EVENT_TYPES)
    if unknown:
        raise ValueError(f"규칙 설정 webcam.rules 에 알 수 없는 항목: {sorted(unknown)}")
    rules = {}
    for label, default_rule in DEFAULT_WEBCAM_RULES.items():
        item = rules_raw.get(label, {}) or {}
        section = f"webcam.rules.{label}"
        if not item.get("enabled", label not in DISABLED_WEBCAM_RULES):
            continue  # 꺼진 규칙은 엔진에 넣지 않아 이벤트가 나지 않는다
        rules[label] = ObjectRule(
            min_ms=_positive(section, "min_ms", item.get("min_ms", default_rule.min_ms)),
            gap_ms=_positive(section, "gap_ms", item.get("gap_ms", default_rule.gap_ms)),
            cooldown_ms=_positive(section, "cooldown_ms", item.get("cooldown_ms", default_rule.cooldown_ms)),
            min_ratio=min_ratio,
        )
    return WebcamRules(
        thresholds=WebcamThresholds(**values),
        rules=rules,
        calibration_min_samples=_positive("webcam", "calibration_min_samples", raw.get("calibration_min_samples", 3)),
        smooth_frames=smooth_frames,
        release_ratio=release_ratio,
        min_ratio=min_ratio,
    )


def _score(section: str, key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value <= 1.0:
        raise ValueError(f"규칙 설정 {section}.{key} 는 0 초과 1 이하여야 합니다: {value!r}")
    return float(value)


def _parse_models(raw: Mapping) -> ModelRules:
    d = ModelRules()
    if "owl_interval_ms" in raw:  # 2026-12-03 OWLv2 를 뺐다. 옛 규칙 파일이 조용히 기본값으로 돌지 않게 막는다
        raise ValueError("규칙 설정 models.owl_interval_ms 는 없어졌습니다(OWLv2 제거). models.obj365_interval_ms 를 쓰세요.")
    max_hands = raw.get("max_hands", d.max_hands)
    if not isinstance(max_hands, int) or isinstance(max_hands, bool) or max_hands < 2:
        raise ValueError(f"규칙 설정 models.max_hands 는 2 이상의 정수여야 합니다: {max_hands!r}")
    merge = raw.get("hand_merge_distance", d.hand_merge_distance)
    if isinstance(merge, bool) or not isinstance(merge, (int, float)) or merge < 0:
        raise ValueError(f"규칙 설정 models.hand_merge_distance 는 0 이상이어야 합니다: {merge!r}")
    scores = {
        key: _score("models", key, raw.get(key, getattr(d, key)))
        for key in (
            "keyboard_threshold", "mouse_threshold", "note_threshold", "tablet_threshold",
            "smartwatch_threshold", "phone_threshold", "hand_threshold",
        )
    }
    pose_every = raw.get("pose_every", d.pose_every)
    if not isinstance(pose_every, int) or isinstance(pose_every, bool) or pose_every < 1:
        raise ValueError(f"규칙 설정 models.pose_every 는 1 이상의 정수여야 합니다: {pose_every!r}")
    backend = raw.get("vision_backend", d.vision_backend)
    if backend not in ("rtmw", "mediapipe"):
        raise ValueError(f"규칙 설정 models.vision_backend 는 rtmw 또는 mediapipe 여야 합니다: {backend!r}")
    flags = {}
    for key in ("fp16", "fast_preprocess"):
        value = raw.get(key, getattr(d, key))
        if not isinstance(value, bool):
            raise ValueError(f"규칙 설정 models.{key} 는 true 또는 false 여야 합니다: {value!r}")
        flags[key] = value
    extra = {key: _score("models", key, raw.get(key, getattr(d, key))) for key in ("face_threshold", "yaw_scale", "pitch_scale")}
    return ModelRules(
        **scores,
        vision_backend=backend,
        **extra,
        pose_every=pose_every,
        obj365_interval_ms=_positive("models", "obj365_interval_ms", raw.get("obj365_interval_ms", d.obj365_interval_ms)),
        dfine_interval_ms=_positive("models", "dfine_interval_ms", raw.get("dfine_interval_ms", d.dfine_interval_ms)),
        max_hands=max_hands,
        hand_merge_distance=float(merge),
        person_box_interval_ms=_positive(
            "models", "person_box_interval_ms", raw.get("person_box_interval_ms", d.person_box_interval_ms)
        ),
        **flags,
    )


def parse_rules(data: Mapping) -> RulesConfig:
    version = str(data.get("version", "")).strip()
    if not version:
        raise ValueError("규칙 설정에 version 이 필요합니다.")
    profiles_raw = data.get("profiles") or {}
    if "default" not in profiles_raw:
        raise ValueError("규칙 설정에 default 프로필이 필요합니다.")
    profiles = {name: _parse_profile(name, raw or {}) for name, raw in profiles_raw.items()}
    models = _parse_models(data.get("models") or {})
    for profile in profiles.values():
        for label in ("tablet", "smartwatch"):  # Objects365 주기 검출: 끊김 허용이 주기의 2배보다 짧으면 이벤트가 안 난다
            if profile.objects[label].gap_ms < 2 * models.obj365_interval_ms:
                raise ValueError(
                    f"규칙 설정 objects.{label}.gap_ms 는 models.obj365_interval_ms 의 2배 이상이어야 합니다 "
                    f"(프로필 {profile.name})."
                )
        if profile.check.smartwatch_hold_ms < 2 * models.obj365_interval_ms:
            raise ValueError(
                f"규칙 설정 check.smartwatch_hold_ms 는 models.obj365_interval_ms 의 2배 이상이어야 합니다 (프로필 {profile.name})."
            )
        if profile.objects["note"].gap_ms < 2 * models.dfine_interval_ms:
            raise ValueError(
                f"규칙 설정 objects.note.gap_ms 는 models.dfine_interval_ms 의 2배 이상이어야 합니다 (프로필 {profile.name})."
            )
    return RulesConfig(version=version, profiles=profiles, models=models)


def load_rules(path: str | Path) -> RulesConfig:
    with open(path, encoding="utf-8") as fh:
        return parse_rules(yaml.safe_load(fh) or {})
