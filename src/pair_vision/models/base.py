"""모델 래퍼 인터페이스 `Detector.run(frames) -> detections` (설계 §15-3 원칙)."""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

WEBCAM = "webcam"
PHONE = "phone"


@dataclass(frozen=True)
class Frame:
    """추론에 넘기는 프레임. 사진 바이트는 메모리에만 있고 디스크·로그에 쓰지 않는다."""

    key: str
    channel: str
    seq: int
    recv_ms: int
    jpeg: bytes = b""
    # 가짜 시나리오 재생기가 "세션 시작 후 몇 초"를 알 수 있게 파이프라인이 채운다.
    origin_ms: int = 0


@dataclass(frozen=True)
class Box:
    """프레임 비율(0~1) 좌표."""

    x0: float
    y0: float
    x1: float
    y1: float

    def expanded(self, margin: float) -> Box:
        return Box(self.x0 - margin, self.y0 - margin, self.x1 + margin, self.y1 + margin)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass(frozen=True)
class HandDet:
    side: str  # "left" | "right" | "unknown"
    x: float
    y: float
    score: float = 1.0  # 손 검출 점수(0~1). 규칙은 점수 상위 2개만 쓴다.
    # 손 점들(프레임 비율, 믿을 만한 점만). 영역 판정은 (x, y) 또는 이 점 중 하나라도 영역 안이면 안으로 본다.
    # 마우스를 쥐면 손바닥 중심(x, y)은 마우스 뒤로 빠지고 손가락만 마우스 위에 있기 때문(2026-12-08 책상 사진 8장).
    points: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class ObjectDet:
    """모델이 낸 물체 하나. 좌표는 프레임 비율(0~1). label 은 짧은 이름(keyboard·mouse·note·tablet·smartwatch·phone)."""

    label: str
    score: float
    box: Box


@dataclass(frozen=True)
class Shoulders:
    """어깨 중심(cx, cy)과 너비. 프레임 비율(0~1)."""

    cx: float
    cy: float
    width: float
    tilt_deg: float = 0.0  # 어깨선 기울기(도). 화면 왼쪽 어깨→오른쪽 어깨 방향, +는 오른쪽이 아래. 좌우 비대칭 신호


def shoulder_tilt_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """두 어깨 점으로 어깨선 기울기(도, -90~90). 화면 x 가 작은 점을 시작으로 해서 어느 쪽이 사람의 왼/오른쪽인지와 무관하다."""
    if x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


@dataclass(frozen=True)
class FaceDet:
    """웹캠 프레임의 얼굴 하나. 좌표는 프레임 비율(0~1). 귀는 사람 기준 왼/오른쪽이고, 못 찾으면 None(거짓 좌표를 넣지 않는다)."""

    x0: float
    y0: float
    x1: float
    y1: float
    yaw: float | None = None
    pitch: float | None = None
    left_ear: tuple[float, float] | None = None
    right_ear: tuple[float, float] | None = None


@dataclass(frozen=True)
class WebcamFeatures:
    """웹캠 한 프레임의 얼굴·몸통 특징값 (프론트 pcRules.ts 의 PcFeatures 와 같은 뜻)."""

    face_count: int
    yaw: float | None = None  # 고개 좌우 회전(도)
    pitch: float | None = None  # 고개 상하(도), +는 숙임
    gaze_x: float | None = None  # +는 응시자 기준 오른쪽(-1~1)
    gaze_y: float | None = None  # +는 아래(-1~1)
    blink: float | None = None  # 눈 감김(0~1)
    shoulders: Shoulders | None = None
    faces: tuple[FaceDet, ...] = ()  # 증거사진 표시용 얼굴 박스(최대 3얼굴). 규칙 판정에는 쓰지 않는다


@dataclass(frozen=True)
class Detection:
    key: str
    channel: str
    seq: int
    recv_ms: int
    keyboard: Box | None = None
    mouse: Box | None = None
    hands: tuple[HandDet, ...] = ()
    desk_visible: bool = True
    # 키보드·마우스 외에 이번 프레임에서 기준값을 넘긴 물체(note·tablet·smartwatch·phone).
    # 태블릿·스마트워치·휴대폰(D-FINE Objects365)은 그 프레임에서 그 모델을 돌렸을 때만 들어 있다(몇 초 주기).
    objects: tuple[ObjectDet, ...] = ()
    # 중복 병합 뒤 검출된 손 전체 수(hands 는 점수 상위 2개만 담는다). None 이면 len(hands).
    hand_count: int | None = None
    webcam: WebcamFeatures | None = None  # 웹캠 채널 프레임의 얼굴·포즈 특징(휴대폰 프레임이면 None)


class Detector(ABC):
    """모델 교체 지점. 규칙 엔진은 이 출력(Detection)만 본다."""

    name: str = "abstract"
    gpu: bool = False

    def load(self) -> None:  # noqa: B027 - 가짜 구현은 적재할 것이 없다
        """모델 적재. 끝나면 /readyz 의 modelsLoaded 가 참이 된다."""

    def stats(self) -> dict[str, tuple[float, float]]:
        """단계별 (호출 수, 누적 초). 기본은 없음."""
        return {}

    def close(self) -> None:  # noqa: B027 - 서버 종료 때 자원(워커 프로세스 등)을 정리한다
        """서버 종료 알림."""

    async def run_async(self, frames: Sequence[Frame]) -> list[Detection]:
        """파이프라인이 부르는 실행. 기본은 스레드 하나에서 run 을 돌린다(프로세스 풀은 이것을 병렬로 바꾼다)."""
        return await asyncio.to_thread(self.run, frames)

    def forget(self, key: str) -> None:  # noqa: B027 - 세션이 끝났을 때 세션별 상태를 비운다
        """세션 종료 알림. 세션별 상태(예: 모델 주기)를 가진 구현이 비운다."""

    @abstractmethod
    def run(self, frames: Sequence[Frame]) -> list[Detection]:
        """프레임 묶음을 같은 순서의 Detection 목록으로 바꾼다."""
