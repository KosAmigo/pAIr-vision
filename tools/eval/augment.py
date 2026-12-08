"""사진 효과 처리(2단계 강건성). 원본 정답 라벨을 그대로 쓰고, 효과 강도별로 정확도가 얼마나 떨어지는지 본다.

각 효과는 JPEG 바이트 -> JPEG 바이트. 무작위가 들어가는 효과(노이즈·가림)는 seed 로 같은 결과를 낸다.
"""

from __future__ import annotations

import io
import random
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

OUT_QUALITY = 92  # 효과를 입힌 뒤 다시 저장하는 품질(압축 효과 자체가 아닐 때). 이 저장으로 생기는 손실은 작다
CONTRACT_QUALITY = 55  # 계약 해상도에서 쓰는 JPEG 품질(설정 주석의 400px·q55)

# 효과 이름 -> 강도들. original 은 효과 없음(1단계 정확도).
AUGMENTS: dict[str, tuple] = {
    "original": (None,),
    "contract": (400,),  # 긴 변 400px + JPEG 품질 55: 서버가 실제로 받는 화질
    "downscale": (640, 400, 320, 240),  # 긴 변 px
    "jpeg": (70, 50, 30, 15),  # JPEG 품질
    "blur": (1.0, 2.0, 4.0),  # 가우시안 반지름 px(원본 크기 기준)
    "brightness": (0.3, 0.5, 0.7, 1.5),  # 밝기 배율(1 = 원본)
    "noise": (5, 15, 30),  # 가우시안 노이즈 표준편차(0~255)
    "occlusion": (0.1, 0.2, 0.3),  # 사진 넓이 중 회색 사각형으로 가리는 비율(위치는 무작위)
}


def _shrink(im: Image.Image, long_side: int) -> Image.Image:
    scale = long_side / max(im.size)
    if scale >= 1:
        return im
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.BILINEAR)


def _noise(im: Image.Image, sigma: float, rng: random.Random) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0.0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def _occlude(im: Image.Image, fraction: float, rng: random.Random) -> Image.Image:
    w = max(1, round(im.width * fraction ** 0.5))
    h = max(1, round(im.height * fraction ** 0.5))
    x, y = rng.randint(0, im.width - w), rng.randint(0, im.height - h)
    out = im.copy()
    out.paste((128, 128, 128), (x, y, x + w, y + h))
    return out


# 효과 이름 -> (사진, 강도, rng) -> (사진, 저장 품질)
_EFFECTS: dict[str, Callable[[Image.Image, object, random.Random], tuple[Image.Image, int]]] = {
    "original": lambda im, _lv, _r: (im, OUT_QUALITY),
    "contract": lambda im, lv, _r: (_shrink(im, lv), CONTRACT_QUALITY),
    "downscale": lambda im, lv, _r: (_shrink(im, lv), OUT_QUALITY),
    "jpeg": lambda im, lv, _r: (im, lv),
    "blur": lambda im, lv, _r: (im.filter(ImageFilter.GaussianBlur(lv)), OUT_QUALITY),
    "brightness": lambda im, lv, _r: (ImageEnhance.Brightness(im).enhance(lv), OUT_QUALITY),
    "noise": lambda im, lv, r: (_noise(im, lv, r), OUT_QUALITY),
    "occlusion": lambda im, lv, r: (_occlude(im, lv, r), OUT_QUALITY),
}


def apply(jpeg: bytes, name: str, level: object, *, seed: int) -> bytes:
    """원본이면 다시 저장하지 않고 그대로 돌려준다(원본 화질 그대로 1단계를 잰다)."""
    if name == "original":
        return jpeg
    with Image.open(io.BytesIO(jpeg)) as src:
        im = src.convert("RGB")
    out, quality = _EFFECTS[name](im, level, random.Random(seed))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def plan(spec: str) -> list[tuple[str, object]]:
    """"original,blur" 또는 "all" -> [(효과, 강도), ...]."""
    names = list(AUGMENTS) if spec.strip() == "all" else [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in AUGMENTS]
    if unknown:
        raise ValueError(f"알 수 없는 효과: {unknown} (가능: {list(AUGMENTS)}, all)")
    return [(name, level) for name in names for level in AUGMENTS[name]]
