"""추론 서버 주소 자동 등록. Pod 를 새로 만들면 RunPod 프록시 주소가 바뀌므로, 서버가 자기 공개 주소를 백엔드에 알린다.

백엔드 `POST /internal/vision/register` 에 `{"url": <공개 주소>}` 를 이벤트 콜백과 같은 방식으로 서명해 보낸다.
백엔드가 다시 시작해도 주소를 다시 알 수 있게 주기적으로 반복한다. 실패해도 서버는 멈추지 않는다(다음 주기에 다시 시도).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Mapping

import httpx

from pair_vision.auth.signing import sign

log = logging.getLogger("pair_vision.registration")

EVENTS_PATH = "/internal/vision/events"
REGISTER_PATH = "/internal/vision/register"
DEFAULT_INTERVAL_S = 60.0


def public_url_from_env(env: Mapping[str, str]) -> str:
    """밖에서 이 서버를 부르는 주소. VISION_PUBLIC_URL 이 우선이고, 없으면 RunPod 프록시 주소를 만든다."""
    explicit = env.get("VISION_PUBLIC_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    pod_id = env.get("RUNPOD_POD_ID", "").strip()
    if not pod_id:
        return ""
    return f"https://{pod_id}-{env.get('VISION_PORT', '8000').strip()}.proxy.runpod.net"


def register_url_from_callback(callback_url: str) -> str:
    """이벤트 콜백 주소(…/internal/vision/events)에서 등록 주소를 만든다. 형태가 다르면 빈 문자열."""
    if not callback_url.endswith(EVENTS_PATH):
        return ""
    return callback_url[: -len(EVENTS_PATH)] + REGISTER_PATH


class Registrar:
    def __init__(
        self,
        register_url: str,
        public_url: str,
        key_id: str,
        secret: str,
        client: httpx.AsyncClient,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._register_url, self._public_url = register_url, public_url
        self._key_id, self._secret = key_id, secret
        self._client = client
        self._clock = clock
        self._body = json.dumps({"url": public_url}, separators=(",", ":")).encode()

    async def register_once(self) -> bool:
        timestamp = str(int(self._clock()))
        headers = {
            "Content-Type": "application/json",
            "X-Vision-Key-Id": self._key_id,
            "X-Vision-Timestamp": timestamp,
            "X-Vision-Signature": sign(self._secret, timestamp, self._body),
        }
        try:
            resp = await self._client.post(self._register_url, content=self._body, headers=headers)
        except httpx.HTTPError as exc:
            log.warning("주소 등록 실패(연결) %s", type(exc).__name__)
            return False
        if resp.status_code != 200:
            log.warning("주소 등록 거절 status=%s", resp.status_code)
            return False
        return True

    async def run(self, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        registered = False
        while True:
            try:
                ok = await self.register_once()
            except Exception:  # 잘못된 주소(httpx.InvalidURL 등)로 루프가 조용히 끝나면 다시는 등록하지 않는다
                log.exception("주소 등록 중 예상하지 못한 오류 - 다음 주기에 다시 시도")
                ok = False
            if ok and not registered:
                log.info("백엔드에 주소 등록 완료: %s", self._public_url)
            registered = ok
            await asyncio.sleep(interval_s)

    async def close(self) -> None:
        await self._client.aclose()
