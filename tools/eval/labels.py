"""정답 라벨 CSV 읽기·틀 만들기.

열: path, channel, subject, labels, calib
- path: CSV 파일 위치 기준 상대 경로(절대 경로도 된다)
- channel: webcam | phone
- subject: 사람 이름표. 웹캠 자세 조건은 같은 사람의 보정 사진으로 기준 자세를 만든다
- labels: 그 사진에서 맞는 조건을 `;` 로(비우면 정상 사진)
- calib: 1 이면 보정용 정면 사진(웹캠). 기준 자세에만 쓰고 지표에서는 뺀다
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from pair_vision.models.base import PHONE, WEBCAM
from pair_vision.rules.webcam import WEBCAM_EVENT_TYPES

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
LABELS_BY_CHANNEL: dict[str, tuple[str, ...]] = {
    WEBCAM: tuple(WEBCAM_EVENT_TYPES),
    PHONE: ("hands_out", "hand_out_one", "tablet", "note", "smartwatch"),
}
COLUMNS = ("path", "channel", "subject", "labels", "calib")


@dataclass(frozen=True)
class LabeledImage:
    path: Path
    channel: str
    subject: str
    labels: frozenset[str]
    calib: bool = False


def _parse_row(row: dict[str, str], base: Path, line: int) -> LabeledImage:
    channel = (row.get("channel") or "").strip()
    if channel not in LABELS_BY_CHANNEL:
        raise ValueError(f"{line}행: channel 은 webcam 또는 phone 이어야 합니다: {channel!r}")
    labels = frozenset(x.strip() for x in (row.get("labels") or "").split(";") if x.strip())
    unknown = labels - set(LABELS_BY_CHANNEL[channel])
    if unknown:
        raise ValueError(f"{line}행: {channel} 채널에 없는 라벨 {sorted(unknown)} (가능: {LABELS_BY_CHANNEL[channel]})")
    raw_path = (row.get("path") or "").strip()
    if not raw_path:
        raise ValueError(f"{line}행: path 가 비어 있습니다")
    calib = (row.get("calib") or "").strip() in ("1", "true", "yes")
    if calib and labels:
        raise ValueError(f"{line}행: 보정 사진(calib=1)에는 라벨을 붙이지 않습니다")
    return LabeledImage(base / raw_path, channel, (row.get("subject") or "").strip(), labels, calib)


def read_labels(csv_path: str | Path) -> list[LabeledImage]:
    csv_path = Path(csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"라벨 CSV 에 열이 없습니다: {sorted(missing)}")
        items = [_parse_row(row, csv_path.parent, i) for i, row in enumerate(reader, start=2)]
    seen: set[Path] = set()
    for item in items:
        if item.path in seen:
            raise ValueError(f"같은 사진이 두 번 있습니다: {item.path}")
        seen.add(item.path)
    return items


def write_template(folder: str | Path, out: str | Path, channel: str) -> int:
    """폴더(하위 폴더 포함)의 사진으로 라벨이 빈 CSV 를 만든다. subject 는 사진 바로 위 폴더 이름. 쓴 행 수를 돌려준다."""
    folder, out = Path(folder), Path(out)
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    base = out.parent.resolve()
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for p in images:
            full = p.resolve()
            rel = full.relative_to(base) if full.is_relative_to(base) else full  # CSV 옆이면 상대 경로로
            writer.writerow([rel.as_posix(), channel, p.parent.name, "", ""])
    return len(images)
