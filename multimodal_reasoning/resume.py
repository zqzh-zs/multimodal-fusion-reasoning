from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


DATE_RE = re.compile(r"(\d{4})\.(\d{1,2})")


def normalize_resume_entries(entries: object) -> list[dict[str, str]]:
    """Merge overlapping/adjacent periods for the same position only."""
    normalized: list[dict[str, str]] = []
    for item in entries if isinstance(entries, list) else []:
        if not isinstance(item, dict):
            continue
        position = str(item.get("position", "")).strip()
        time_range = str(item.get("time_range", "")).strip()
        if position and time_range:
            normalized.extend({"position": value, "time_range": time_range} for value in _split_positions(position))
    grouped: dict[str, list[str]] = defaultdict(list)
    for item in normalized:
        grouped[item["position"]].append(item["time_range"])
    output: list[dict[str, str]] = []
    for position, ranges in grouped.items():
        merged = _merge_ranges(ranges)
        output.extend({"position": position, "time_range": value} for value in merged)
    return output


def _split_positions(position: str) -> list[str]:
    """Split concurrent role lists while retaining their shared organization."""
    # OCR occasionally drops the second "县" in county magistrate titles.
    position = re.sub(r"(?<=[\u4e00-\u9fff])江县长", "江县县长", position)
    if "、" not in position:
        return [position]
    markers = ("党委书记", "副书记", "副科长", "副主任", "副县长", "办公室主任", "党组副书记", "信息科", "干事", "秘书", "主任", "书记", "常委", "县长")
    first_marker_index = min((position.find(marker) for marker in markers if position.find(marker) >= 0), default=-1)
    if first_marker_index <= 0:
        return [part.strip() for part in position.split("、") if part.strip()]
    prefix = position[:first_marker_index]
    values: list[str] = []
    for part in position[first_marker_index:].split("、"):
        part = part.strip()
        if not part:
            continue
        values.append(part if part.startswith(prefix) else prefix + part)
    return values or [position]


def _merge_ranges(ranges: list[str]) -> list[str]:
    parsed = [(_range_key(value)[0], _range_key(value)[1], value) for value in ranges]
    parsed.sort(key=lambda item: item[0])
    result: list[tuple[tuple[int, int], tuple[int, int] | None, str]] = []
    for start, end, original in parsed:
        if not result:
            result.append((start, end, original))
            continue
        previous_start, previous_end, previous_original = result[-1]
        if previous_end is None or (end is not None and start <= _next_month(previous_end)):
            new_end = None if previous_end is None or end is None else max(previous_end, end)
            result[-1] = (previous_start, new_end, _format_range(previous_start, new_end))
        else:
            result.append((start, end, original))
    return [item[2] for item in result]


def _range_key(value: str) -> tuple[tuple[int, int], tuple[int, int] | None]:
    dates = DATE_RE.findall(value)
    if not dates:
        return ((9999, 12), (9999, 12))
    start = (int(dates[0][0]), int(dates[0][1]))
    if len(dates) < 2 or "至今" in value or value.rstrip().endswith(("—", "-", "~")):
        return start, None
    return start, (int(dates[1][0]), int(dates[1][1]))


def _next_month(value: tuple[int, int]) -> tuple[int, int]:
    return (value[0] + 1, 1) if value[1] == 12 else (value[0], value[1] + 1)


def _format_range(start: tuple[int, int], end: tuple[int, int] | None) -> str:
    tail = "至今" if end is None else f"{end[0]:04d}.{end[1]:02d}"
    return f"{start[0]:04d}.{start[1]:02d}—{tail}"
