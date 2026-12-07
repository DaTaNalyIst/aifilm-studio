"""Delivery profiles. One master is cut once, then encoded per platform."""
from __future__ import annotations

PROFILES = {
    "tiktok": dict(
        label="TikTok", w=1080, h=1920, fps=30, lufs=-14.0, max_s=600, soft_max_s=90,
        captions="burn", caption_style="vertical", filename="tiktok.mp4", crf=18, maxrate="9M",
        note="Captions are burned in above TikTok's bottom UI zone.",
    ),
    "shorts": dict(
        label="YouTube Shorts", w=1080, h=1920, fps=30, lufs=-14.0, max_s=180, soft_max_s=60,
        captions="burn", caption_style="vertical", filename="youtube_shorts.mp4", crf=18, maxrate="9M",
        note="Vertical, up to 3 minutes. Aim for 60 s or less for best reach.",
    ),
    "youtube": dict(
        label="YouTube", w=1920, h=1080, fps=30, lufs=-14.0, max_s=43200, soft_max_s=900,
        captions="srt", caption_style="landscape", filename="youtube.mp4", crf=18, maxrate="16M",
        note="16:9, captions delivered as an .srt sidecar (uploads as real captions), chapters in metadata.",
    ),
}

VERTICAL = ("tiktok", "shorts")


def aspect_of(target: str) -> str:
    return "portrait" if target in VERTICAL else "landscape"


def primary_target(targets: list[str]) -> str:
    return targets[0] if targets else "tiktok"


def master_size(targets: list[str], scale: float = 1.0) -> tuple[int, int]:
    p = PROFILES[primary_target(targets)]
    return even(p["w"] * scale), even(p["h"] * scale)


def even(x: float) -> int:
    v = int(round(x))
    return v + (v % 2)


def target_warnings(targets: list[str], seconds: float) -> list[str]:
    out = []
    for t in targets:
        p = PROFILES[t]
        if seconds > p["max_s"]:
            out.append(f"{p['label']}: {int(seconds)}s exceeds the {p['max_s']}s platform limit.")
        elif seconds > p["soft_max_s"] and t in VERTICAL:
            out.append(f"{p['label']}: {int(seconds)}s is long for vertical video; under {p['soft_max_s']}s usually performs better.")
    return out
