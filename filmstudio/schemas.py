"""JSON schemas handed to Ollama's constrained decoding (`format`) and re-checked locally.
Small models are far more reliable when every stage has a narrow schema."""
from __future__ import annotations

SIZES = ["wide", "medium", "close-up", "aerial", "low-angle", "macro"]
CAMERAS = ["static", "push-in", "pull-out", "pan-left", "pan-right", "tilt-up", "tilt-down", "tracking", "orbit"]
MOODS = ["tense", "warm", "epic", "calm", "playful", "mysterious", "somber", "hopeful", "energetic"]


def _s(**kw): return {"type": "string", **kw}
def _i(**kw): return {"type": "integer", **kw}
def _arr(items, **kw): return {"type": "array", "items": items, **kw}
def _obj(props, required=None): return {"type": "object", "properties": props, "required": required or list(props)}


BRIEF = _obj({
    "topic": _s(),
    "format": _s(enum=["short", "long"]),
    "target_seconds": _i(),
    "language": _s(),
    "tone": _s(),
    "audience": _s(),
    "style_hint": _s(),
    "must_include": _arr(_s()),
    "avoid": _arr(_s()),
}, ["topic", "format", "target_seconds", "language", "tone"])

BIBLE = _obj({
    "title": _s(),
    "logline": _s(),
    "hook": _s(),
    "style": _obj({"look": _s(), "palette": _s(), "lighting": _s(), "camera_language": _s()}),
    "characters": _arr(_obj({"id": _s(), "name": _s(), "role": _s(), "visual_lock": _s()})),
    "locations": _arr(_obj({"id": _s(), "name": _s(), "visual_lock": _s()})),
    "narrator": _obj({"tone": _s(), "pace": _s(enum=["slow", "medium", "fast"])}),
    "music_mood": _s(),
    "ending": _s(),
}, ["title", "logline", "hook", "style", "characters", "locations", "narrator", "music_mood", "ending"])

OUTLINE = _obj({
    "chapters": _arr(_obj({"title": _s(), "purpose": _s(), "seconds": _i()})),
})

CHAPTER_SCENES = _obj({
    "scenes": _arr(_obj({
        "title": _s(),
        "narration": _s(),
        "location": _s(),
        "characters": _arr(_s()),
        "mood": _s(enum=MOODS),
        "summary": _s(),
    })),
})

SCENE_REWRITE = _obj({
    "title": _s(), "narration": _s(), "mood": _s(enum=MOODS), "summary": _s(),
})

SHOTS = _obj({
    "shots": _arr(_obj({
        "sentences": _arr(_i()),
        "size": _s(enum=SIZES),
        "camera": _s(enum=CAMERAS),
        "action": _s(),
        "motion": _s(),
        "characters": _arr(_s()),
        "motion_priority": _i(),
    })),
})

SHOT_REWRITE = _obj({"action": _s(), "motion": _s()})

META = _obj({
    "title": _s(),
    "description": _s(),
    "tags": _arr(_s()),
    "hashtags": _arr(_s()),
    "thumbnail_text": _s(),
    "thumbnail_prompt": _s(),
})

REVISE_ROUTER = _obj({
    "scope": _s(enum=["story", "scenes", "shots"]),
    "scene_ids": _arr(_s()),
    "instruction": _s(),
})

KEYFRAME_QA = _obj({
    "scores": _obj({"subject": _i(), "style_match": _i(), "anatomy": _i(), "composition": _i(), "artifacts": _i()}),
    "verdict": _s(enum=["pass", "fail"]),
    "issues": _arr(_s()),
    "prompt_fix": _s(),
})

CLIP_QA = _obj({
    "scores": _obj({"identity_consistency": _i(), "motion_quality": _i(), "artifacts": _i(), "prompt_match": _i()}),
    "verdict": _s(enum=["pass", "fail"]),
    "issues": _arr(_s()),
})

FILM_REVIEW = _obj({
    "scenes": _arr(_obj({"scene": _s(), "coherence": _i(), "issues": _arr(_s()), "fix": _s()})),
    "overall": _i(),
    "notes": _s(),
})


# ------------------------------------------------------------------ validator
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate(schema: dict, data, path: str = "$") -> list[str]:
    errs: list[str] = []
    t = schema.get("type")
    if t:
        py = _TYPES[t]
        ok = isinstance(data, py) and not (t in ("integer", "number") and isinstance(data, bool))
        if not ok:
            return [f"{path}: expected {t}, got {type(data).__name__}"]
    if "enum" in schema and data not in schema["enum"]:
        errs.append(f"{path}: {data!r} not in {schema['enum']}")
    if t == "object":
        for k in schema.get("required", []):
            if k not in data:
                errs.append(f"{path}: missing '{k}'")
        for k, sub in schema.get("properties", {}).items():
            if k in data:
                errs += validate(sub, data[k], f"{path}.{k}")
    elif t == "array":
        for i, item in enumerate(data):
            errs += validate(schema.get("items", {}), item, f"{path}[{i}]")
    return errs
