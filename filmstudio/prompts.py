"""Director prompts and the deterministic prompt compiler.

The LLM only supplies *what happens* (action, motion, camera). Style, character and location
descriptions are pasted in verbatim by code, so every shot of a film shares the same look
and the same people. That is what keeps scenes coherent."""
from __future__ import annotations

BASE = ("You are the director of an AI film studio. You plan videos that are narrated, visual and tightly edited. "
        "Reply with JSON only, matching the schema. Be concrete, visual and economical. Never use placeholders.")

BRIEF_SYS = BASE + """
Turn the request into a production brief.
- format: "short" = vertical video under 90 seconds for TikTok / YouTube Shorts. "long" = 16:9 YouTube video of 2 to 15 minutes.
- target_seconds: realistic length (short 20-75, long 120-900). If the user gave a length, use it.
- language: two-letter code of the language the NARRATION should be spoken in (default "en").
- tone: 2-4 words, e.g. "warm, curious" or "fast, punchy".
- topic: one concrete sentence describing the video."""

BIBLE_SYS = BASE + """
Create the STORY BIBLE every scene will obey.
- style: one coherent look. 'look' = medium + film stock + mood; 'palette' = 3-4 named colours; 'lighting' = one lighting recipe; 'camera_language' = lens and movement habits.
- characters: only people/creatures that actually recur. visual_lock = appearance ONLY (age, build, hair, clothing colours, one distinctive feature), max 35 words, no names inside it. If the video has no recurring character (explainers, nature), return an empty list.
- locations: 1-4 places. visual_lock = what the place looks like, max 30 words.
- ids: short lowercase slugs like "amina" or "market".
- hook: the first 3 seconds, as one sentence a viewer cannot scroll past.
- ending: how it closes (payoff, call to action, or a loop back to the hook)."""

OUTLINE_SYS = BASE + """
Split the video into chapters (for a short, chapters are beats: Hook, Context, Escalation, Payoff, Call to action).
Each chapter has a title, a one-sentence purpose, and a share of the total seconds. Seconds must add up to the target."""

SCENES_SYS = BASE + """
Write the narrated scenes for ONE chapter.
- narration: spoken words only. Natural, specific, no stage directions, no emojis, no hashtags.
- Each scene takes place in ONE location (use a location id from the bible) and lists which character ids appear.
- Hit the word budget; the voice will be timed to the words you write.
- Continue the story; never repeat what was already said. summary = what this scene achieves, max 15 words.
- Shorts: the very first sentence must be a hook (max 12 words), no greetings, no 'welcome'. Sentences stay short."""

SHOTS_SYS = BASE + """
Break ONE scene into shots. The narration is already split into numbered sentences. Group consecutive sentences into shots.
- Every sentence must belong to exactly one shot, in order.
- action: what the camera SEES, concrete and visual, max 30 words. Describe subjects and setting, never describe the style (the style is added automatically). Never write names; say who by role.
- motion: what MOVES in that image (people, water, cloth, light), max 18 words.
- Vary size and camera between neighbouring shots.
- motion_priority 1-5: 5 = this moment truly needs motion (reveal, action, hook); 1 = a still image with a slow push is enough."""

META_SYS = BASE + """
Write platform metadata for the finished video: a click-worthy but honest title (max 70 chars), a description (2-4 sentences with natural keywords),
up to 10 tags, up to 5 hashtags (with #), thumbnail_text (max 4 words, big and punchy) and thumbnail_prompt (one vivid image description, no text in it)."""

REVISE_SYS = BASE + """
The user reviewed the production plan and gave feedback. Decide the smallest scope that satisfies it.
- scope "story": the premise, tone, style, characters or structure must change.
- scope "scenes": narration of specific scenes must change. List scene_ids like "s03".
- scope "shots": only visuals of specific scenes must change. List scene_ids.
instruction = the feedback rewritten as a direct order to the writer."""

SHOT_REWRITE_SYS = BASE + "Rewrite one shot so it fixes the reviewer's note. Keep it short and concrete."

KEYFRAME_QA_SYS = ("You are a strict image QA reviewer for an AI film. Score 1-5 (5 best). "
                   "subject: the intended action is visible. style_match: matches the style description. "
                   "anatomy: hands, faces, limbs, objects are sane. composition: framing is usable for video. "
                   "artifacts: 5 = clean, 1 = text garbage, melted shapes, watermarks. "
                   "verdict 'fail' only if a score is 2 or below. prompt_fix = ONE short positive phrase that would fix the biggest problem (never a negation).")

CLIP_QA_SYS = ("You review a short AI video clip through three frames (start, middle, end) shown left to right. Score 1-5. "
               "identity_consistency: same subject/look in all frames. motion_quality: plausible, visible motion, no morphing. "
               "artifacts: 5 = clean. prompt_match: shows the intended action. verdict 'fail' only if any score is 2 or below.")

FILM_REVIEW_SYS = ("You review the contact sheet of a finished AI film against its plan. Each tile is labelled with its scene id. "
                   "For every scene give coherence 1-5: does it match the style and characters of the others and the plan? "
                   "List concrete issues and one fix (a visual change). overall = 1-5.")

CAMERA_PHRASE = {
    "static": "locked-off camera, subtle natural movement",
    "push-in": "slow camera push-in",
    "pull-out": "slow camera pull-back",
    "pan-left": "camera pans slowly to the left",
    "pan-right": "camera pans slowly to the right",
    "tilt-up": "camera tilts upward",
    "tilt-down": "camera tilts downward",
    "tracking": "smooth tracking shot following the subject",
    "orbit": "camera slowly orbits the subject",
}

SIZE_PHRASE = {
    "wide": "wide establishing shot", "medium": "medium shot", "close-up": "close-up shot",
    "aerial": "aerial view", "low-angle": "low-angle shot", "macro": "macro close-up",
}

VIDEO_NEGATIVE = "blurry, static, distorted, morphing, extra limbs, deformed hands, text, watermark, subtitles, low quality"


def style_lock(bible: dict) -> str:
    s = bible.get("style", {})
    parts = [s.get("look", ""), s.get("palette", ""), s.get("lighting", "")]
    return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip())


def _lookup(items: list[dict], ids: list[str]) -> list[dict]:
    by = {i["id"]: i for i in items}
    return [by[i] for i in ids if i in by]


def keyframe_prompt(plan: dict, scene: dict, shot: dict, extra: str = "") -> str:
    bible = plan["bible"]
    chars = _lookup(bible.get("characters", []), shot.get("characters") or scene.get("characters") or [])
    loc = _lookup(bible.get("locations", []), [scene.get("location", "")])
    size = SIZE_PHRASE.get(shot.get("size", "medium"), "medium shot")
    parts = [f"{size.capitalize()}: {shot['action'].strip().rstrip('.')}."]
    for c in chars:
        parts.append(f"{c['visual_lock'].strip().rstrip('.')}.")
    if loc:
        parts.append(f"Setting: {loc[0]['visual_lock'].strip().rstrip('.')}.")
    parts.append(f"Style: {style_lock(bible)}.")
    if extra:
        parts.append(extra.strip().rstrip(".") + ".")
    return " ".join(parts)


def video_prompt(shot: dict, extra: str = "") -> str:
    cam = CAMERA_PHRASE.get(shot.get("camera", "static"), "")
    motion = (shot.get("motion") or "natural subtle motion").strip().rstrip(".")
    parts = [f"{motion}.", f"{cam}.", "Smooth natural motion, cinematic."]
    if extra:
        parts.append(extra.strip().rstrip(".") + ".")
    return " ".join(parts)
