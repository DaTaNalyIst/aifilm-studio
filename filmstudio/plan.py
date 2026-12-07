"""The Director. It never renders anything. It writes a complete production plan first:

    brief -> story bible -> outline -> scenes (narration) -> shots (visuals) -> motion budget -> metadata

Every stage is a small, schema-constrained call, so a 9B model stays on rails, and the plan is
a plain JSON file the user can read, approve or send back with feedback before any GPU time is spent."""
from __future__ import annotations

import html
import math
import re
import time
from typing import Callable

from . import prompts as P
from . import schemas as S
from .config import EST_SECONDS, TIERS, VOICE_LANGS, words_per_second
from .profiles import PROFILES, VERTICAL, target_warnings
from .util import count_words, fmt_dur, log, split_sentences

Progress = Callable[[str], None]


# ============================================================ request parsing
_FLAGS = re.compile(r"(?<!\S)--(short|long|tiktok|shorts|youtube|draft|standard|hq)\b", re.I)
_KV = re.compile(r"(?<!\S)--(lang|min|sec|hours)[= ]+(\S+)", re.I)


def parse_request(text: str) -> tuple[str, dict]:
    """Pull explicit flags out of a message; the rest is the creative request."""
    ov: dict = {}
    targets: list[str] = []

    def flag(m):
        f = m.group(1).lower()
        if f in ("short", "long"):
            ov["format"] = f
        elif f in ("tiktok", "shorts", "youtube"):
            if f not in targets:
                targets.append(f)
        else:
            ov["quality"] = f
        return " "

    def kv(m):
        k, v = m.group(1).lower(), m.group(2)
        try:
            if k == "lang":
                ov["language"] = v.lower()[:2]
            elif k == "min":
                ov["target_seconds"] = int(float(v) * 60)
            elif k == "sec":
                ov["target_seconds"] = int(float(v))
            elif k == "hours":
                ov["gpu_hours"] = float(v)
        except ValueError:
            pass
        return " "

    clean = _KV.sub(kv, _FLAGS.sub(flag, text or ""))
    if targets:
        ov["targets"] = targets
    return re.sub(r"\s+", " ", clean).strip(), ov


def normalize_brief(raw: dict, ov: dict, request: str) -> dict:
    fmt = ov.get("format") or raw.get("format") or "short"
    if "format" not in ov and ov.get("targets"):
        fmt = "short" if any(t in VERTICAL for t in ov["targets"]) else "long"
    if fmt not in ("short", "long"):
        fmt = "short"
    secs = int(ov.get("target_seconds") or raw.get("target_seconds") or (45 if fmt == "short" else 240))
    secs = max(15, min(secs, 180 if fmt == "short" else 1800))
    if fmt == "long":
        secs = max(secs, 90)
    targets = ov.get("targets") or (["tiktok", "shorts"] if fmt == "short" else ["youtube"])
    lang = (ov.get("language") or raw.get("language") or "en").lower()[:2]
    if lang not in VOICE_LANGS:        # the voice engine must be able to speak it
        lang = "en"
    return {
        "request": request,
        "topic": (raw.get("topic") or request).strip(),
        "format": fmt,
        "target_seconds": secs,
        "targets": targets,
        "language": lang,
        "tone": raw.get("tone") or "warm, engaging",
        "audience": raw.get("audience") or "general audience",
        "style_hint": raw.get("style_hint") or "",
        "must_include": raw.get("must_include") or [],
        "avoid": raw.get("avoid") or [],
        "quality": ov.get("quality") or "standard",
        "gpu_hours": float(ov.get("gpu_hours") or (2.5 if fmt == "short" else 6.0)),
    }


# ============================================================ helpers
def bible_digest(b: dict) -> str:
    lines = [f"TITLE: {b['title']}", f"LOGLINE: {b['logline']}", f"STYLE: {P.style_lock(b)}",
             f"CAMERA LANGUAGE: {b['style'].get('camera_language', '')}"]
    for c in b.get("characters", []):
        lines.append(f"CHARACTER {c['id']} ({c['name']}, {c['role']}): {c['visual_lock']}")
    for l in b.get("locations", []):
        lines.append(f"LOCATION {l['id']} ({l['name']}): {l['visual_lock']}")
    lines.append(f"NARRATOR: {b['narrator']['tone']}, {b['narrator']['pace']} pace")
    return "\n".join(lines)


def _fit_seconds(chapters: list[dict], total: int) -> None:
    s = sum(max(1, c["seconds"]) for c in chapters) or 1
    acc = 0
    for i, c in enumerate(chapters):
        c["seconds"] = max(4, round(max(1, c["seconds"]) * total / s)) if i < len(chapters) - 1 else max(4, total - acc)
        acc += c["seconds"]


def _ids(items: list[dict], fallback: str) -> list[str]:
    seen = set()
    for i, it in enumerate(items):
        base = re.sub(r"[^a-z0-9]+", "-", (it.get("id") or it.get("name") or f"{fallback}{i+1}").lower()).strip("-") or f"{fallback}{i+1}"
        while base in seen:
            base += "x"
        it["id"] = base
        seen.add(base)
    return [i["id"] for i in items]


def est_scene_seconds(scene: dict, wps: float) -> float:
    return count_words(scene["narration"]) / wps


# ============================================================ Director
class Director:
    def __init__(self, brain, cfg, progress: Progress | None = None, timings=None):
        self.brain, self.cfg = brain, cfg
        self.timings = timings            # callable -> measured seconds per preset (optional)
        self.say: Progress = progress or (lambda m: log.info(m))

    # ---------------------------------------------------------- stage 0
    def make_brief(self, text: str) -> dict:
        clean, ov = parse_request(text)
        if not clean:
            raise ValueError("Tell me what the video is about.")
        self.say("🧭 Reading your request…")
        raw = self.brain.json(P.BRIEF_SYS, f"REQUEST: {clean}", S.BRIEF, temperature=0.3, max_tokens=700)
        return normalize_brief(raw, ov, clean)

    # ---------------------------------------------------------- stage 1
    def make_bible(self, brief: dict, extra: str = "") -> dict:
        self.say("📖 Writing the story bible (style, characters, locations)…")
        user = (f"TOPIC: {brief['topic']}\nFORMAT: {brief['format']} (~{brief['target_seconds']}s)\nLANGUAGE OF NARRATION: {brief['language']}\n"
                f"TONE: {brief['tone']}\nAUDIENCE: {brief['audience']}\nSTYLE HINT: {brief['style_hint'] or 'choose what fits the topic'}\n"
                f"MUST INCLUDE: {', '.join(brief['must_include']) or '-'}\nAVOID: {', '.join(brief['avoid']) or '-'}")
        if extra:
            user += f"\nDIRECTOR NOTES FROM THE CLIENT: {extra}"
        b = self.brain.json(P.BIBLE_SYS, user, S.BIBLE, temperature=0.7, max_tokens=1800)
        _ids(b["characters"], "char")
        _ids(b["locations"], "loc")
        if not b["locations"]:
            b["locations"] = [{"id": "main", "name": "Main setting", "visual_lock": b["style"]["look"]}]
        return b

    # ---------------------------------------------------------- stage 2
    def make_outline(self, brief: dict, bible: dict) -> list[dict]:
        self.say("🗂️ Structuring the story…")
        short = brief["format"] == "short"
        lo, hi = (3, 6) if short else (3, 12)
        n_hint = 5 if short else max(lo, min(hi, round(brief["target_seconds"] / 75)))
        user = (f"{bible_digest(bible)}\nHOOK: {bible['hook']}\nENDING: {bible['ending']}\n"
                f"TOTAL SECONDS: {brief['target_seconds']}\nWrite about {n_hint} chapters.")
        out = self.brain.json(P.OUTLINE_SYS, user, S.OUTLINE, temperature=0.5, max_tokens=900)["chapters"][:hi]
        if not out:
            out = [{"title": "Story", "purpose": brief["topic"], "seconds": brief["target_seconds"]}]
        for i, c in enumerate(out):
            c["id"] = f"c{i+1}"
            c["seconds"] = int(c.get("seconds") or 10)
        _fit_seconds(out, brief["target_seconds"])
        return out

    # ---------------------------------------------------------- stage 3
    def _chapter_scenes(self, brief, bible, outline, ci, so_far, extra="") -> list[dict]:
        ch = outline[ci]
        short = brief["format"] == "short"
        wps = words_per_second(brief["language"], brief["tone"])
        n = max(1, min(6, round(ch["seconds"] / (9 if short else 20))))
        words = int(ch["seconds"] * wps)
        story = "\n".join(f"{i+1}. {c['title']}: {c['purpose']} (~{c['seconds']}s)" for i, c in enumerate(outline))
        loc_ids = ", ".join(l["id"] for l in bible["locations"])
        char_ids = ", ".join(c["id"] for c in bible["characters"]) or "(none)"
        user = (f"{bible_digest(bible)}\n\nSTORY STRUCTURE:\n{story}\n\nNARRATION LANGUAGE: {brief['language']}\nTONE: {brief['tone']}\n"
                f"STORY SO FAR: {so_far or '(this is the beginning)'}\n\nWRITE CHAPTER {ci+1}: {ch['title']} - {ch['purpose']}\n"
                f"Write exactly {n} scene(s), about {words} words of narration in total (~{words // n} words per scene).\n"
                f"Location ids: {loc_ids}\nCharacter ids: {char_ids}")
        if extra:
            user += f"\nCLIENT NOTES: {extra}"
        for attempt in range(2):
            scenes = self.brain.json(P.SCENES_SYS, user, S.CHAPTER_SCENES, temperature=0.8, max_tokens=2200)["scenes"]
            got = sum(count_words(s["narration"]) for s in scenes)
            if scenes and 0.65 * words <= got <= 1.5 * words:
                break
            user += (f"\nYour last draft had {got} words but the budget is {words}. Rewrite with about {words} words in total.")
        return scenes[: n + 1] or []

    def make_scenes(self, brief, bible, outline) -> list[dict]:
        scenes: list[dict] = []
        so_far = ""
        for ci in range(len(outline)):
            self.say(f"✍️ Writing chapter {ci+1}/{len(outline)}: {outline[ci]['title']}…")
            for raw in self._chapter_scenes(brief, bible, outline, ci, so_far):
                scenes.append(self._norm_scene(raw, bible, outline[ci]["id"], len(scenes) + 1))
                so_far = "; ".join(s["summary"] for s in scenes[-8:])[-900:]
        return scenes

    def _norm_scene(self, raw: dict, bible: dict, chapter_id: str, n: int) -> dict:
        sid = f"s{n:02d}"
        loc_ids = [l["id"] for l in bible["locations"]]
        char_ids = {c["id"] for c in bible["characters"]}
        loc = raw.get("location") if raw.get("location") in loc_ids else loc_ids[0]
        sents = split_sentences(raw["narration"])
        return {
            "id": sid, "chapter": chapter_id, "title": raw.get("title") or f"Scene {n}",
            "narration": " ".join(sents), "location": loc,
            "characters": [c for c in raw.get("characters", []) if c in char_ids],
            "mood": raw.get("mood", "calm"), "summary": raw.get("summary", ""),
            "sentences": [{"id": f"{sid}_ln{i+1:02d}", "text": t} for i, t in enumerate(sents)],
            "shots": [],
        }

    # ---------------------------------------------------------- stage 4
    def make_shots(self, plan: dict, scene: dict, instruction: str = "") -> list[dict]:
        brief, bible = plan["brief"], plan["bible"]
        short = brief["format"] == "short"
        wps = words_per_second(brief["language"], brief["tone"])
        n_sent = len(scene["sentences"])
        est = est_scene_seconds(scene, wps)
        n_target = max(1, round(est / (3.4 if short else 6.0)))
        numbered = "\n".join(f"{i+1}. {s['text']}" for i, s in enumerate(scene["sentences"]))
        char_ids = ", ".join(c["id"] for c in bible["characters"]) or "(none)"
        user = (f"{bible_digest(bible)}\n\nSCENE {scene['id']} \"{scene['title']}\" at location {scene['location']}, mood {scene['mood']}.\n"
                f"Characters present: {', '.join(scene['characters']) or 'none'} (ids: {char_ids})\n"
                f"SENTENCES ({n_sent} total, spoken over ~{est:.0f}s):\n{numbered}\n\nPlan about {n_target} shot(s).")
        if instruction:
            user += f"\nCLIENT NOTES FOR THE VISUALS: {instruction}"
        raw = self.brain.json(P.SHOTS_SYS, user, S.SHOTS, temperature=0.7, max_tokens=1600)["shots"]
        return self._group_shots(raw, scene, n_sent, est, short)

    def _group_shots(self, raw, scene, n_sent, est_total, short) -> list[dict]:
        starts: dict[int, dict] = {}
        for sh in raw:
            idx = [i for i in sh.get("sentences", []) if isinstance(i, int) and 1 <= i <= n_sent]
            if idx:
                starts.setdefault(min(idx), sh)
        if 1 not in starts:
            starts[1] = raw[0] if raw else {"action": f"{scene['title']}", "motion": "subtle natural motion"}
        order = sorted(starts)
        shots = []
        for k, st in enumerate(order):
            end = (order[k + 1] - 1) if k + 1 < len(order) else n_sent
            src = starts[st]
            shots.append(self._mk_shot(scene, len(shots) + 1, src, list(range(st, end + 1))))
        # cap very long shots: split multi-sentence groups with a varied angle
        cap = 5.5 if short else 9.0
        wps = max(0.1, sum(count_words(s["text"]) for s in scene["sentences"]) / max(est_total, 0.1))
        final: list[dict] = []
        for sh in shots:
            idx = sh.pop("_idx")
            words = sum(count_words(scene["sentences"][i - 1]["text"]) for i in idx)
            if len(idx) > 1 and words / wps > cap * 1.6:
                mid = len(idx) // 2
                a, b = dict(sh), dict(sh)
                a["_idx"], b["_idx"] = idx[:mid], idx[mid:]
                b["size"] = "medium" if sh["size"] == "wide" else "wide"
                b["camera"] = "pan-right" if sh["camera"] != "pan-right" else "push-in"
                final += [a, b]
            else:
                sh["_idx"] = idx
                final.append(sh)
        for n, sh in enumerate(final, 1):
            idx = sh.pop("_idx")
            sh["id"] = f"{scene['id']}_sh{n:02d}"
            sh["sentences"] = [scene["sentences"][i - 1]["id"] for i in idx]
            sh["est_s"] = round(sum(count_words(scene["sentences"][i - 1]["text"]) for i in idx) / wps, 2)
        return final

    def _mk_shot(self, scene, n, src, idx) -> dict:
        return {
            "id": "", "scene": scene["id"], "_idx": idx, "sentences": [],
            "size": src.get("size") if src.get("size") in S.SIZES else "medium",
            "camera": src.get("camera") if src.get("camera") in S.CAMERAS else "push-in",
            "action": (src.get("action") or scene["title"]).strip(),
            "motion": (src.get("motion") or "subtle natural motion").strip(),
            "characters": [c for c in (src.get("characters") or scene["characters"]) if c in scene["characters"]] or list(scene["characters"]),
            "motion_priority": max(1, min(5, int(src.get("motion_priority") or 2))),
            "kind": "still", "est_s": 0.0,
        }

    # ---------------------------------------------------------- stage 5/6
    def make_meta(self, plan: dict) -> dict:
        self.say("🏷️ Writing titles, description and thumbnail brief…")
        b, br = plan["bible"], plan["brief"]
        beats = "\n".join(f"- {c['title']}: {c['purpose']}" for c in plan["outline"])
        user = (f"{bible_digest(b)}\nLANGUAGE: {br['language']}\nPLATFORMS: {', '.join(PROFILES[t]['label'] for t in br['targets'])}\n"
                f"STRUCTURE:\n{beats}")
        return self.brain.json(P.META_SYS, user, S.META, temperature=0.7, max_tokens=800)

    # ---------------------------------------------------------- orchestration
    def make_plan(self, brief: dict, project_id: str, extra: str = "") -> dict:
        t0 = time.time()
        plan = {"id": project_id, "revision": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "brief": brief,
                "status": "draft", "warnings": []}
        plan["bible"] = self.make_bible(brief, extra)
        plan["outline"] = self.make_outline(brief, plan["bible"])
        plan["scenes"] = self.make_scenes(brief, plan["bible"], plan["outline"])
        for i, sc in enumerate(plan["scenes"], 1):
            self.say(f"🎞️ Planning shots {i}/{len(plan['scenes'])}…")
            sc["shots"] = self.make_shots(plan, sc)
        self.finish_plan(plan)
        plan["planning_seconds"] = round(time.time() - t0)
        return plan

    def finish_plan(self, plan: dict) -> dict:
        _vary_neighbours(plan)
        allocate_motion(plan, self.cfg, self.timings() if self.timings else None)
        plan["meta"] = self.make_meta(plan)
        est = plan["render"]["est_audio_s"]
        plan["warnings"] = target_warnings(plan["brief"]["targets"], est)
        return plan

    # ---------------------------------------------------------- revision
    def revise(self, plan: dict, feedback: str) -> dict:
        self.say("🧠 Working out what to change…")
        listing = "\n".join(f"{s['id']} ({s['title']}): {s['narration'][:110]}" for s in plan["scenes"])
        route = self.brain.json(P.REVISE_SYS, f"PLAN SCENES:\n{listing}\n\nFEEDBACK: {feedback}", S.REVISE_ROUTER,
                                temperature=0.2, max_tokens=400)
        ids = [i for i in route["scene_ids"] if any(s["id"] == i for s in plan["scenes"])]
        scope = route["scope"] if (route["scope"] == "story" or ids) else "story"
        instr = route["instruction"] or feedback
        brief = plan["brief"]
        if scope == "story":
            old = plan
            new = self.make_plan(brief, plan["id"], extra=f"{brief.get('notes', '')} {feedback}".strip())
            new["revision"] = old.get("revision", 1) + 1
            new["brief"]["notes"] = f"{brief.get('notes', '')} {feedback}".strip()
            return new
        for sid in ids:
            sc = next(s for s in plan["scenes"] if s["id"] == sid)
            if scope == "scenes":
                self.say(f"✍️ Rewriting {sid}…")
                ctx = "; ".join(s["summary"] for s in plan["scenes"] if s["id"] != sid)[:700]
                user = (f"{bible_digest(plan['bible'])}\nOTHER SCENES: {ctx}\nCURRENT SCENE {sid} \"{sc['title']}\" at {sc['location']}:\n"
                        f"{sc['narration']}\n\nORDER: {instr}\nKeep about {count_words(sc['narration'])} words unless told otherwise. Language: {brief['language']}.")
                r = self.brain.json(P.SCENES_SYS, user, S.SCENE_REWRITE, temperature=0.8, max_tokens=900)
                new = self._norm_scene({**r, "location": sc["location"], "characters": sc["characters"]}, plan["bible"], sc["chapter"],
                                       int(sid[1:]))
                sc.update({k: new[k] for k in ("title", "narration", "mood", "summary", "sentences")})
            self.say(f"🎞️ Re-planning shots for {sid}…")
            sc["shots"] = self.make_shots(plan, sc, instruction=instr if scope == "shots" else "")
        plan["revision"] = plan.get("revision", 1) + 1
        self.finish_plan(plan)
        return plan

    def rewrite_shot(self, plan: dict, shot: dict, note: str) -> None:
        sc = next(s for s in plan["scenes"] if s["id"] == shot["scene"])
        user = (f"STYLE: {P.style_lock(plan['bible'])}\nSCENE: {sc['title']} at {sc['location']}\nCURRENT ACTION: {shot['action']}\n"
                f"CURRENT MOTION: {shot['motion']}\nREVIEWER NOTE: {note}")
        r = self.brain.json(P.SHOT_REWRITE_SYS, user, S.SHOT_REWRITE, temperature=0.6, max_tokens=300)
        shot["action"], shot["motion"] = r["action"].strip(), r["motion"].strip()


# ============================================================ deterministic post-processing
def _vary_neighbours(plan: dict) -> None:
    """Two consecutive shots with the same size and camera read as a jump cut. Rotate the camera."""
    prev = None
    for sc in plan["scenes"]:
        for sh in sc["shots"]:
            if prev and (sh["size"], sh["camera"]) == (prev["size"], prev["camera"]):
                i = S.CAMERAS.index(sh["camera"])
                sh["camera"] = S.CAMERAS[(i + 3) % len(S.CAMERAS)]
            prev = sh


def allocate_motion(plan: dict, cfg, timings: dict | None = None) -> dict:
    """Decide which shots earn a video clip. Hook and high-priority shots first, bounded by the GPU budget."""
    br = plan["brief"]
    tier = TIERS[br["quality"]]
    short = br["format"] == "short"
    shots = [sh for sc in plan["scenes"] for sh in sc["shots"]]
    est = dict(EST_SECONDS, **(timings or {}))
    audio = sum(sh["est_s"] for sh in shots) + 0.35 * len(plan["scenes"])
    fixed = est["tts_load"] + audio * est["tts_per_audio_sec"] + 2 * est["model_swap"] + est["assemble_per_min"] * audio / 60
    base = fixed + len(shots) * est[tier["image"]]
    vid = est[tier["video"]]
    budget = br["gpu_hours"] * 3600
    cap = math.ceil(len(shots) * (0.5 if short else 0.25))
    room = int(max(0, budget - base) // vid) if vid else 0

    def score(i_sh):
        i, sh = i_sh
        s = sh["motion_priority"] + (4 if i == 0 else 0)
        s -= 3 if sh["est_s"] > 8.0 else 0      # a clip can only be stretched ~1.5x
        return s

    ranked = sorted(enumerate(shots), key=lambda t: (-score(t), t[0]))
    n_video = min(room, cap)
    chosen = {sh["id"] for i, sh in ranked[:n_video] if sh["est_s"] <= 8.0}
    for sh in shots:
        sh["kind"] = "video" if sh["id"] in chosen else "still"
        sh.pop("video_preset", None)
    if br["quality"] == "hq" and chosen:
        hero = next(sh for i, sh in ranked if sh["id"] in chosen)
        extra = est["wan14b_hq"] - est["wan14b"]
        if base + n_video * vid + extra <= budget:
            hero["video_preset"] = tier["hero_video"]
    n_vid = len(chosen)
    total = base + n_vid * vid + sum(est["wan14b_hq"] - est["wan14b"] for sh in shots if sh.get("video_preset"))
    plan["render"] = {
        "tier": br["quality"], "image_preset": tier["image"], "video_preset": tier["video"],
        "n_shots": len(shots), "n_video": n_vid, "n_still": len(shots) - n_vid,
        "est_audio_s": round(audio, 1), "est_gpu_s": int(total), "budget_s": int(budget),
        "over_budget": bool(base > budget),
    }
    return plan["render"]


# ============================================================ presentation
def plan_summary_html(plan: dict) -> str:
    br, b, r = plan["brief"], plan["bible"], plan["render"]
    e = html.escape
    targets = " + ".join(PROFILES[t]["label"] for t in br["targets"])
    aspect = "9:16" if br["targets"][0] in VERTICAL else "16:9"
    lines = [f"🎬 <b>{e(b['title'])}</b>", f"<i>{e(b['logline'])}</i>", "",
             f"<b>Format</b> {br['format']} · ~{fmt_dur(r['est_audio_s'])} · {aspect} · {e(targets)}",
             f"<b>Language</b> {br['language']} · <b>Tone</b> {e(br['tone'])} · <b>Tier</b> {r['tier']}",
             f"<b>Look</b> {e(b['style']['look'][:140])}"]
    if b["characters"]:
        lines.append("<b>Cast</b> " + ", ".join(e(c["name"]) for c in b["characters"]))
    lines += ["", "<b>Story</b>"]
    for c in plan["outline"]:
        lines.append(f"• {e(c['title'])} ({c['seconds']}s)")
    lines += ["", f"<b>{len(plan['scenes'])} scenes · {r['n_shots']} shots</b> ({r['n_video']} video, {r['n_still']} stills)",
              f"<b>Estimated GPU time</b> {fmt_dur(r['est_gpu_s'])} (budget {fmt_dur(r['budget_s'])})"]
    if r["over_budget"]:
        lines.append("⚠️ Stills alone exceed the budget. Raise it with /budget or use /tier draft.")
    for w in plan.get("warnings", []):
        lines.append(f"⚠️ {e(w)}")
    lines += ["", f"<b>Hook</b> “{e(plan['scenes'][0]['sentences'][0]['text'])}”" if plan["scenes"] and plan["scenes"][0]["sentences"] else ""]
    return "\n".join(l for l in lines if l is not None)


def plan_markdown(plan: dict) -> str:
    br, b, r = plan["brief"], plan["bible"], plan["render"]
    out = [f"# {b['title']}", f"*{b['logline']}*", "",
           f"- Format: {br['format']}, ~{fmt_dur(r['est_audio_s'])}, targets: {', '.join(br['targets'])}",
           f"- Language: {br['language']} | Tone: {br['tone']} | Tier: {r['tier']}",
           f"- Style lock: {P.style_lock(b)}", f"- Music mood: {b['music_mood']}", f"- Hook: {b['hook']}", f"- Ending: {b['ending']}", ""]
    if b["characters"]:
        out.append("## Cast")
        out += [f"- **{c['name']}** ({c['role']}) [{c['id']}]: {c['visual_lock']}" for c in b["characters"]]
        out.append("")
    out.append("## Locations")
    out += [f"- **{l['name']}** [{l['id']}]: {l['visual_lock']}" for l in b["locations"]]
    out.append("")
    for ch in plan["outline"]:
        out.append(f"## {ch['title']}  ({ch['seconds']}s)\n*{ch['purpose']}*\n")
        for sc in [s for s in plan["scenes"] if s["chapter"] == ch["id"]]:
            out.append(f"### {sc['id']} · {sc['title']}  [{sc['location']}, {sc['mood']}]")
            out.append(f"> {sc['narration']}\n")
            for sh in sc["shots"]:
                tag = "🎥 video" if sh["kind"] == "video" else "🖼 still"
                out.append(f"- `{sh['id']}` {tag} · {sh['size']}, {sh['camera']} · ~{sh['est_s']}s — {sh['action']}")
            out.append("")
    meta = plan.get("meta", {})
    if meta:
        out += ["## Metadata", f"- Title: {meta.get('title')}", f"- Description: {meta.get('description')}",
                f"- Tags: {', '.join(meta.get('tags', []))}", f"- Hashtags: {' '.join(meta.get('hashtags', []))}"]
    return "\n".join(out)
