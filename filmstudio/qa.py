"""Quality control by the brain's vision model (brain GPU). Fixed rubrics with JSON output instead of
free-form judgement, so a 9B model gives consistent, comparable scores."""
from __future__ import annotations

from pathlib import Path

from . import prompts as P
from . import schemas as S
from .util import log


def _avg(scores: dict) -> float:
    v = [x for x in scores.values() if isinstance(x, int)]
    return sum(v) / len(v) if v else 0.0


def qa_keyframe(brain, image: Path, plan: dict, scene: dict, shot: dict) -> dict:
    chars = [c for c in plan["bible"]["characters"] if c["id"] in shot.get("characters", [])]
    user = (f"INTENDED ACTION: {shot['action']}\nSTYLE: {P.style_lock(plan['bible'])}\n"
            + "".join(f"CHARACTER {c['name']}: {c['visual_lock']}\n" for c in chars)
            + f"SHOT SIZE: {shot['size']}\nReview the image.")
    try:
        r = brain.json(P.KEYFRAME_QA_SYS, user, S.KEYFRAME_QA, images=[image], temperature=0.1, max_tokens=500, retries=1)
    except Exception as e:                      # QA must never block production
        log.warning("keyframe QA unavailable for %s: %s", shot["id"], e)
        return {"scores": {}, "avg": 3.5, "passed": True, "issues": [], "fix": "", "skipped": True}
    sc = r["scores"]
    passed = r["verdict"] == "pass" and min(sc.values()) >= 3 and _avg(sc) >= 3.6
    return {"scores": sc, "avg": round(_avg(sc), 2), "passed": passed, "issues": r["issues"], "fix": r["prompt_fix"].strip()}


def filmstrip(images: list[Path], out: Path, height: int = 384) -> Path:
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in images]
    ims = [im.resize((int(im.width * height / im.height), height)) for im in ims]
    strip = Image.new("RGB", (sum(i.width for i in ims) + 6 * (len(ims) - 1), height), (20, 20, 20))
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + 6
    out.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out, quality=88)
    return out


def qa_clip(brain, probe: list[Path], shot: dict, out_dir: Path) -> dict:
    strip = filmstrip(probe, out_dir / f"{shot['id']}_qa_strip.jpg")
    user = f"INTENDED MOTION: {shot['motion']}\nCAMERA: {shot['camera']}\nReview the three frames."
    try:
        r = brain.json(P.CLIP_QA_SYS, user, S.CLIP_QA, images=[strip], temperature=0.1, max_tokens=400, retries=1)
    except Exception as e:
        log.warning("clip QA unavailable for %s: %s", shot["id"], e)
        return {"scores": {}, "avg": 3.5, "passed": True, "issues": [], "skipped": True}
    sc = r["scores"]
    return {"scores": sc, "avg": round(_avg(sc), 2), "passed": r["verdict"] == "pass" and min(sc.values()) >= 3,
            "min": min(sc.values()), "issues": r["issues"]}


def contact_sheet(tiles: list[tuple[str, Path]], out: Path, cols: int = 4, tile_h: int = 240) -> Path:
    from PIL import Image, ImageDraw
    ims = []
    for label, p in tiles:
        im = Image.open(p).convert("RGB")
        im = im.resize((int(im.width * tile_h / im.height), tile_h))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 64, 18), fill=(0, 0, 0))
        d.text((4, 3), label, fill=(255, 255, 255))
        ims.append(im)
    tw = max(i.width for i in ims)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + 4), rows * (tile_h + 4)), (15, 15, 15))
    for n, im in enumerate(ims):
        sheet.paste(im, ((n % cols) * (tw + 4), (n // cols) * (tile_h + 4)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


def review_film(brain, plan: dict, sheets: list[Path]) -> dict:
    """Coherence review of the cut. Returns {"scenes": {sid: {...}}, "overall": int}."""
    result: dict = {"scenes": {}, "overall": 0, "notes": ""}
    overall = []
    for sheet in sheets:
        user = (f"STYLE: {P.style_lock(plan['bible'])}\n"
                + "".join(f"CHARACTER {c['name']}: {c['visual_lock']}\n" for c in plan["bible"]["characters"])
                + "SCENES:\n" + "\n".join(f"{s['id']}: {s['summary']}" for s in plan["scenes"])
                + "\nReview the contact sheet.")
        try:
            r = brain.json(P.FILM_REVIEW_SYS, user, S.FILM_REVIEW, images=[sheet], temperature=0.1, max_tokens=900, retries=1)
        except Exception as e:
            log.warning("film review unavailable: %s", e)
            continue
        for s in r["scenes"]:
            result["scenes"][s["scene"]] = {"coherence": s["coherence"], "issues": s["issues"], "fix": s["fix"]}
        overall.append(r["overall"])
        result["notes"] = r["notes"]
    result["overall"] = round(sum(overall) / len(overall), 1) if overall else 0
    return result
