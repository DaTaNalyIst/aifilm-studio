"""Production: executes an approved plan against its own plan.

    voice -> [per part: keyframes (+brain QA) -> video clips (+brain QA) -> cut] -> master -> review -> export

* GPU 1 (media) renders one thing at a time. GPU 0 (brain) reviews finished renders *while the next one
  is rendering*, and asks for a re-render when a keyframe or clip fails the rubric.
* Every shot's state is saved after every step, so a session that dies resumes where it stopped.
* Parts (groups of scenes) are checkpoints: a long film produces rough-cut previews as it goes."""
from __future__ import annotations

import itertools
import queue
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import prompts as P
from . import qa as QA
from .config import TIERS
from .cutter import (FPS, OVERLAP_S, Cutter, boundary_kinds, build_ass, build_srt, build_timeline, build_voice_track, chapters_text,
                     make_thumbnail, mix_audio)
from .plan import plan_markdown
from .profiles import PROFILES, VERTICAL, aspect_of, master_size, primary_target
from .util import CancelToken, Cancelled, atomic_write_json, clean_tts, log, stable_seed
from .voice import voice_profile


class Production:
    def __init__(self, studio, project, progress=None, cancel: CancelToken | None = None):
        self.s, self.proj = studio, project
        self.cfg = studio.cfg
        self.cancel = cancel or CancelToken()
        self.p = progress or (lambda stage, done, total, msg="": log.info("%s %s/%s %s", stage, done, total, msg))
        self.plan = project.plan
        br = self.plan["brief"]
        self.tier = TIERS[br["quality"]]
        portrait = aspect_of(primary_target(br["targets"])) == "portrait"
        swap = (lambda wh: wh) if portrait else (lambda wh: (wh[1], wh[0]))
        self.img_wh, self.vid_wh = swap(self.tier["img"]), swap(self.tier["vid"])
        self.W, self.H = master_size(br["targets"], self.cfg.profile_scale)
        self.cutter = Cutter(self.cfg, project, self.tier["interp"])
        self.cpu = ThreadPoolExecutor(1, thread_name_prefix="cut")
        self.tl: dict = {}
        self.voice: dict = {}
        self.qa_on = self.tier["qa_retries"] > 0 and self.s.brain.alive()

    # ============================================================ public
    def run(self) -> dict:
        """Run (or resume) everything. Returns {"files": {...}, "review": {...}}."""
        try:
            self.stage_voice()
            futures = []
            parts = self.proj.parts(self.cfg.part_size)
            for k, part in enumerate(parts):
                self.cancel.check()
                self.stage_keyframes(part, f"part {k+1}/{len(parts)}")
                self.stage_clips(part, f"part {k+1}/{len(parts)}")
                futures.append(self.cpu.submit(self.cut_part, part))
                self.proj.mark(stage=f"part {k+1}/{len(parts)} rendered")
            for f in futures:
                f.result()
            return self.finalize()
        finally:
            self.cpu.shutdown(wait=False)

    def reshoot(self, scene_ids: list[str], note: str = "", per_scene_notes: dict | None = None) -> None:
        shots = [sh for sh in self.proj.all_shots() if sh["scene"] in scene_ids]
        for sh in shots:
            n = (per_scene_notes or {}).get(sh["scene"], note)
            if n:
                self.s.director.rewrite_shot(self.plan, sh, n)
            st = self.proj.shot(sh["id"])
            self.proj.update_shot(sh["id"], status="pending", attempts=[], keyframe=None, clip=None, clip_failed=False, bump=st.get("bump", 0) + 1)
        self.proj.save_plan()
        self.stage_keyframes(shots, "reshoot")
        self.stage_clips([s for s in shots], "reshoot")

    # ============================================================ stage: voice
    def stage_voice(self):
        self.s.models.prefetch(self.tier["image"])               # download image weights while the voice is rendering
        lines = [{"id": s["id"], "text": clean_tts(s["text"])} for sc in self.plan["scenes"] for s in sc["sentences"]]
        prof = voice_profile(self.plan, self.proj.voice_sample())
        self.proj.mark(stage="voice")
        self.p("voice", 0, len(lines), "synthesising narration")
        self.voice = self.s.media.synth(lines, self.proj.voice_dir, prof, cancel=self.cancel,
                                        on_progress=lambda d, t: self.p("voice", d, t, "narration"), say=lambda m: self.p("voice", 0, len(lines), m))
        self.tl = build_timeline(self.plan, self.voice, FPS)
        self.proj.mark(timeline_s=round(self.tl["total_s"], 1))
        self.p("voice", len(lines), len(lines), f"narration {self.tl['total_s']:.0f}s")

    # ============================================================ generic render+review loop
    def _loop(self, ids: list[str], render, review, finalize, fail, retries: int, label: str):
        if not ids:
            return
        mq: queue.PriorityQueue = queue.PriorityQueue()
        cnt = itertools.count()
        for sid in ids:
            mq.put((1, next(cnt), sid, 0))
        left = [len(ids)]
        lock = threading.Lock()
        qa_q: queue.Queue = queue.Queue()

        def settle(sid, attempt, res):
            try:
                verdict = review(sid, attempt, res) if self.qa_on else {"passed": True, "avg": 3.5}
            except Cancelled:
                raise
            except Exception as e:
                log.warning("review of %s failed (%s); accepting", sid, e)
                verdict = {"passed": True, "avg": 3.0}
            if verdict["passed"] or attempt >= retries:
                finalize(sid)
                with lock:
                    left[0] -= 1
                    self.p(label, len(ids) - left[0], len(ids), sid)
            else:
                mq.put((0, next(cnt), sid, attempt + 1))        # retries jump the queue

        def reviewer():
            while True:
                it = qa_q.get()
                if it is None:
                    return
                try:
                    settle(*it)
                except Exception as e:
                    log.error("reviewer crashed: %s", e)
                    with lock:
                        left[0] -= 1

        th = None
        if self.qa_on and self.cfg.split:
            th = threading.Thread(target=reviewer, daemon=True, name=f"qa-{label}")
            th.start()
        elif self.qa_on:
            self.s.media.comfy.free()
        try:
            while left[0] > 0:
                self.cancel.check()
                try:
                    _, _, sid, attempt = mq.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    res = render(sid, attempt)
                except Cancelled:
                    raise
                except Exception as e:
                    log.error("%s %s failed: %s", label, sid, e)
                    fail(sid, e)
                    with lock:
                        left[0] -= 1
                        self.p(label, len(ids) - left[0], len(ids), f"{sid} failed")
                    continue
                if th:
                    qa_q.put((sid, attempt, res))
                else:
                    settle(sid, attempt, res)
        finally:
            if th:
                qa_q.put(None)
                th.join(timeout=300)

    # ============================================================ stage: keyframes
    def stage_keyframes(self, shots: list[dict], label: str):
        todo = [s for s in shots if not (self.proj.shot(s["id"]).get("keyframe") and Path(self.proj.shot(s["id"])["keyframe"]).exists())]
        if not todo:
            return
        by_id = {s["id"]: s for s in todo}
        self.proj.mark(stage=f"keyframes {label}")
        self.s.models.prefetch(self.tier["video"])               # video weights download while images render
        preset = self.tier["image"]

        def render(sid, attempt):
            sh = by_id[sid]
            st = self.proj.shot(sid)
            sc = self.proj.scene_of(sh)
            fix = st["attempts"][-1].get("fix", "") if attempt and st["attempts"] else ""
            prompt = P.keyframe_prompt(self.plan, sc, sh, fix)
            seed = stable_seed(self.proj.id, sid, st.get("bump", 0), attempt)
            path = self.proj.key_dir / f"{sid}_a{attempt}.png"
            self.s.media.keyframe(preset, prompt, *self.img_wh, seed, path, cancel=self.cancel)
            att = {"path": str(path), "prompt": prompt, "seed": seed, "avg": 3.5, "passed": True, "issues": [], "fix": ""}
            with self.proj.lock:
                st["attempts"].append(att)
                self.proj.save_state()
            return att

        def review(sid, attempt, att):
            sh = by_id[sid]
            v = QA.qa_keyframe(self.s.brain, Path(att["path"]), self.plan, self.proj.scene_of(sh), sh)
            att.update(avg=v["avg"], passed=v["passed"], issues=v["issues"], fix=v["fix"])
            self.proj.update_shot(sid)
            return v

        def finalize(sid):
            st = self.proj.shot(sid)
            best = max(st["attempts"], key=lambda a: (a["passed"], a["avg"]))
            final = self.proj.key_dir / f"{sid}.png"
            shutil.copy(best["path"], final)
            self.proj.update_shot(sid, keyframe=str(final), status="keyframe")

        def fail(sid, e):
            self.proj.update_shot(sid, status="failed", error=str(e)[:300])

        self._loop([s["id"] for s in todo], render, review, finalize, fail, self.tier["qa_retries"], f"keyframes {label}")
        bad = [s["id"] for s in todo if not self.proj.shot(s["id"]).get("keyframe")]
        if bad:
            raise RuntimeError(f"Keyframe rendering failed for {', '.join(bad[:5])}. See logs.")

    # ============================================================ stage: clips
    def stage_clips(self, shots: list[dict], label: str):
        todo = [s for s in shots if s["kind"] == "video" and not self.proj.shot(s["id"]).get("clip")
                and not self.proj.shot(s["id"]).get("clip_failed")]
        if not todo:
            return
        by_id = {s["id"]: s for s in todo}
        self.proj.mark(stage=f"clips {label}")
        retries = min(1, self.tier["qa_retries"])

        def preset_of(sh):
            return sh.get("video_preset") or self.tier["video"]

        def render(sid, attempt):
            sh = by_id[sid]
            st = self.proj.shot(sid)
            seed = stable_seed(self.proj.id, sid, "clip", st.get("bump", 0), attempt)
            dest = self.proj.clip_dir / f"{sid}_a{attempt}.mp4"
            meta = self.s.media.clip(preset_of(sh), P.video_prompt(sh), Path(st["keyframe"]), *self.vid_wh, seed, dest, cancel=self.cancel)
            meta.update(passed=True, avg=3.5)
            with self.proj.lock:
                st.setdefault("clip_attempts", []).append(meta)
                self.proj.save_state()
            return meta

        def review(sid, attempt, meta):
            v = QA.qa_clip(self.s.brain, [Path(p) for p in meta["probe"]], by_id[sid], self.proj.clip_dir)
            meta.update(avg=v["avg"], passed=v["passed"], min=v.get("min", 3), issues=v["issues"])
            self.proj.update_shot(sid)
            return v

        def finalize(sid):
            st = self.proj.shot(sid)
            best = max(st["clip_attempts"], key=lambda a: (a["passed"], a["avg"]))
            if not best["passed"] and best.get("min", 3) <= 2:      # unusable motion: fall back to a Ken Burns still
                self.proj.update_shot(sid, clip=None, clip_failed=True)
            else:
                self.proj.update_shot(sid, clip=best, clip_failed=False)

        def fail(sid, e):
            self.proj.update_shot(sid, clip=None, clip_failed=True, error=str(e)[:300])   # degrade gracefully, never block the film

        self._loop([s["id"] for s in todo], render, review, finalize, fail, retries, f"clips {label}")

    # ============================================================ cut
    def _tail(self, kinds: list[str], i: int) -> int:
        return round(OVERLAP_S[kinds[i]] * FPS) if i < len(kinds) else 0

    def cut_part(self, part: list[dict]):
        ids = {s["scene"] for s in part}
        kinds = boundary_kinds(self.plan)
        for i, sc_tl in enumerate(self.tl["scenes"]):
            if sc_tl["id"] in ids:
                self.cancel.check()
                self.cutter.cut_scene(sc_tl, self.W, self.H, FPS, self._tail(kinds, i))
        self.p("cut", 1, 1, "part cut")

    # ============================================================ master / review / export
    def build_master(self) -> tuple[Path, Path]:
        kinds = boundary_kinds(self.plan)
        scene_files = [self.cutter.cut_scene(sc, self.W, self.H, FPS, self._tail(kinds, i)) for i, sc in enumerate(self.tl["scenes"])]
        cut = self.proj.sub("cut")
        self.p("assemble", 0, 3, "mixing audio")
        vwav = cut / "voice_track.wav"
        build_voice_track(self.tl, self.voice, vwav)
        mv, ma = cut / "master_video.mp4", cut / "master_audio.m4a"
        mix_audio(vwav, self.proj.music(), self.tl["total_s"], -14.0, ma)
        self.p("assemble", 1, 3, "joining scenes")
        self.cutter.master_video(scene_files, kinds, FPS, mv)
        self.p("assemble", 2, 3, "master ready")
        return mv, ma

    def review(self, master_v: Path) -> dict:
        self.p("review", 0, 1, "reviewing the cut against the plan")
        tiles = []
        for sc in self.tl["scenes"]:
            t = (sc["start"] + sc["end"]) / 2
            tiles.append((sc["id"], self.cutter.frame_at(master_v, min(t, self.tl["total_s"] - 0.1), self.proj.sub("cut", "review") / f"{sc['id']}.jpg")))
        sheets = [QA.contact_sheet(tiles[i:i + 12], self.proj.sub("cut", "review") / f"sheet_{i // 12 + 1}.jpg") for i in range(0, len(tiles), 12)]
        rev = QA.review_film(self.s.brain, self.plan, sheets)
        rev["sheets"] = [str(s) for s in sheets]
        self.proj.mark(review=rev)
        return rev

    def finalize(self) -> dict:
        mv, ma = self.build_master()
        rev: dict = {}
        if self.qa_on:
            rev = self.review(mv)
            bad = {sid: r for sid, r in rev["scenes"].items() if r["coherence"] <= 2}
            if bad and self.cfg.auto_fix and self.proj.state.get("fix_rounds", 0) < 1:
                ids = list(bad)[:4]
                self.proj.mark(fix_rounds=1)
                self.p("fix", 0, len(ids), f"re-shooting weak scenes: {', '.join(ids)}")
                self.reshoot(ids, per_scene_notes={sid: (bad[sid]["fix"] or "; ".join(bad[sid]["issues"])) for sid in ids})
                mv, ma = self.build_master()
                rev = self.review(mv)
        files = self.export(mv, ma)
        self.proj.mark(stage="done", outputs=files)
        return {"files": files, "review": rev}

    def export(self, mv: Path, ma: Path) -> dict:
        br, plan, meta = self.plan["brief"], self.plan, self.plan.get("meta", {})
        out = self.cfg.outputs_dir / self.proj.id
        out.mkdir(parents=True, exist_ok=True)
        files: dict = {}
        self.p("export", 0, len(br["targets"]) + 1, "captions & thumbnails")
        srt = out / "captions.srt"
        srt.write_text(build_srt(self.tl), encoding="utf-8")
        files["captions"] = str(srt)
        done: dict[tuple, Path] = {}
        for i, t in enumerate(br["targets"]):
            pr = PROFILES[t]
            scaled_wh = (round(pr["w"] * self.cfg.profile_scale), round(pr["h"] * self.cfg.profile_scale))
            ass = None
            if pr["captions"] == "burn":
                ass = out / f"captions_{t}.ass"
                ass.write_text(build_ass(self.tl, pr["caption_style"], *scaled_wh), encoding="utf-8")
            key = (pr["w"], pr["h"], pr["captions"])
            dst = out / pr["filename"]
            if key in done:                                     # TikTok and Shorts share one encode
                shutil.copy(done[key], dst)
            else:
                self.p("export", i, len(br["targets"]) + 1, f"encoding {pr['label']}")
                self.cutter.export(t, mv, ma, dst, ass, (self.W, self.H), self.cfg.profile_scale)
                done[key] = dst
            files[t] = str(dst)
        first = br["targets"][0]
        vertical = first in VERTICAL
        prev = self.cutter.telegram_preview(Path(files[first]), out / "telegram_preview.mp4", vertical)
        files["preview"] = str(prev)
        hero = self._hero_keyframe()
        if hero:
            tt = meta.get("thumbnail_text", "")
            if "youtube" in br["targets"]:
                make_thumbnail(hero, tt, out / "thumbnail.jpg", (1280, 720))
                files["thumbnail"] = str(out / "thumbnail.jpg")
            if vertical:
                make_thumbnail(hero, "", out / "cover.jpg", (1080, 1920))
                files["cover"] = str(out / "cover.jpg")
        md = {"title": meta.get("title") or plan["bible"]["title"], "description": meta.get("description", ""),
              "tags": meta.get("tags", []), "hashtags": meta.get("hashtags", []), "language": br["language"],
              "duration_s": round(self.tl["total_s"], 1), "warnings": plan.get("warnings", []), "platforms": {}}
        for t in br["targets"]:
            md["platforms"][t] = {"file": PROFILES[t]["filename"], "note": PROFILES[t]["note"]}
        if "youtube" in br["targets"]:
            md["youtube_description"] = f"{md['description']}\n\n{chapters_text(plan, self.tl)}\n\n{' '.join(md['hashtags'])}"
        if vertical:
            md["caption"] = f"{md['title']} {' '.join(md['hashtags'])}".strip()
        atomic_write_json(out / "metadata.json", md)
        (out / "plan.md").write_text(plan_markdown(plan), encoding="utf-8")
        files["metadata"], files["plan"] = str(out / "metadata.json"), str(out / "plan.md")
        self.p("export", len(br["targets"]) + 1, len(br["targets"]) + 1, "done")
        return files

    def _hero_keyframe(self) -> Path | None:
        shots = self.proj.all_shots()
        for sh in shots[:1] + shots:
            k = self.proj.shot(sh["id"]).get("keyframe")
            if k and Path(k).exists():
                return Path(k)
        return None
