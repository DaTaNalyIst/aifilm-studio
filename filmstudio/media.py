"""Media GPU gateway. Voice, keyframes and video clips all run on the MEDIA GPU, strictly one at a
time, so they never fight each other for memory. The brain GPU is not touched from here."""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from . import comfy as C
from .comfy import CLIP_SPEC, Comfy, ComfyOOM
from .config import EST_SECONDS
from .models import ModelStore
from .util import Cancelled, atomic_write_json, ffmpeg, log, read_json


class Timings:
    """Measured seconds per preset (exponential moving average), blended into plan estimates."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def record(self, key: str, seconds: float):
        with self.lock:
            d = read_json(self.path, {}) or {}
            d[key] = round(0.6 * d[key] + 0.4 * seconds if key in d else seconds, 1)
            atomic_write_json(self.path, d)

    def estimates(self) -> dict:
        return read_json(self.path, {}) or {}


class Media:
    def __init__(self, cfg, comfy: Comfy, models: ModelStore, voice):
        self.cfg, self.comfy, self.models, self.voice = cfg, comfy, models, voice
        self.gpu = threading.RLock()
        self.timings = Timings(cfg.home / "timings.json")
        self.busy = ""          # what the GPU is doing right now (for /status)

    # ------------------------------------------------------------ voice
    def synth(self, lines, out_dir: Path, prof: dict, **kw):
        with self.gpu:
            self.busy = "narration voice"
            t0 = time.time()
            try:
                self.comfy.free()          # return VRAM before the voice process starts
                res = self.voice.synth(lines, out_dir, prof, **kw)
            finally:
                self.busy = ""
            chars = sum(r["dur"] for r in res.values())
            if chars > 5:
                self.timings.record("tts_per_audio_sec", (time.time() - t0 - 0) / chars)
            return res

    # ------------------------------------------------------------ keyframes
    def keyframe(self, preset: str, prompt: str, w: int, h: int, seed: int, dest: Path, *, cancel=None, on_progress=None) -> Path:
        self.models.ensure(preset, on_progress=on_progress, cancel=cancel)
        with self.gpu:
            self.busy = f"keyframe ({preset})"
            t0 = time.time()
            try:
                tmp = self.cfg.frames_dir / f"kf_{dest.stem}"
                shutil.rmtree(tmp, ignore_errors=True)
                graph = (C.wf_klein if preset == "klein4b" else C.wf_zimage)(prompt, w, h, seed, f"fs_{dest.stem}")
                imgs = self.comfy.run(graph, tmp, dest.stem, cancel=cancel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(imgs[0], dest)
                shutil.rmtree(tmp, ignore_errors=True)
            finally:
                self.busy = ""
            self.timings.record(preset, time.time() - t0)
            return dest

    # ------------------------------------------------------------ video
    def clip(self, preset: str, prompt: str, keyframe: Path, w: int, h: int, seed: int, dest: Path, *,
             cancel=None, on_progress=None) -> dict:
        """Image-to-video from an approved keyframe. Returns {"mp4","fps","frames","probe": [first, mid, last]}."""
        quant = "Q4_K_M"
        for attempt in range(2):
            self.models.ensure(preset, quant, on_progress=on_progress, cancel=cancel)
            with self.gpu:
                self.busy = f"video clip ({preset})"
                t0 = time.time()
                try:
                    frames_n, fps = CLIP_SPEC[preset]
                    name = self.comfy.upload(keyframe, f"fs_{dest.stem}.png")
                    prefix = f"fs_{dest.stem}"
                    if preset == "wan5b":
                        graph = C.wf_wan5b_i2v(prompt, name, w, h, frames_n, seed, prefix)
                    else:
                        graph = C.wf_wan_i2v(prompt, name, w, h, frames_n, seed, prefix, lightning=(preset == "wan14b"), quant=quant)
                    tmp = self.cfg.frames_dir / f"clip_{dest.stem}"
                    shutil.rmtree(tmp, ignore_errors=True)
                    try:
                        frames = self.comfy.run(graph, tmp, "f", cancel=cancel, timeout=7200)
                    except ComfyOOM:
                        self.comfy.free()
                        if quant != "Q3_K_M" and preset.startswith("wan14b"):
                            log.warning("clip %s: out of memory, retrying with Q3_K_M", dest.stem)
                            quant = "Q3_K_M"
                            continue
                        raise
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    ffmpeg(["-framerate", fps, "-i", tmp / "f_%05d.png", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", dest])
                    probe = []
                    for tag, idx in (("first", 0), ("mid", len(frames) // 2), ("last", len(frames) - 1)):
                        p = dest.with_name(f"{dest.stem}_{tag}.png")
                        shutil.copy(frames[idx], p)
                        probe.append(p)
                    shutil.rmtree(tmp, ignore_errors=True)
                finally:
                    self.busy = ""
                self.timings.record(preset, time.time() - t0)
                return {"mp4": str(dest), "fps": fps, "frames": len(frames), "probe": [str(p) for p in probe], "quant": quant}
        raise ComfyOOM("clip generation ran out of memory")
