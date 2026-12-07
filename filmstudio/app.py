"""Studio: one object that wires the two halves together.

    INTELLIGENCE (GPU 0)  Brain + Director       -> plans, writes, reviews
    MEDIA        (GPU 1)  Media (ComfyUI + voice) -> renders, one job at a time
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from .brain import Brain
from .comfy import Comfy
from .config import TIERS, Config
from .media import Media
from .models import ModelStore
from .pipeline import Production
from .plan import Director, allocate_motion, plan_markdown
from .profiles import target_warnings
from .project import Project
from .util import CancelToken, log
from .voice import Voice


def gpu_stats() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5:
            rows.append({"index": p[0], "name": p[1], "used_gb": round(int(p[2]) / 1024, 1), "total_gb": round(int(p[3]) / 1024, 1), "util": int(p[4])})
    return rows


class Studio:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config.load()
        self.t_start = time.time()
        self.brain = Brain(self.cfg)
        self.comfy = Comfy(self.cfg.comfy_url)
        self.models = ModelStore(self.cfg)
        self.voice = Voice(self.cfg)
        self.media = Media(self.cfg, self.comfy, self.models, self.voice)
        self.director = Director(self.brain, self.cfg, timings=self.media.timings.estimates)

    # ------------------------------------------------------------ planning
    def _director(self, progress=None) -> Director:
        return Director(self.brain, self.cfg, progress, timings=self.media.timings.estimates)

    def new_project(self, text: str, progress=None) -> Project:
        d = self._director(progress)
        brief = d.make_brief(text)
        proj = Project.create(self.cfg.projects_dir, brief["topic"])
        plan = d.make_plan(brief, proj.id)
        proj.set_plan(plan)
        self._apply_defaults(proj)
        proj.mark(stage="planned")
        return proj

    def revise(self, proj: Project, feedback: str, progress=None) -> Project:
        plan = self._director(progress).revise(proj.plan, feedback)
        proj.set_plan(plan)
        proj.mark(stage="planned", approved=False)
        return proj

    def _apply_defaults(self, proj: Project):
        d = self.cfg.home / "defaults"
        for name in ("voice_sample.wav", "music.mp3"):
            if (d / name).exists() and not (proj.input_dir / name).exists():
                shutil.copy(d / name, proj.input_dir / name)

    def set_option(self, proj: Project, *, tier: str | None = None, hours: float | None = None, targets: list[str] | None = None):
        br = proj.plan["brief"]
        if tier:
            if tier not in TIERS:
                raise ValueError(f"tier must be one of {', '.join(TIERS)}")
            br["quality"] = tier
        if hours:
            br["gpu_hours"] = float(hours)
        if targets:
            br["targets"] = targets
        allocate_motion(proj.plan, self.cfg, self.media.timings.estimates())
        proj.plan["warnings"] = target_warnings(br["targets"], proj.plan["render"]["est_audio_s"])
        proj.save_plan()

    # ------------------------------------------------------------ production
    def produce(self, proj: Project, progress=None, cancel: CancelToken | None = None) -> dict:
        proj.mark(approved=True)
        return Production(self, proj, progress, cancel).run()

    def reshoot(self, proj: Project, scene_ids: list[str], note: str, progress=None, cancel=None) -> dict:
        prod = Production(self, proj, progress, cancel)
        prod.stage_voice()
        prod.reshoot(scene_ids, note)
        return prod.finalize()

    # ------------------------------------------------------------ info
    def get_project(self, pid: str | None) -> Project | None:
        if pid and (self.cfg.projects_dir / pid / "plan.json").exists():
            return Project(self.cfg.projects_dir / pid)
        return None

    def hours_used(self) -> float:
        return (time.time() - self.t_start) / 3600

    def doctor(self) -> list[tuple[bool, str]]:
        """Preflight: everything that would otherwise fail halfway through a render."""
        from .comfy import REQUIRED_NODES
        from .util import disk_free_gb
        out: list[tuple[bool, str]] = []
        ff = shutil.which("ffmpeg")
        libass = ff and "--enable-libass" in subprocess.run(["ffmpeg", "-hide_banner", "-buildconf"], capture_output=True, text=True).stdout
        out.append((bool(ff and libass), "ffmpeg with libass (burned-in captions)" if ff else "ffmpeg missing"))
        out.append((self.cfg.split or self.cfg.gpu_layout == "shared", f"GPU layout: {'split (brain GPU %s / media GPU %s)' % (self.cfg.brain_gpu, self.cfg.media_gpu) if self.cfg.split else 'shared (one GPU does everything, slower)'}"))
        out.append((self.brain.alive(), f"brain server (Ollama) reachable"))
        out.append((self.brain.has_model(), f"brain model {self.cfg.brain_model} pulled"))
        up = self.comfy.alive()
        out.append((up, "ComfyUI reachable"))
        if up:
            for preset in sorted({t[k] for t in TIERS.values() for k in ("image", "video")} | {"wan14b_hq"}):
                miss = self.comfy.missing_nodes(preset)
                out.append((not miss, f"ComfyUI nodes for {preset}" + (f" MISSING: {', '.join(miss)} (update ComfyUI / COMFY_REF)" if miss else "")))
        out.append((self.voice.env_ready(), "voice environment installed (installs on first production if not)"))
        out.append((disk_free_gb(self.cfg.models_dir) > 25, f"scratch disk free: {disk_free_gb(self.cfg.models_dir):.0f} GB (models are evicted LRU when short)"))
        return out

    def health(self) -> dict:
        return {"brain": self.brain.alive(), "brain_model_present": self.brain.has_model(), "comfy": self.comfy.alive(),
                "gpus": gpu_stats(), "busy": self.media.busy, "hours": round(self.hours_used(), 2),
                "layout": "split" if self.cfg.split else "shared"}
