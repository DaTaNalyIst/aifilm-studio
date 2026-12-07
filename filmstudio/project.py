"""A project is a folder. Everything needed to resume after a session ends lives in it."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from .util import atomic_write_json, read_json, slugify


class Project:
    def __init__(self, root: Path):
        self.dir = Path(root)
        self.id = self.dir.name
        self.lock = threading.RLock()
        self.plan: dict = read_json(self.dir / "plan.json", {}) or {}
        self.state: dict = read_json(self.dir / "state.json", None) or {"shots": {}, "stage": "new", "approved": False, "fix_rounds": 0}

    # ------------------------------------------------------------ factory
    @classmethod
    def create(cls, projects_dir: Path, title_hint: str) -> "Project":
        pid = f"{time.strftime('%Y%m%d-%H%M')}-{slugify(title_hint, 28)}"
        d = projects_dir / pid
        n = 2
        while d.exists():
            d = projects_dir / f"{pid}-{n}"
            n += 1
        d.mkdir(parents=True)
        return cls(d)

    @staticmethod
    def list(projects_dir: Path) -> list["Project"]:
        if not projects_dir.exists():
            return []
        return [Project(p) for p in sorted(projects_dir.iterdir(), reverse=True) if (p / "plan.json").exists()]

    # ------------------------------------------------------------ paths
    def sub(self, *names: str) -> Path:
        p = self.dir.joinpath(*names)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def voice_dir(self) -> Path: return self.sub("assets", "voice")
    @property
    def key_dir(self) -> Path: return self.sub("assets", "keyframes")
    @property
    def clip_dir(self) -> Path: return self.sub("assets", "clips")
    @property
    def seg_dir(self) -> Path: return self.sub("cut", "segments")
    @property
    def scene_dir(self) -> Path: return self.sub("cut", "scenes")
    @property
    def out_dir(self) -> Path: return self.sub("out")
    @property
    def input_dir(self) -> Path: return self.sub("inputs")

    def voice_sample(self) -> Path | None:
        p = self.input_dir / "voice_sample.wav"
        return p if p.exists() else None

    def music(self) -> Path | None:
        p = self.input_dir / "music.mp3"
        return p if p.exists() else None

    # ------------------------------------------------------------ persistence
    def save_plan(self):
        with self.lock:
            atomic_write_json(self.dir / "plan.json", self.plan)

    def save_state(self):
        with self.lock:
            atomic_write_json(self.dir / "state.json", self.state)

    def set_plan(self, plan: dict):
        with self.lock:
            self.plan = plan
            self.save_plan()

    def shot(self, sid: str) -> dict:
        with self.lock:
            return self.state["shots"].setdefault(sid, {"status": "pending", "attempts": [], "clip": None, "note": "", "bump": 0})

    def update_shot(self, sid: str, **kw):
        with self.lock:
            self.shot(sid).update(kw)
            self.save_state()

    def mark(self, **kw):
        with self.lock:
            self.state.update(kw)
            self.save_state()

    # ------------------------------------------------------------ plan helpers
    def all_shots(self) -> list[dict]:
        return [sh for sc in self.plan["scenes"] for sh in sc["shots"]]

    def scene_of(self, shot: dict) -> dict:
        return next(s for s in self.plan["scenes"] if s["id"] == shot["scene"])

    def parts(self, size: int) -> list[list[dict]]:
        """Group shots into production parts at scene boundaries (checkpoints for long films)."""
        parts, cur = [], []
        for sc in self.plan["scenes"]:
            if cur and len(cur) + len(sc["shots"]) > size:
                parts.append(cur)
                cur = []
            cur += sc["shots"]
        if cur:
            parts.append(cur)
        return parts

    def progress_summary(self) -> str:
        shots = self.all_shots()
        if not shots:
            return "no plan yet"
        done_k = sum(1 for s in shots if self.shot(s["id"]).get("keyframe"))
        vids = [s for s in shots if s["kind"] == "video"]
        done_v = sum(1 for s in vids if self.shot(s["id"]).get("clip") or self.shot(s["id"]).get("clip_failed"))
        return f"keyframes {done_k}/{len(shots)} · clips {done_v}/{len(vids)} · stage: {self.state.get('stage')}"
