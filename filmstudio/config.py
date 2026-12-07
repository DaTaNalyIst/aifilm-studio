"""Configuration. Everything is overridable with environment variables so the same code runs
on Kaggle (2x T4), RunPod/Lambda (any 2-GPU box) or a single big GPU (GPU_LAYOUT=shared)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default=None):
    v = os.environ.get(name)
    return default if v in (None, "") else v


# ------------------------------------------------------------------ quality tiers
# image / video are *preset names* (see models.PRESETS). Sizes are portrait (w, h);
# landscape swaps them. Everything must be a multiple of 32 so every model accepts it.
TIERS = {
    "draft": dict(image="klein4b", video="wan5b", img=(576, 1024), vid=(480, 832),
                  qa_retries=1, interp="fps", label="Draft: fastest, rough motion"),
    "standard": dict(image="klein4b", video="wan14b", img=(768, 1344), vid=(480, 832),
                     qa_retries=2, interp="mci", label="Standard: FLUX.2 klein + Wan 2.2 Lightning"),
    "hq": dict(image="zimage", video="wan14b", hero_video="wan14b_hq", img=(768, 1344), vid=(480, 832),
               qa_retries=2, interp="mci", label="HQ: Z-Image keyframes, full-step Wan hero shots"),
}

# Rough seconds on a free Kaggle T4. Real timings are measured at runtime and blended in
# (see media.Timings), so the plan's estimate gets more accurate the more you use it.
EST_SECONDS = {
    "klein4b": 45, "zimage": 150, "wan14b": 720, "wan14b_hq": 3600, "wan5b": 300,
    "tts_per_audio_sec": 1.0, "tts_load": 120, "model_swap": 150, "assemble_per_min": 90,
}

# Languages Chatterbox Multilingual can speak
VOICE_LANGS = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"}

WORDS_PER_SECOND = {"en": 2.5, "default": 2.3}


@dataclass
class Config:
    home: Path
    scratch: Path
    brain_model: str = "qwen3.5:9b"
    brain_ctx: int = 16384
    ollama_url: str = "http://127.0.0.1:11434"
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_ref: str = "v0.38.2"
    gpu_layout: str = "split"          # split: brain on GPU 0, media on GPU 1. shared: one GPU for all.
    brain_gpu: str = "0"
    media_gpu: str = "1"
    voice_engine: str = "chatterbox"   # "chatterbox" | "fake" (tests)
    hf_endpoint: str = "https://huggingface.co"
    hf_token: str | None = None
    profile_scale: float = 1.0         # tests render tiny; keep 1.0 for real output
    part_size: int = 24                # shots per production part (checkpoint + progress preview)
    auto_fix: bool = True              # one automatic reshoot round after final review
    idle_minutes: int = 30
    max_hours: float = 11.5
    telegram_token: str | None = None
    allowed_users: set = field(default_factory=set)

    # ---- derived paths
    @property
    def projects_dir(self) -> Path: return self.home / "projects"
    @property
    def outputs_dir(self) -> Path: return self.home / "outputs"
    @property
    def logs_dir(self) -> Path: return self.home / "logs"
    @property
    def comfy_dir(self) -> Path: return self.scratch / "ComfyUI"
    @property
    def models_dir(self) -> Path: return self.comfy_dir / "models"
    @property
    def voice_env(self) -> Path: return self.scratch / "voice_env"
    @property
    def frames_dir(self) -> Path: return self.scratch / "frames"
    @property
    def split(self) -> bool: return self.gpu_layout == "split" and self.brain_gpu != self.media_gpu
    @property
    def brain_keep_alive(self) -> str: return "24h" if self.split else "0"

    def ensure_dirs(self):
        for p in (self.projects_dir, self.outputs_dir, self.logs_dir, self.frames_dir, self.scratch):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls) -> "Config":
        on_kaggle = Path("/kaggle/working").exists()
        home = Path(_env("FILMSTUDIO_HOME", "/kaggle/working/studio_data" if on_kaggle else str(Path.home() / "filmstudio_data")))
        scratch = Path(_env("FILMSTUDIO_SCRATCH", "/kaggle/temp/studio" if on_kaggle else str(home / "scratch")))
        users = {int(x) for x in str(_env("TELEGRAM_ALLOWED_USERS", "")).replace(" ", "").split(",") if x.strip().lstrip("-").isdigit()}
        c = cls(
            home=home, scratch=scratch,
            brain_model=_env("BRAIN_MODEL", "qwen3.5:9b"),
            brain_ctx=int(_env("BRAIN_CTX", 16384)),
            ollama_url=_env("OLLAMA_URL", "http://127.0.0.1:11434"),
            comfy_url=_env("COMFY_URL", "http://127.0.0.1:8188"),
            comfy_ref=_env("COMFY_REF", "v0.38.2"),
            gpu_layout=_env("GPU_LAYOUT", "split"),
            brain_gpu=_env("BRAIN_GPU", "0"),
            media_gpu=_env("MEDIA_GPU", "1"),
            voice_engine=_env("VOICE_ENGINE", "chatterbox"),
            hf_endpoint=_env("HF_ENDPOINT", "https://huggingface.co").rstrip("/"),
            hf_token=_env("HF_TOKEN"),
            profile_scale=float(_env("PROFILE_SCALE", 1.0)),
            part_size=int(_env("PART_SIZE", 24)),
            auto_fix=str(_env("AUTO_FIX", "1")) not in ("0", "false", "False"),
            idle_minutes=int(_env("IDLE_MINUTES", 30)),
            max_hours=float(_env("MAX_HOURS", 11.5)),
            telegram_token=_env("TELEGRAM_BOT_TOKEN"),
            allowed_users=users,
        )
        c.ensure_dirs()
        return c


def words_per_second(lang: str, tone: str = "") -> float:
    base = WORDS_PER_SECOND.get((lang or "en").lower()[:2], WORDS_PER_SECOND["default"])
    t = (tone or "").lower()
    if any(k in t for k in ("energetic", "fast", "hype", "punchy", "excited")):
        base += 0.3
    if any(k in t for k in ("calm", "slow", "soothing", "gentle", "reflective", "documentary")):
        base -= 0.2
    return base
