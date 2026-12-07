"""Cloud bootstrap (Kaggle 2x T4, or any Linux box with two GPUs).

    GPU 0  ->  Ollama  (brain)      CUDA_VISIBLE_DEVICES is set per *process*, so the two services
    GPU 1  ->  ComfyUI (media)      cannot see, load onto, or evict each other's GPU.

Every step is idempotent: re-running the setup cell skips what is installed and restarts only what is down."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

from .config import Config
from .util import log, run


def sh(cmd: str, check=True, timeout=None, env=None):
    log.info("$ %s", cmd[:160])
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd[:120]}\n{(p.stderr or p.stdout)[-800:]}")
    return p


def check_gpus(cfg: Config) -> list[str]:
    p = sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader", check=False)
    gpus = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    if not gpus:
        raise RuntimeError("No GPU found. Set the accelerator to 'GPU T4 x2' and restart the session.")
    if cfg.split and len(gpus) < 2:
        raise RuntimeError("Split layout needs two GPUs (brain + media). Pick 'GPU T4 x2', or set GPU_LAYOUT=shared for one big GPU.")
    return gpus


def ensure_system():
    if not shutil.which("ffmpeg") or "libass" not in sh("ffmpeg -hide_banner -buildconf", check=False).stdout:
        sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg fonts-dejavu-core zstd git", check=False, timeout=900)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not available and could not be installed.")
    sh("pip install -q requests pillow numpy", check=False, timeout=600)


# ------------------------------------------------------------------ brain (GPU 0)
def install_ollama():
    if shutil.which("ollama"):
        return
    sh("curl -fsSL https://ollama.com/install.sh | sh", timeout=900)


def start_ollama(cfg: Config) -> subprocess.Popen | None:
    if _up(cfg.ollama_url + "/api/tags"):
        return None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(cfg.brain_gpu), "OLLAMA_HOST": cfg.ollama_url.replace("http://", ""),
           "OLLAMA_KEEP_ALIVE": cfg.brain_keep_alive, "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
           "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    lg = open(cfg.logs_dir / "ollama.log", "a")
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=lg, stderr=lg)
    _wait(cfg.ollama_url + "/api/tags", 120, "Ollama")
    return proc


def pull_brain(cfg: Config):
    env = {**os.environ, "OLLAMA_HOST": cfg.ollama_url.replace("http://", "")}
    run(["ollama", "pull", cfg.brain_model], env=env, timeout=3600)


def warm_brain(cfg: Config):
    """Load the brain onto its GPU and confirm it fits entirely in VRAM."""
    r = requests.post(f"{cfg.ollama_url}/api/chat", json={"model": cfg.brain_model, "stream": False, "think": False,
                      "messages": [{"role": "user", "content": "Reply with the single word OK."}], "keep_alive": cfg.brain_keep_alive,
                      "options": {"num_ctx": cfg.brain_ctx, "num_predict": 8}}, timeout=600)
    r.raise_for_status()
    ps = requests.get(f"{cfg.ollama_url}/api/ps", timeout=10).json().get("models", [])
    for m in ps:
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        log.info("brain loaded: %.1f GB, %.0f%% on GPU", size / 1e9, 100 * vram / max(size, 1))
        if size and vram < 0.98 * size:
            log.warning("Part of the brain runs on the CPU. Set BRAIN_MODEL=qwen3.5:4b or lower BRAIN_CTX.")
    return r.json().get("message", {}).get("content", "")


# ------------------------------------------------------------------ media (GPU 1)
def install_comfy(cfg: Config):
    d = cfg.comfy_dir
    if not (d / "main.py").exists():
        sh(f"git clone --depth 1 --branch {cfg.comfy_ref} https://github.com/comfyanonymous/ComfyUI.git {d}", timeout=900)
        reqs = [l for l in (d / "requirements.txt").read_text().splitlines() if l.strip() and not l.lower().startswith(("torch", "#"))]
        (d / "requirements.nobase.txt").write_text("\n".join(reqs))     # keep the notebook's own torch build
        sh(f"{sys.executable} -m pip install -q -r {d / 'requirements.nobase.txt'}", timeout=1800)
    gguf = d / "custom_nodes" / "ComfyUI-GGUF"
    if not gguf.exists():
        sh(f"git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git {gguf}", timeout=600)
        sh(f"{sys.executable} -m pip install -q -r {gguf / 'requirements.txt'}", timeout=600)


def start_comfy(cfg: Config) -> subprocess.Popen | None:
    if _up(cfg.comfy_url + "/system_stats"):
        return None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(cfg.media_gpu)}
    lg = open(cfg.logs_dir / "comfyui.log", "a")
    port = cfg.comfy_url.rsplit(":", 1)[1]
    # No --force-fp16: Z-Image produces black frames under forced fp16 on T4; ComfyUI picks the right dtype itself.
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", port, "--disable-auto-launch"],
                            cwd=cfg.comfy_dir, env=env, stdout=lg, stderr=lg)
    _wait(cfg.comfy_url + "/system_stats", 240, "ComfyUI")
    return proc


# ------------------------------------------------------------------ helpers
def _up(url: str) -> bool:
    try:
        return requests.get(url, timeout=3).ok
    except requests.RequestException:
        return False


def _wait(url: str, secs: int, name: str):
    t0 = time.time()
    while time.time() - t0 < secs:
        if _up(url):
            return
        time.sleep(2)
    raise RuntimeError(f"{name} did not start within {secs}s. See the logs folder.")


def restore_state(cfg: Config) -> int:
    """Bring projects back from a previous notebook version attached as an input (Add Input -> Your Work)."""
    n = 0
    inp = Path("/kaggle/input")
    if not inp.exists():
        return 0
    for src in inp.glob("**/studio_data/projects/*"):
        dst = cfg.projects_dir / src.name
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
            n += 1
    for f in inp.glob("**/studio_data/timings.json"):
        if not (cfg.home / "timings.json").exists():
            shutil.copy(f, cfg.home / "timings.json")
    return n


def prune_project(project_dir: Path):
    """Drop what can be rebuilt from the plan + saved renders, so a saved notebook version stays small."""
    for sub in ("cut/segments", "cut/scenes", "cut/review"):
        shutil.rmtree(project_dir / sub, ignore_errors=True)
    for f in (project_dir / "assets" / "keyframes").glob("*_a[0-9]*.png"):
        f.unlink(missing_ok=True)


def setup_all(cfg: Config, *, install_voice: bool = False):
    """The whole setup: returns the running processes so the notebook can keep them referenced."""
    cfg.ensure_dirs()
    gpus = check_gpus(cfg)
    log.info("GPUs: %s", gpus)
    ensure_system()
    install_ollama()
    procs = [start_ollama(cfg)]
    pull_brain(cfg)
    log.info("brain says: %s", warm_brain(cfg))
    install_comfy(cfg)
    procs.append(start_comfy(cfg))
    n = restore_state(cfg)
    if n:
        log.info("restored %d project(s) from the previous session", n)
    if install_voice:
        from .voice import Voice
        Voice(cfg).ensure_env()
    return [p for p in procs if p]
