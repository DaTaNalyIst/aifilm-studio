"""Model weights for the media GPU: download on demand, resume, prefetch in the background,
evict least-recently-used weights when the scratch disk runs short. No manual downloads."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .util import Cancelled, atomic_write_json, disk_free_gb, log, read_json


@dataclass(frozen=True)
class Asset:
    key: str
    repo: str
    file: str       # path inside the HF repo
    dest: str       # path under ComfyUI/models
    gb: float


def _a(key, repo, file, dest, gb): return Asset(key, repo, file, dest, gb)


WAN_REPO = "QuantStack/Wan2.2-I2V-A14B-GGUF"
COMFY_WAN = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
LIGHT = "lightx2v/Wan2.2-Lightning"

ASSETS: dict[str, Asset] = {a.key: a for a in [
    # FLUX.2 klein 4B (distilled, fp8)
    _a("klein_unet", "black-forest-labs/FLUX.2-klein-4b-fp8", "flux-2-klein-4b-fp8.safetensors", "diffusion_models/flux-2-klein-4b-fp8.safetensors", 4.3),
    _a("klein_te", "Comfy-Org/flux2-klein-4B", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders/qwen_3_4b.safetensors", 8.0),
    _a("flux2_vae", "Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", "vae/flux2-vae.safetensors", 0.34),
    # Z-Image-Turbo (kept under its own text-encoder filename so the two presets can never clash)
    _a("zimage_unet", "Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "diffusion_models/z_image_turbo_bf16.safetensors", 12.3),
    _a("zimage_te", "Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders/qwen_3_4b_zimage.safetensors", 8.0),
    _a("zimage_vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae/z_image_ae.safetensors", 0.34),
    # Wan 2.2 I2V A14B GGUF + shared text encoder / VAE
    _a("wan_hi_Q4_K_M", WAN_REPO, "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "unet/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", 9.65),
    _a("wan_lo_Q4_K_M", WAN_REPO, "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", "unet/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", 9.65),
    _a("wan_hi_Q3_K_M", WAN_REPO, "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf", "unet/Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf", 7.2),
    _a("wan_lo_Q3_K_M", WAN_REPO, "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf", "unet/Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf", 7.2),
    _a("umt5", COMFY_WAN, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6.7),
    _a("wan_vae", WAN_REPO, "VAE/Wan2.1_VAE.safetensors", "vae/Wan2.1_VAE.safetensors", 0.25),
    _a("light_hi", LIGHT, "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors", "loras/wan22_i2v_lightning_high.safetensors", 1.2),
    _a("light_lo", LIGHT, "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors", "loras/wan22_i2v_lightning_low.safetensors", 1.2),
    # Wan 2.2 TI2V 5B (draft video)
    _a("wan5b_unet", COMFY_WAN, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", 10.0),
    _a("wan22_vae", COMFY_WAN, "split_files/vae/wan2.2_vae.safetensors", "vae/wan2.2_vae.safetensors", 1.4),
]}


def preset_assets(preset: str, quant: str = "Q4_K_M") -> list[str]:
    q = quant
    return {
        "klein4b": ["klein_unet", "klein_te", "flux2_vae"],
        "zimage": ["zimage_unet", "zimage_te", "zimage_vae"],
        "wan14b": [f"wan_hi_{q}", f"wan_lo_{q}", "umt5", "wan_vae", "light_hi", "light_lo"],
        "wan14b_hq": [f"wan_hi_{q}", f"wan_lo_{q}", "umt5", "wan_vae"],
        "wan5b": ["wan5b_unet", "umt5", "wan22_vae"],
    }[preset]


class ModelStore:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = cfg.models_dir
        self.reg_path = self.dir / "_registry.json"
        self._lock = threading.Lock()

    # -------------------------------------------------------------- bookkeeping
    def _reg(self) -> dict:
        return read_json(self.reg_path, {}) or {}

    def path(self, key: str) -> Path:
        return self.dir / ASSETS[key].dest

    def present(self, key: str) -> bool:
        # downloads land in <name>.part and are renamed only when complete
        p = self.path(key)
        return p.exists() and p.stat().st_size > 0

    def touch(self, preset: str, quant: str = "Q4_K_M"):
        with self._lock:
            reg = self._reg()
            now = time.time()
            for k in preset_assets(preset, quant):
                reg[k] = {"last_used": now}
            atomic_write_json(self.reg_path, reg)

    def missing(self, preset: str, quant: str = "Q4_K_M") -> list[Asset]:
        return [ASSETS[k] for k in preset_assets(preset, quant) if not self.present(k)]

    def need_gb(self, preset: str, quant: str = "Q4_K_M") -> float:
        return sum(a.gb for a in self.missing(preset, quant))

    # -------------------------------------------------------------- eviction
    def make_room(self, need_gb: float, keep: set[str]):
        margin = 4.0
        if disk_free_gb(self.dir) >= need_gb + margin:
            return
        reg = self._reg()
        cands = sorted((k for k in ASSETS if self.present(k) and k not in keep), key=lambda k: reg.get(k, {}).get("last_used", 0))
        for k in cands:
            log.info("disk: evicting %s", k)
            self.path(k).unlink(missing_ok=True)
            if disk_free_gb(self.dir) >= need_gb + margin:
                return
        if disk_free_gb(self.dir) < need_gb + 1:
            raise RuntimeError(f"Not enough disk: need {need_gb:.1f} GB, have {disk_free_gb(self.dir):.1f} GB free")

    # -------------------------------------------------------------- download
    def _download(self, a: Asset, on_progress=None, cancel=None):
        dest = self.path(a.key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        url = f"{self.cfg.hf_endpoint}/{a.repo}/resolve/main/{a.file}"
        headers = {"User-Agent": "filmstudio/1.0"}
        if self.cfg.hf_token:
            headers["Authorization"] = f"Bearer {self.cfg.hf_token}"
        have = part.stat().st_size if part.exists() else 0
        if have:
            headers["Range"] = f"bytes={have}-"
        with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
            if r.status_code == 416:      # already complete
                part.rename(dest)
                return
            if r.status_code in (401, 403):
                raise RuntimeError(f"{a.repo} needs a Hugging Face token (accept its licence, then set HF_TOKEN).")
            r.raise_for_status()
            mode = "ab" if r.status_code == 206 else "wb"
            total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
            done = have if mode == "ab" else 0
            t0, last = time.time(), 0.0
            with open(part, mode) as f:
                for chunk in r.iter_content(8 * 1024 * 1024):
                    if cancel is not None and cancel.cancelled:
                        raise Cancelled()
                    f.write(chunk)
                    done += len(chunk)
                    if on_progress and time.time() - last > 5:
                        last = time.time()
                        on_progress(a.key, done, total, done / max(1e-6, time.time() - t0))
        part.rename(dest)

    def ensure(self, preset: str, quant: str = "Q4_K_M", on_progress=None, cancel=None):
        """Make sure every weight of a preset is on disk. Safe to call from several threads."""
        with self._lock_for(preset):
            miss = self.missing(preset, quant)
            if miss:
                keep = set(preset_assets(preset, quant))
                self.make_room(sum(a.gb for a in miss), keep)
                for a in miss:
                    log.info("download: %s (%.1f GB)", a.key, a.gb)
                    for attempt in range(3):
                        try:
                            self._download(a, on_progress, cancel)
                            break
                        except (requests.RequestException, OSError) as e:
                            log.warning("download %s failed (%s), retry %d", a.key, e, attempt + 1)
                            time.sleep(3 * (attempt + 1))
                    else:
                        raise RuntimeError(f"Could not download {a.key} from {self.cfg.hf_endpoint}")
            self.touch(preset, quant)

    _locks: dict = {}

    def _lock_for(self, preset: str):
        return ModelStore._locks.setdefault(preset, threading.Lock())

    def prefetch(self, preset: str, quant: str = "Q4_K_M", on_progress=None) -> threading.Thread:
        """Download weights in the background while the GPU is busy with something else."""
        def work():
            try:
                self.ensure(preset, quant, on_progress)
            except Exception as e:     # prefetch is best-effort; the real call will surface errors
                log.warning("prefetch %s: %s", preset, e)
        t = threading.Thread(target=work, daemon=True, name=f"prefetch-{preset}")
        t.start()
        return t

    def status(self) -> dict:
        return {k: self.present(k) for k in ASSETS}
