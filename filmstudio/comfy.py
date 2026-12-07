"""ComfyUI client + workflow graphs (API format). ComfyUI runs on the media GPU only.

Graphs follow the official ComfyUI templates:
  * FLUX.2 klein 4B distilled: UNETLoader / CLIPLoader(type flux2) / Flux2Scheduler / CFGGuider(cfg 1) / 4 steps
  * Z-Image-Turbo: CLIPLoader(type lumina2) / ModelSamplingAuraFlow / KSampler res_multistep, 8 steps, cfg 1
  * Wan 2.2 I2V A14B (GGUF) high-noise + low-noise experts, Lightning 4-step LoRAs, WanImageToVideo
  * Wan 2.2 TI2V 5B (draft video) via Wan22ImageToVideoLatent
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

from .prompts import VIDEO_NEGATIVE
from .util import Cancelled, log


class ComfyError(RuntimeError):
    pass


class ComfyOOM(ComfyError):
    pass


# ------------------------------------------------------------------ workflows
def wf_klein(prompt: str, w: int, h: int, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": 1.0}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": w, "height": h}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["10", 0], "guider": ["6", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["9", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }


def wf_zimage(prompt: str, w: int, h: int, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_zimage.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "z_image_ae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
                                                    "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep",
                                                    "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }


def wf_wan_i2v(prompt: str, image: str, w: int, h: int, frames: int, seed: int, prefix: str, *,
               lightning: bool = True, quant: str = "Q4_K_M", negative: str = VIDEO_NEGATIVE) -> dict:
    steps, cfg, shift = (4, 1.0, 5.0) if lightning else (20, 3.5, 8.0)
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": f"Wan2.2-I2V-A14B-HighNoise-{quant}.gguf"}},
        "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": f"Wan2.2-I2V-A14B-LowNoise-{quant}.gguf"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "Wan2.1_VAE.safetensors"}},
    }
    hi, lo = ["1", 0], ["2", 0]
    if lightning:
        g["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": hi, "lora_name": "wan22_i2v_lightning_high.safetensors", "strength_model": 1.0}}
        g["6"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": lo, "lora_name": "wan22_i2v_lightning_low.safetensors", "strength_model": 1.0}}
        hi, lo = ["5", 0], ["6", 0]
    half = steps // 2
    g.update({
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": hi, "shift": shift}},
        "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": lo, "shift": shift}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": negative}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image}},
        "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["4", 0], "width": w,
                                                           "height": h, "length": frames, "batch_size": 1, "start_image": ["11", 0]}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["7", 0], "add_noise": "enable", "noise_seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
            "scheduler": "simple", "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["12", 2],
            "start_at_step": 0, "end_at_step": half, "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["8", 0], "add_noise": "disable", "noise_seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
            "scheduler": "simple", "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["13", 0],
            "start_at_step": half, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["4", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}},
    })
    return g


def wf_wan5b_i2v(prompt: str, image: str, w: int, h: int, frames: int, seed: int, prefix: str, negative: str = VIDEO_NEGATIVE) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative}},
        "7": {"class_type": "LoadImage", "inputs": {"image": image}},
        "8": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": w, "height": h, "length": frames,
                                                                  "batch_size": 1, "start_image": ["7", 0]}},
        "9": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": seed, "steps": 20, "cfg": 5.0, "sampler_name": "euler",
                                                    "scheduler": "simple", "positive": ["5", 0], "negative": ["6", 0],
                                                    "latent_image": ["8", 0], "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}},
    }


REQUIRED_NODES = {
    "klein4b": ["Flux2Scheduler", "EmptyFlux2LatentImage", "CFGGuider", "SamplerCustomAdvanced"],
    "zimage": ["ModelSamplingAuraFlow", "EmptySD3LatentImage"],
    "wan14b": ["UnetLoaderGGUF", "WanImageToVideo", "LoraLoaderModelOnly", "KSamplerAdvanced"],
    "wan14b_hq": ["UnetLoaderGGUF", "WanImageToVideo", "KSamplerAdvanced"],
    "wan5b": ["Wan22ImageToVideoLatent"],
}

# frames and native fps per video preset (Wan 2.2: 4n+1 frames)
CLIP_SPEC = {"wan14b": (81, 16), "wan14b_hq": (81, 16), "wan5b": (97, 24)}


# ------------------------------------------------------------------ client
class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def alive(self) -> bool:
        try:
            return requests.get(f"{self.url}/system_stats", timeout=5).ok
        except requests.RequestException:
            return False

    def missing_nodes(self, preset: str) -> list[str]:
        miss = []
        for n in REQUIRED_NODES.get(preset, []):
            try:
                r = requests.get(f"{self.url}/object_info/{n}", timeout=15)
                if not r.ok or n not in (r.json() or {}):
                    miss.append(n)
            except Exception:
                miss.append(n)
        return miss

    def upload(self, path: Path, name: str | None = None) -> str:
        with open(path, "rb") as f:
            r = requests.post(f"{self.url}/upload/image", files={"image": (name or Path(path).name, f, "image/png")},
                              data={"overwrite": "true"}, timeout=120)
        r.raise_for_status()
        return r.json()["name"]

    def submit(self, graph: dict) -> str:
        r = requests.post(f"{self.url}/prompt", json={"prompt": graph, "client_id": "filmstudio"}, timeout=60)
        if not r.ok:
            raise ComfyError(f"ComfyUI rejected the workflow: {r.text[:600]}")
        return r.json()["prompt_id"]

    def wait(self, pid: str, *, timeout: float = 5400, poll: float = 2.0, cancel=None, on_tick=None) -> dict:
        t0 = time.time()
        while True:
            if cancel is not None and cancel.cancelled:
                self.interrupt()
                raise Cancelled()
            r = requests.get(f"{self.url}/history/{pid}", timeout=30)
            h = r.json().get(pid) if r.ok else None
            if h:
                st = (h.get("status") or {})
                if st.get("status_str") == "error":
                    msg = _error_text(st)
                    if "out of memory" in msg.lower() or "oom" in msg.lower():
                        raise ComfyOOM(msg)
                    raise ComfyError(msg)
                if h.get("outputs") is not None and (st.get("completed", True)):
                    return h["outputs"]
            if time.time() - t0 > timeout:
                self.interrupt()
                raise ComfyError(f"Timed out after {int(timeout)}s")
            if on_tick:
                on_tick(time.time() - t0)
            time.sleep(poll)

    def images(self, outputs: dict, dest_dir: Path, stem: str) -> list[Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for node in outputs.values():
            files += node.get("images", [])
        out = []
        for i, f in enumerate(sorted(files, key=lambda x: x["filename"])):
            r = requests.get(f"{self.url}/view", params={"filename": f["filename"], "subfolder": f.get("subfolder", ""),
                                                          "type": f.get("type", "output")}, timeout=120)
            r.raise_for_status()
            p = dest_dir / f"{stem}_{i:05d}.png"
            p.write_bytes(r.content)
            out.append(p)
        if not out:
            raise ComfyError("ComfyUI finished but returned no images")
        return out

    def run(self, graph: dict, dest_dir: Path, stem: str, **kw) -> list[Path]:
        pid = self.submit(graph)
        return self.images(self.wait(pid, **kw), dest_dir, stem)

    def free(self):
        try:
            requests.post(f"{self.url}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except requests.RequestException:
            pass

    def interrupt(self):
        try:
            requests.post(f"{self.url}/interrupt", timeout=10)
        except requests.RequestException:
            pass


def _error_text(status: dict) -> str:
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type', '?')}: {data.get('exception_message', '')}".strip()
    return "ComfyUI execution error"
