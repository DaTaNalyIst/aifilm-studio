"""Narration. Chatterbox runs in its own virtualenv and its own process on the MEDIA GPU, then exits,
so its VRAM is returned before ComfyUI loads an image or video model. It never touches the brain GPU.

Engine choice:
  * Chatterbox Turbo (English only) needs a reference clip, so it is used only when you supply a voice sample.
  * Chatterbox Multilingual V3 has a built-in default voice and covers 23 languages (incl. Swahili).
Each sentence is synthesised separately: exact durations drive the edit, and a changed sentence is the only thing re-voiced."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

from .util import Cancelled, atomic_write_json, count_words, ffmpeg, ffprobe_duration, log, read_json, run

WORKER = Path(__file__).with_name("voice_worker.py")


def text_hash(text: str, prof: dict) -> str:
    key = json.dumps([text, prof.get("language"), prof.get("sample_id"), prof.get("exaggeration"), prof.get("cfg_weight"), prof.get("engine")])
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def voice_profile(plan: dict, sample: Path | None) -> dict:
    tone = (plan["brief"].get("tone", "") + " " + plan["bible"]["narrator"]["tone"]).lower()
    exag, cfg = 0.5, 0.5
    if any(k in tone for k in ("energetic", "excited", "hype", "punchy", "fast")):
        exag, cfg = 0.65, 0.4
    elif any(k in tone for k in ("calm", "soothing", "gentle", "slow", "reflective")):
        exag, cfg = 0.4, 0.5
    elif any(k in tone for k in ("dramatic", "epic", "intense")):
        exag, cfg = 0.7, 0.3
    sid = ""
    if sample and Path(sample).exists():
        sid = hashlib.sha1(Path(sample).read_bytes()[:200000]).hexdigest()[:8]
    return {"language": plan["brief"]["language"], "sample": str(sample) if sample and Path(sample).exists() else None,
            "sample_id": sid, "exaggeration": exag, "cfg_weight": cfg, "engine": "auto"}


class Voice:
    def __init__(self, cfg):
        self.cfg = cfg

    # ------------------------------------------------------------ environment
    @property
    def py(self) -> Path:
        return self.cfg.voice_env / "bin" / "python"

    def env_ready(self) -> bool:
        return self.cfg.voice_engine == "fake" or (self.py.exists() and (self.cfg.voice_env / ".ok").exists())

    def ensure_env(self, say=None):
        if self.env_ready():
            return
        say = say or (lambda m: log.info(m))
        say("🔊 Installing the voice engine in its own environment (one time, ~3 min)…")
        self.cfg.voice_env.parent.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "-m", "venv", str(self.cfg.voice_env)])
        run([str(self.py), "-m", "pip", "install", "-q", "-U", "pip"], timeout=600)
        run([str(self.py), "-m", "pip", "install", "-q", "chatterbox-tts"], timeout=2400)
        (self.cfg.voice_env / ".ok").write_text("ok")

    # ------------------------------------------------------------ synthesis
    def synth(self, lines: list[dict], out_dir: Path, prof: dict, *, cancel=None, on_progress=None, say=None) -> dict:
        """lines: [{"id","text"}]. Returns {id: {"wav": path, "dur": seconds, "hash": ...}}. Only changed lines are voiced."""
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "voice_meta.json"
        meta = read_json(meta_path, {})
        todo = []
        for ln in lines:
            h = text_hash(ln["text"], prof)
            m = meta.get(ln["id"])
            if m and m.get("hash") == h and Path(m["wav"]).exists():
                continue
            todo.append({**ln, "hash": h})
        if todo:
            self._run_engine(todo, out_dir, prof, cancel, on_progress, say)
            for i, ln in enumerate(todo):
                if cancel is not None and cancel.cancelled:
                    raise Cancelled()
                raw = out_dir / f"{ln['id']}.raw.wav"
                if not raw.exists():
                    raise RuntimeError(f"Voice failed for {ln['id']}: {ln['text'][:60]!r}. See {out_dir/'voice.log'}")
                final = out_dir / f"{ln['id']}.wav"
                _normalise(raw, final)
                meta[ln["id"]] = {"wav": str(final), "dur": round(ffprobe_duration(final), 3), "hash": ln["hash"]}
                raw.unlink(missing_ok=True)
            atomic_write_json(meta_path, meta)
        return {ln["id"]: meta[ln["id"]] for ln in lines}

    def _run_engine(self, todo, out_dir, prof, cancel, on_progress, say):
        if self.cfg.voice_engine == "fake":
            for i, ln in enumerate(todo):
                _fake_tts(ln["text"], out_dir / f"{ln['id']}.raw.wav")
                if on_progress:
                    on_progress(i + 1, len(todo))
            return
        self.ensure_env(say)
        job = out_dir / "job.json"
        job.write_text(json.dumps({"lines": todo, "out": str(out_dir), "profile": prof}))
        env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(self.cfg.media_gpu), "TOKENIZERS_PARALLELISM": "false"}
        with open(out_dir / "voice.log", "a") as lg:
            p = subprocess.Popen([str(self.py), str(WORKER), str(job)], stdout=subprocess.PIPE, stderr=lg, text=True, env=env)
            done = 0
            for raw_line in p.stdout:
                if cancel is not None and cancel.cancelled:
                    p.terminate()
                    raise Cancelled()
                try:
                    ev = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if ev.get("event") == "line":
                    done += 1
                    if on_progress:
                        on_progress(done, len(todo))
            p.wait()
        if p.returncode not in (0, None) and not all((out_dir / f"{l['id']}.raw.wav").exists() for l in todo):
            raise RuntimeError(f"Voice engine exited with {p.returncode}. See {out_dir/'voice.log'}")


def _normalise(raw: Path, final: Path):
    """Trim silence at both ends, 48 kHz mono 16-bit."""
    trim = "silenceremove=start_periods=1:start_threshold=-48dB:start_silence=0.06"
    ffmpeg(["-i", raw, "-af", f"{trim},areverse,{trim},areverse,aresample=48000", "-ac", "1", "-c:a", "pcm_s16le", final])


def _fake_tts(text: str, path: Path, sr: int = 24000):
    """Test double: a soft tone whose length follows the word count (≈2.6 words/s)."""
    n = count_words(text)
    dur = max(0.8, n / 2.6)
    f0 = 180 + (sum(map(ord, text)) % 90)
    frames = bytearray()
    for i in range(int(sr * dur)):
        env = min(1.0, i / 800, (int(sr * dur) - i) / 800)
        frames += struct.pack("<h", int(9000 * env * math.sin(2 * math.pi * f0 * i / sr) * (0.6 + 0.4 * math.sin(i / 2400))))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
