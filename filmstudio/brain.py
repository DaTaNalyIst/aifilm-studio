"""The intelligence model. Runs on its own GPU through Ollama and never loads a media model.

All structured calls use Ollama's `format` (JSON-schema constrained decoding) and are
re-validated locally; a failed validation is fed back to the model for a repair attempt."""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import requests

from .schemas import validate
from .util import log


class BrainError(RuntimeError):
    pass


def _encode_image(path: str | Path, max_side: int = 768) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _strip(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S)
    return m.group(1) if m else text


class Brain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.url = cfg.ollama_url
        self.model = cfg.brain_model
        self.calls = 0

    # ------------------------------------------------------------ plumbing
    def alive(self) -> bool:
        try:
            return requests.get(f"{self.url}/api/tags", timeout=5).ok
        except requests.RequestException:
            return False

    def has_model(self) -> bool:
        try:
            tags = requests.get(f"{self.url}/api/tags", timeout=10).json().get("models", [])
            return any(m.get("name", "").split(":latest")[0] == self.model.split(":latest")[0] for m in tags)
        except Exception:
            return False

    def _chat(self, messages, schema=None, temperature=0.5, max_tokens=2500) -> str:
        payload = {
            "model": self.model, "messages": messages, "stream": False, "think": False,
            "keep_alive": self.cfg.brain_keep_alive,
            "options": {"temperature": temperature, "num_ctx": self.cfg.brain_ctx, "num_predict": max_tokens},
        }
        if schema:
            payload["format"] = schema
        for attempt in range(2):
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=1200)
            if r.status_code == 400 and "think" in r.text and "think" in payload:
                payload.pop("think")          # model without a thinking mode
                continue
            if not r.ok:
                raise BrainError(f"Ollama {r.status_code}: {r.text[:300]}")
            self.calls += 1
            return r.json().get("message", {}).get("content", "")
        raise BrainError("Ollama refused the request")

    # ------------------------------------------------------------ public API
    def text(self, system: str, user: str, *, temperature=0.7, max_tokens=1200) -> str:
        return _strip(self._chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                 temperature=temperature, max_tokens=max_tokens))

    def json(self, system: str, user: str, schema: dict, *, images: list | None = None,
             temperature=0.5, max_tokens=2500, retries=2) -> dict:
        user_msg = {"role": "user", "content": user}
        if images:
            user_msg["images"] = [_encode_image(p) for p in images]
        messages = [{"role": "system", "content": system}, user_msg]
        last_err = ""
        for attempt in range(retries + 1):
            raw = self._chat(messages, schema=schema, temperature=temperature if attempt == 0 else max(0.2, temperature - 0.2),
                             max_tokens=max_tokens)
            try:
                data = json.loads(_strip(raw))
                errs = validate(schema, data)
                if not errs:
                    return data
                last_err = "; ".join(errs[:6])
            except json.JSONDecodeError as e:
                last_err = f"invalid JSON ({e})"
            log.warning("brain: attempt %d failed validation: %s", attempt + 1, last_err)
            messages = messages + [
                {"role": "assistant", "content": raw[:2000]},
                {"role": "user", "content": f"That output was rejected: {last_err}. Return corrected JSON only."},
            ]
        raise BrainError(f"Brain could not produce valid JSON after {retries + 1} attempts: {last_err}")

    def unload(self):
        """Free the brain's VRAM (only matters in shared-GPU mode)."""
        try:
            requests.post(f"{self.url}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except requests.RequestException:
            pass
