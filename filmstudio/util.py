"""Small shared helpers. No third-party imports except stdlib."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

log = logging.getLogger("filmstudio")


def setup_logging(level=logging.INFO, logfile: Path | None = None):
    fmt = "%(asctime)s %(levelname)-7s %(message)s"
    handlers = [logging.StreamHandler()]
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


class Cancelled(Exception):
    """Raised inside a job when the user cancels it."""


class CancelToken:
    def __init__(self):
        self._e = threading.Event()

    def cancel(self):
        self._e.set()

    def reset(self):
        self._e.clear()

    @property
    def cancelled(self) -> bool:
        return self._e.is_set()

    def check(self):
        if self._e.is_set():
            raise Cancelled()


# ---------------------------------------------------------------- files / json
def atomic_write_json(path: Path | str, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path | str, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def slugify(s: str, n: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s.lower()).strip("-")
    return (s[:n].strip("-")) or "film"


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def disk_free_gb(path: Path | str) -> float:
    import shutil
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


# ---------------------------------------------------------------- subprocess
def run(cmd: list[str], *, check=True, timeout=None, env=None, cwd=None) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
    if check and p.returncode != 0:
        tail = (p.stderr or p.stdout or "")[-1200:]
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {p.returncode}): {tail}")
    return p


def ffmpeg(args: list[str], **kw) -> subprocess.CompletedProcess:
    return run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], **kw)


def ffprobe_json(path: Path | str) -> dict:
    p = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    return json.loads(p.stdout)


def ffprobe_duration(path: Path | str) -> float:
    info = ffprobe_json(path)
    d = info.get("format", {}).get("duration")
    if d is None:
        for s in info.get("streams", []):
            if s.get("duration"):
                d = s["duration"]
                break
    return float(d or 0.0)


# ---------------------------------------------------------------- text
_SENT_SPLIT = re.compile(r"(?<=[.!?…。！？])[\"')\]]*\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:—–])\s+")


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Split narration into speakable sentences; long ones are broken at clauses."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    out: list[str] = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if not s:
            continue
        if len(s) <= max_chars:
            out.append(s)
            continue
        # break at clauses, then pack back up to max_chars
        buf = ""
        for part in _CLAUSE_SPLIT.split(s):
            if buf and len(buf) + 1 + len(part) > max_chars:
                out.append(buf.strip())
                buf = part
            else:
                buf = f"{buf} {part}".strip()
        if buf:
            out.append(buf.strip())
    return out


def count_words(text: str) -> int:
    # CJK has no spaces: count characters / 2 as a rough word proxy
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    if cjk > len(text) * 0.3:
        return max(1, cjk // 2)
    return len(re.findall(r"\b[\w'’-]+\b", text))


def clean_tts(text: str) -> str:
    text = re.sub(r"[*_`#>~]+", "", text)
    text = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def stable_seed(*parts) -> int:
    import hashlib
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16) % (2**31 - 1)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
