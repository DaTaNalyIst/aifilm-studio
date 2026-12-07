#!/usr/bin/env python3
"""Builds aifilm_studio.ipynb with the whole code base embedded (nothing else to upload to Kaggle)."""
import base64, io, json, tarfile
from pathlib import Path

ROOT = Path(__file__).parent


def pack() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted((ROOT / "filmstudio").glob("*.py")):
            tar.add(p, arcname=f"filmstudio/{p.name}")
        tar.add(ROOT / "studio.py", arcname="studio.py")
    return base64.b64encode(buf.getvalue()).decode()


def md(text): return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}
def code(text): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)}


CONFIG = '''
# ============ 1. CONFIG: the only cell you normally edit ============
import os
BRAIN_MODEL   = "qwen3.5:9b"     # open-source brain (Ollama tag). Smaller/faster: "qwen3.5:4b"   Alternative: "gemma4:12b"
GPU_LAYOUT    = "split"          # "split" = brain on GPU 0, media on GPU 1 (Kaggle T4 x2). "shared" = one big GPU for everything
IDLE_MINUTES  = 30               # unattended runs switch themselves off after this long without messages or jobs
MAX_HOURS     = 11.5             # always stop before Kaggle's 12 h session limit
PROFILE_SCALE = 1.0              # leave at 1.0
# Optional: ideas to produce unattended (no Telegram needed). Example: ["A 45 second Short about how tea is grown --tiktok"]
REQUESTS = []

os.environ.update(BRAIN_MODEL=BRAIN_MODEL, GPU_LAYOUT=GPU_LAYOUT, IDLE_MINUTES=str(IDLE_MINUTES), MAX_HOURS=str(MAX_HOURS),
                  PROFILE_SCALE=str(PROFILE_SCALE), BRAIN_GPU="0", MEDIA_GPU="1" if GPU_LAYOUT == "split" else "0")
try:   # Kaggle: Add-ons -> Secrets (tick both for this notebook)
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED_USERS", "HF_TOKEN"):
        try: os.environ[k] = sec.get_secret(k)
        except Exception: pass
except ImportError:
    pass
print("Telegram:", "configured" if os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_ALLOWED_USERS") else "NOT configured (CLI mode only)")
'''

SETUP = '''
# ============ 2. SETUP (first run ~10 min, then seconds): code, Ollama on GPU 0, ComfyUI on GPU 1 ============
import base64, io, sys, tarfile, os
from pathlib import Path
CODE = Path("/kaggle/temp/studio_code") if Path("/kaggle").exists() else Path.home() / "studio_code"
CODE.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz").extractall(CODE)
sys.path.insert(0, str(CODE))

from filmstudio.config import Config
from filmstudio.util import setup_logging
from filmstudio import bootstrap
cfg = Config.load()
setup_logging(logfile=cfg.logs_dir / "studio.log")
procs = bootstrap.setup_all(cfg)           # keep a reference so the services stay alive
from filmstudio.app import Studio
studio = Studio(cfg)
print("\\nStudio is ready.", studio.health())
'''

SMOKE = '''
# ============ 3. SMOKE TEST (~3 min): brain plans a tiny film, media GPU renders one image ============
import time
from filmstudio.plan import plan_summary_html
for ok, msg in studio.doctor(): print("OK  " if ok else "FAIL", msg)
t = time.time()
p = studio.new_project("A 20 second Short about a red fox in the snow --tiktok --draft", progress=print)
print(f"planned in {time.time()-t:.0f}s ->", p.plan["render"])
sh = p.all_shots()[0]
from filmstudio import prompts as P
img = studio.media.keyframe("klein4b", P.keyframe_prompt(p.plan, p.scene_of(sh), sh), 576, 1024, 1234, cfg.home / "smoke.png")
from IPython.display import Image, display
display(Image(filename=str(img)))
'''

CLI = '''
# ============ 4. (optional) DRIVE FROM THE NOTEBOOK, no Telegram ============
# p = studio.new_project("A 5 minute explainer on the Great Migration --long --youtube")
# print(open(p.dir / "plan.json").read()[:500])                      # read the plan, then:
# result = studio.produce(p, progress=lambda s, d, t, m="": print(s, d, t, m))
'''

RUN = '''
# ============ 5. RUN: unattended requests, then the Telegram bot until idle / /stop ============
from filmstudio.cli import serve
for idea in REQUESTS:
    proj = studio.new_project(idea, progress=print)
    print("producing", proj.id)
    print(studio.produce(proj, progress=lambda s, d, t, m="": print(s, d, t, m))["files"])
if os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_ALLOWED_USERS"):
    print("Bot is live. Message it on Telegram. Ends on /stop, after IDLE_MINUTES of silence, or at MAX_HOURS.")
    print("ended:", serve(studio))
'''

FINISH = '''
# ============ 6. FINISH: tidy up so Save Version keeps only what matters ============
for pr in procs: pr.terminate()
from filmstudio.bootstrap import prune_project
for d in cfg.projects_dir.glob("*"): prune_project(d)
print("Finished. Final videos are in", cfg.outputs_dir, "-> Save Version, or download from the Output panel.")
'''

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": [
          md("# AI Film Studio\nPlan-first AI filmmaking on free cloud GPUs, controlled from Telegram.\n\n**GPU 0 = intelligence** (open-source LLM via Ollama: plans, writes, reviews). **GPU 1 = media** (ComfyUI image/video + Chatterbox voice).\n\nSettings -> Accelerator **GPU T4 x2**, Internet **on**. Add secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ALLOWED_USERS`. Then Run All."),
          code(CONFIG),
          code(f'PAYLOAD = "{pack()}"\n' + SETUP.strip("\n")),
          code(SMOKE), code(CLI), code(RUN), code(FINISH)]}
def check() -> int:
    """CI: the code embedded in the notebook must equal the code in the repo (byte-for-byte, ignoring tar/gzip metadata)."""
    import re, sys
    src = (ROOT / "aifilm_studio.ipynb").read_text()
    m = re.search(r'PAYLOAD = \\"([A-Za-z0-9+/=]+)\\"', src)
    tf = tarfile.open(fileobj=io.BytesIO(base64.b64decode(m.group(1))), mode="r:gz")
    bad = [n.name for n in tf.getmembers() if tf.extractfile(n).read() != (ROOT / n.name).read_bytes()]
    names = {n.name for n in tf.getmembers()}
    bad += [f"filmstudio/{p.name} (missing)" for p in (ROOT / "filmstudio").glob("*.py") if f"filmstudio/{p.name}" not in names]
    print("notebook out of sync: " + ", ".join(bad) if bad else "notebook is in sync")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        sys.exit(check())
    (ROOT / "aifilm_studio.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote aifilm_studio.ipynb", round((ROOT / "aifilm_studio.ipynb").stat().st_size / 1024), "KB")
