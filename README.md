# AI Film Studio

Plan-first AI filmmaking on free cloud GPUs, controlled from Telegram. Short (TikTok / YouTube Shorts) and long-form (YouTube) videos with narration, captions, music, thumbnails and metadata.

```
 Telegram ──► Director (plans, never renders)                    ┌─ GPU 0 ─ INTELLIGENCE ───────────────┐
              brief → story bible → outline → scenes →           │  Ollama · qwen3.5:9b (open source)    │
              shots → motion budget → metadata                   │  plans · writes · vision QA · review  │
                 │  you approve / revise the PLAN                └───────────────────────────────────────┘
                 ▼                                               ┌─ GPU 1 ─ MEDIA (one job at a time) ───┐
              Production (executes the plan)                     │  Chatterbox voice (own venv/process)  │
              voice → keyframes → clips → cut → review → export  │  ComfyUI: FLUX.2 klein / Z-Image      │
                                                                 │           Wan 2.2 image-to-video      │
                                                                 └───────────────────────────────────────┘
```

## What it does differently from "generate clips and hope"

| Problem | How it is handled |
|---|---|
| Clips that don't fit together | A **story bible** (style lock, character looks, locations) is written once. Code, not the LLM, pastes those descriptions verbatim into every prompt, so all shots share one look and the same people. |
| Random structure | The Director writes **brief → bible → outline → scenes → shots** as small schema-constrained JSON calls (a 9B model stays on rails). Nothing renders until you approve the plan. |
| Pictures out of sync with voice | Each sentence is voiced separately; the **edit is cut to the measured audio durations** in integer frames, so drift is impossible. |
| Wasted GPU time | A **motion budget** decides which shots get real video (hook and high-priority first) and which get Ken Burns stills, based on your GPU-hour budget. Estimates self-calibrate from measured timings. |
| Bad generations | The **brain's vision model QA-checks every keyframe and clip while the media GPU renders the next one**; failures re-render with a corrective phrase. Clips that fail twice fall back to a still. After assembly it reviews a contact sheet of the whole cut and re-shoots weak scenes once. |
| Brain and media fighting for VRAM | Separate **processes pinned to separate GPUs** (`CUDA_VISIBLE_DEVICES`). Voice, images and video are serialised on the media GPU; the voice process exits before ComfyUI loads. |
| Session dies mid-film | Every shot's state is saved; re-running **resumes**. Long films are produced in parts (checkpoints). |

### Changes from the Hermes Agent guide
* **Hermes Agent replaced by a purpose-built Director.** A free-form agent with a 9B model is the failure mode the guide's own troubleshooting table describes (commands written as text, not run). Schema-constrained stages are deterministic; the pipeline, Telegram and cloud setup are otherwise the same idea.
* **Image-to-video, not text-to-video.** Wan 2.2 **I2V** A14B animates an approved keyframe, which is what makes shots consistent.
* **Voice moved to the media GPU** (the guide borrowed spare brain-GPU memory). Brain context is 16K instead of 64K, so vision QA fits comfortably.
* **Chatterbox Turbo needs a reference clip**, so the default voice is Chatterbox Multilingual (23 languages incl. Swahili); Turbo is used for English only when you upload a voice sample.
* Added: platform profiles, captions (word-highlight ASS for vertical, SRT for YouTube), music ducking, two-pass loudness, thumbnails/covers, YouTube chapters, titles/descriptions/hashtags, plan revision, per-scene reshoot, `/doctor` preflight, LRU model eviction, background weight prefetch, OOM fallback to Q3 quant.

## Quick start from GitHub

```bash
git clone <your-repo-url> aifilm-studio && cd aifilm-studio
pip install -r requirements.txt            # + system ffmpeg (with libass) and fonts-dejavu-core
python tests/test_e2e.py all               # optional: full pipeline test with fake model servers (~5 min, no GPU)
python build_notebook.py                   # regenerate the Kaggle notebook after editing code
```
Copy `.env.example` for the settings reference. CI (`.github/workflows/ci.yml`) runs the tests and checks the notebook is in sync.

## Run it on Kaggle (free, 2× T4)

1. New notebook → upload `aifilm_studio.ipynb` (the code is embedded; nothing else to upload).
2. Settings: **Accelerator = GPU T4 ×2**, **Internet = on**.
3. Telegram: message **@BotFather** → `/newbot` → copy the token. Message **@userinfobot** for your numeric id.
4. Add-ons → Secrets: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USERS` (your id; comma-separate several), optional `HF_TOKEN`. Tick them for this notebook.
5. Run All. First run installs and downloads (~10–25 min); cell 3 prints a `doctor` report and renders a test image.
6. The bot messages you "Studio online". Send an idea.

Any other 2-GPU Linux box (RunPod, Lambda, a workstation): set `FILMSTUDIO_HOME`, run `python studio.py doctor`, then `python studio.py bot`. One big GPU: `GPU_LAYOUT=shared`.

## Using it from Telegram

Type an idea, optionally with flags:
`A 45-second Short on how Kenyan coffee is grown, energetic --tiktok --shorts`
`A 5 minute documentary on the Great Migration --long --youtube --hq --hours 8`
Flags: `--short --long --tiktok --shorts --youtube --lang sw --min 5 --sec 45 --draft --hq --hours N`.

You get the plan with buttons (Approve · Revise · tier · platforms · script). Revise with plain language ("make scene 3 funnier", "darker look"); it changes the smallest scope that satisfies you. `/voice` and `/music` accept an audio file from your phone. `/reshoot s03 note` redoes a scene. `/status`, `/doctor`, `/cancel`, `/stop`.

## Output (per project, in `outputs/<project>/`)

| Target | Spec |
|---|---|
| TikTok | 1080×1920, 30 fps, H.264 High, AAC, −14 LUFS, captions burned in above the bottom UI zone |
| YouTube Shorts | same master, ≤ 3 min |
| YouTube | 1920×1080, 30 fps, −14 LUFS, `captions.srt` sidecar, chapters + description in `metadata.json`, `thumbnail.jpg` |

If you choose both orientations the second is derived (blurred-background fit). `telegram_preview.mp4` is sized to the 50 MB bot upload limit.

## Quality tiers (free T4, rough, self-calibrating)

| Tier | Keyframes | Video | Typical 45 s Short | 5 min film |
|---|---|---|---|---|
| draft | FLUX.2 klein | Wan 2.2 5B | ~1 h | ~2–3 h |
| standard | FLUX.2 klein | Wan 2.2 14B Lightning (4-step) | ~1.5–2 h | ~3–5 h |
| hq | Z-Image-Turbo | 14B, hook shot at full steps | ~2.5 h | ~5–8 h |

Kaggle gives ~30 GPU-h/week and 12 h sessions; long films resume across sessions (attach the previous version as input).

## Honest status

* **Tested here** (real ffmpeg, fake model servers): planning, revision, shot coverage, motion budget, resumable downloads, ComfyUI graph integrity (no dangling links), keyframe retry, auto-fix reshoot, OOM→Q3 fallback, A/V sync within 0.3 s on a 140 s film with dissolves, loudness (−13.9 LUFS), caption rendering, resume, and the full Telegram flow including auth.
* **Not tested** (no GPU or network in the build sandbox): real Ollama/ComfyUI/Chatterbox/Wan runs. Workflow graphs follow the official ComfyUI templates and the weight file names were checked against the Hugging Face repos, but run `/doctor` first; if a node is reported missing, set `COMFY_REF` to a newer ComfyUI tag. The Wan 5B draft graph is the least verified.
* Time estimates are starting guesses until the first runs calibrate them.
* The model tags (`qwen3.5:9b`) come from your guide; change `BRAIN_MODEL` freely.
* Voice cloning: only use voices and music you have rights to. AI-generated media may need disclosure labels on TikTok/YouTube.

## Layout

`filmstudio/`: `plan.py` Director · `prompts.py` prompt compiler · `brain.py` · `qa.py` · `pipeline.py` · `media.py` (media GPU gateway) · `comfy.py` workflows · `models.py` · `voice.py`/`voice_worker.py` · `cutter.py` · `telegram_bot.py` · `bootstrap.py`. Tests: `python tests/test_e2e.py [short|long|revise|models|bot]`. Rebuild the notebook after editing code: `python build_notebook.py`.
