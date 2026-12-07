"""Runs INSIDE the voice virtualenv (never imported by the main process).
Usage: python voice_worker.py job.json
Prints one JSON event per finished line on stdout; errors go to stderr (voice.log)."""
import json
import sys
import traceback
from pathlib import Path

job = json.load(open(sys.argv[1]))
prof = job["profile"]
lang = (prof.get("language") or "en").lower()
sample = prof.get("sample") or None
engine = prof.get("engine", "auto")
if engine == "auto":
    engine = "turbo" if (sample and lang == "en") else "mtl"

import torch  # noqa: E402
import torchaudio as ta  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"voice_worker: engine={engine} device={device} lang={lang}", file=sys.stderr, flush=True)

try:
    if engine == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(device=device)
    else:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        try:
            model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
        except TypeError:       # older chatterbox-tts without the V3 switch
            model = ChatterboxMultilingualTTS.from_pretrained(device=device)
except Exception:
    traceback.print_exc()
    sys.exit(2)

out_dir = Path(job["out"])
for line in job["lines"]:
    out = out_dir / f"{line['id']}.raw.wav"
    if out.exists():
        print(json.dumps({"event": "line", "id": line["id"], "ok": True}), flush=True)
        continue
    try:
        kw = {}
        if sample:
            kw["audio_prompt_path"] = sample
        if engine == "mtl":
            kw.update(language_id=lang, exaggeration=prof.get("exaggeration", 0.5), cfg_weight=prof.get("cfg_weight", 0.5))
        wav = model.generate(line["text"], **kw)
        if hasattr(wav, "dim") and wav.dim() == 1:
            wav = wav.unsqueeze(0)
        ta.save(str(out), wav.detach().cpu(), model.sr)
        print(json.dumps({"event": "line", "id": line["id"], "ok": True}), flush=True)
    except Exception:
        traceback.print_exc()
        print(json.dumps({"event": "line", "id": line["id"], "ok": False}), flush=True)

if device == "cuda":
    torch.cuda.empty_cache()
