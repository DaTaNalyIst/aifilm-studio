"""Run:  python tests/test_e2e.py [short|long|revise|models|bot|all]
Real ffmpeg, fake Ollama / ComfyUI / Hugging Face / Telegram servers, fake TTS."""
from __future__ import annotations

import dataclasses
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filmstudio import models as M                       # noqa: E402
from filmstudio.app import Studio                        # noqa: E402
from filmstudio.config import Config                     # noqa: E402
from filmstudio.util import ffprobe_json, setup_logging  # noqa: E402
from tests.fakes import FakeComfy, FakeHF, FakeOllama, FakeTelegram  # noqa: E402

for k, a in list(M.ASSETS.items()):            # tiny sizes so the disk check passes
    M.ASSETS[k] = dataclasses.replace(a, gb=0.0001)


def make(tmp: Path, ollama, comfy, hf, **kw) -> Studio:
    cfg = Config(home=tmp / "home", scratch=tmp / "scratch", ollama_url=ollama.url, comfy_url=comfy.url, hf_endpoint=hf.url,
                 voice_engine="fake", profile_scale=0.2, part_size=6, **kw)
    cfg.ensure_dirs()
    return Studio(cfg)


def streams(path):
    info = ffprobe_json(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    return v, a, float(info["format"]["duration"])


def check_plan(plan):
    ids = set()
    for sc in plan["scenes"]:
        sent = [s["id"] for s in sc["sentences"]]
        covered = [i for sh in sc["shots"] for i in sh["sentences"]]
        assert covered == sent, f"{sc['id']}: shots must cover every sentence exactly once, in order"
        for sh in sc["shots"]:
            assert sh["id"] not in ids
            ids.add(sh["id"])
    assert plan["scenes"][0]["shots"][0]["kind"] == "video" or plan["render"]["n_video"] == 0, "hook shot should get motion first"


def test_short(env):
    ollama, comfy, hf, tmp = env
    st = make(tmp, ollama, comfy, hf)
    t0 = time.time()
    p = st.new_project("A 40 second short about Kenyan coffee --tiktok --shorts --draft", progress=lambda m: None)
    print(f"  planned in {time.time()-t0:.1f}s: {len(p.plan['scenes'])} scenes, {p.plan['render']}")
    check_plan(p.plan)
    assert p.plan["brief"]["targets"] == ["tiktok", "shorts"] and p.plan["brief"]["quality"] == "draft"
    stages = []
    res = st.produce(p, progress=lambda s, d, t, m="": stages.append(s))
    f = res["files"]
    for k in ("tiktok", "shorts", "preview", "captions", "metadata", "cover"):
        assert Path(f[k]).exists(), k
    v, a, dur = streams(f["tiktok"])
    p2 = st.get_project(p.id)
    print(f"  tiktok.mp4: {v['width']}x{v['height']} {dur:.1f}s audio={a['codec_name']} timeline={p2.state['timeline_s']}s")
    assert (v["width"], v["height"]) == (216, 384)
    assert abs(dur - p2.state["timeline_s"]) < 0.25, "video and audio must match the timeline"
    assert Path(f["captions"]).read_text().count("-->") >= len(p.plan["scenes"])
    kinds = [{n["class_type"] for n in g.values()} for g in comfy.graphs]
    assert any("Flux2Scheduler" in k for k in kinds) and any("Wan22ImageToVideoLatent" in k for k in kinds)
    assert comfy.uploads, "keyframes must be uploaded for image-to-video"
    assert ollama.calls.count("kf_qa") > sum(len(s["shots"]) for s in p.plan["scenes"]), "a failed keyframe must be re-rendered"
    assert "shot_rewrite" in ollama.calls, "review auto-fix should re-shoot the flagged scene"
    assert "keyframes" in " ".join(stages) and "voice" in stages
    # resume: nothing re-renders
    n = len(comfy.graphs)
    st.produce(st.get_project(p.id), progress=lambda *a: None)
    assert len(comfy.graphs) == n, "second run must reuse all saved renders"
    print("  OK short")


def test_long(env):
    ollama, comfy, hf, tmp = env
    st = make(tmp, ollama, comfy, hf)
    p = st.new_project("A 2 minute documentary about Kenyan coffee --long --youtube --min 2 --hours 8", progress=lambda m: None)
    check_plan(p.plan)
    print(f"  {len(p.plan['outline'])} chapters, {len(p.plan['scenes'])} scenes, {p.plan['render']['n_shots']} shots, {p.plan['render']['n_video']} video")
    comfy.fail_next_oom = True                      # first Wan 14B job OOMs -> must retry on Q3_K_M
    res = st.produce(p, progress=lambda *a: None)
    f = res["files"]
    v, a, dur = streams(f["youtube"])
    print(f"  youtube.mp4: {v['width']}x{v['height']} {dur:.1f}s")
    assert (v["width"], v["height"]) == (384, 216)
    tl = st.get_project(p.id).state["timeline_s"]
    assert abs(dur - tl) < 0.3, f"dissolves must not shift picture against voice: video {dur:.2f}s vs timeline {tl}s"
    md = __import__("json").loads(Path(f["metadata"]).read_text())
    assert md["youtube_description"].count("\n0:00 ") + md["youtube_description"].count("0:00 ") >= 1
    assert Path(f["thumbnail"]).exists()
    ggufs = {n["inputs"]["unet_name"] for g in comfy.graphs for n in g.values() if n["class_type"] == "UnetLoaderGGUF"}
    assert any("Q3_K_M" in x for x in ggufs), "OOM fallback should load the smaller quant"
    assert any("LoraLoaderModelOnly" in {n["class_type"] for n in g.values()} for g in comfy.graphs), "standard tier uses the Lightning LoRA"
    print("  OK long")


def test_revise(env):
    ollama, comfy, hf, tmp = env
    st = make(tmp, ollama, comfy, hf)
    p = st.new_project("A 40 second short about coffee --tiktok --draft", progress=lambda m: None)
    before = p.plan["scenes"][1]["narration"]
    st.revise(p, "make scene 2 punchier")
    p = st.get_project(p.id)
    assert "scene_rewrite" in ollama.calls and p.plan["scenes"][1]["narration"] != before and p.plan["revision"] == 2
    check_plan(p.plan)
    st.set_option(p, tier="hq", hours=5, targets=["youtube"])
    assert p.plan["render"]["tier"] == "hq" and p.plan["brief"]["targets"] == ["youtube"]
    print("  OK revise/options")


def test_models(env):
    ollama, comfy, hf, tmp = env
    st = make(tmp, ollama, comfy, hf)
    part = st.models.path("klein_unet").with_suffix(".safetensors.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"x" * 100)                           # an interrupted download
    st.models.ensure("klein4b")
    assert not st.models.missing("klein4b") and not part.exists()
    assert hf.requests, "downloads should hit the (fake) hub"
    print("  OK models (resume + ensure)")


def test_bot(env):
    ollama, comfy, hf, tmp = env
    import os
    tg = FakeTelegram()
    os.environ["TELEGRAM_API"] = tg.url
    import importlib
    import filmstudio.telegram_bot as TB
    importlib.reload(TB)
    st = make(tmp, ollama, comfy, hf, telegram_token="TOKEN", allowed_users={42})
    bot = TB.StudioBot(st)
    th = threading.Thread(target=bot.run, daemon=True)
    th.start()

    def wait(cond, secs=240, what=""):
        t0 = time.time()
        while time.time() - t0 < secs:
            if cond():
                return
            time.sleep(0.3)
        raise AssertionError(f"timeout waiting for {what}")

    tg.say("hello", uid=7)                                  # stranger
    wait(lambda: any("Not authorised" in p.get("text", "") for p in tg.methods("sendMessage")), 10, "auth refusal")
    tg.say("A 40 second short about Kenyan coffee --tiktok --draft")
    wait(lambda: any("reply_markup" in p for p in tg.methods("sendMessage")), 120, "plan with buttons")
    pid = bot._ctx(42)["project"]
    tg.press(f"tier:{pid}:draft")
    tg.press(f"approve:{pid}")
    wait(lambda: tg.methods("sendVideo"), 300, "finished video")
    assert tg.methods("sendDocument") and tg.methods("sendPhoto")
    tg.say("/status")
    wait(lambda: any("Studio status" in p.get("text", "") for p in tg.methods("sendMessage")), 10, "status")
    bot.stop.set()
    print("  OK telegram flow")


TESTS = {"short": test_short, "long": test_long, "revise": test_revise, "models": test_models, "bot": test_bot}

if __name__ == "__main__":
    setup_logging(40)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in TESTS.items():
        if which not in ("all", name):
            continue
        print(f"[{name}]")
        tmp = Path(tempfile.mkdtemp(prefix=f"fs_{name}_"))
        env = (FakeOllama(), FakeComfy(), FakeHF(), tmp)
        t0 = time.time()
        try:
            fn(env)
        finally:
            for s in env[:3]:
                s.close()
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"  ({time.time()-t0:.0f}s)")
    print("ALL PASSED")
