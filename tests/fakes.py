"""Stand-in servers so the whole pipeline can be exercised without GPUs or network."""
from __future__ import annotations

import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

WORDS = ("the farmers rise before dawn and walk between rows of glossy green bushes picking ripe red cherries by hand while mist clings "
         "to the hills and birds call across the valley as baskets fill slowly with careful steady work").split()


def _sentences(n_words: int, seed: int) -> str:
    out, i = [], seed
    while n_words > 0:
        k = min(n_words, 8 + (i % 4))
        out.append(" ".join(WORDS[(i + j) % len(WORDS)] for j in range(k)).capitalize() + ".")
        n_words -= k
        i += 5
    return " ".join(out)


class _Srv:
    handler_cls = None

    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.make_handler())
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()

    def make_handler(self):
        raise NotImplementedError


def _json(h, obj, code=200):
    b = json.dumps(obj).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(b)))
    h.end_headers()
    h.wfile.write(b)


def _body(h) -> bytes:
    return h.rfile.read(int(h.headers.get("Content-Length", 0)))


# ============================================================ Ollama
class FakeOllama(_Srv):
    def __init__(self):
        self.calls: list[str] = []
        self.qa_calls = 0
        self.bad_scene_once = "s02"       # film review flags this scene once, to exercise the auto-fix
        self.review_calls = 0
        super().__init__()

    def make_handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                _json(self, {"models": [{"name": "qwen3.5:9b"}]})

            def do_POST(self):
                body = json.loads(_body(self))
                if self.path != "/api/chat":
                    return _json(self, {})
                _json(self, {"message": {"content": json.dumps(srv.answer(body))}})
        return H

    def answer(self, body: dict) -> dict:
        schema = body["format"]
        props = set(schema["properties"])
        user = body["messages"][-1]["content"]
        if "format" in props and "topic" in props:
            self.calls.append("brief")
            return {"topic": "How Kenyan coffee is grown from seed to cup", "format": "short", "target_seconds": 40, "language": "en",
                    "tone": "energetic, warm", "audience": "curious viewers", "style_hint": "", "must_include": [], "avoid": []}
        if "logline" in props:
            self.calls.append("bible")
            return {"title": "From Cherry to Cup", "logline": "A season on a Kenyan coffee farm.", "hook": "Every cup starts with a red cherry.",
                    "style": {"look": "cinematic documentary, 35mm film grain, warm tones", "palette": "forest green, cherry red, soil brown",
                              "lighting": "soft golden-hour light", "camera_language": "35mm lens, slow gentle moves"},
                    "characters": [{"id": "amina", "name": "Amina", "role": "farmer", "visual_lock": "woman in her 40s, yellow headscarf, green apron, weathered kind face"}],
                    "locations": [{"id": "farm", "name": "Hillside farm", "visual_lock": "terraced coffee hillside above misty valley"},
                                  {"id": "mill", "name": "Wet mill", "visual_lock": "open-air concrete washing channels with red cherries"}],
                    "narrator": {"tone": "warm, upbeat", "pace": "medium"}, "music_mood": "light acoustic", "ending": "Loop back to the red cherry."}
        if "chapters" in props:
            self.calls.append("outline")
            total = int(re.search(r"TOTAL SECONDS: (\d+)", user).group(1))
            n = int(re.search(r"about (\d+) chapters", user).group(1))
            return {"chapters": [{"title": f"Chapter {i+1}", "purpose": f"Purpose {i+1}", "seconds": total // n} for i in range(n)]}
        if "scenes" in props and "narration" in schema["properties"]["scenes"]["items"]["properties"]:
            self.calls.append("scenes")
            n = int(re.search(r"exactly (\d+) scene", user).group(1))
            words = int(re.search(r"about (\d+) words of narration", user).group(1))
            loc = re.search(r"Location ids: ([\w, -]+)", user).group(1).split(",")[0].strip()
            return {"scenes": [{"title": f"Beat {i+1}", "narration": _sentences(words // n, i * 3 + len(user) % 7), "location": loc,
                                "characters": ["amina"], "mood": "warm", "summary": f"Moves the story forward {i+1}"} for i in range(n)]}
        if "shots" in props:
            self.calls.append("shots")
            n = int(re.search(r"SENTENCES \((\d+) total", user).group(1))
            k = max(1, int(re.search(r"Plan about (\d+) shot", user).group(1)))
            per = max(1, n // k)
            shots, i = [], 1
            sizes, cams = ["wide", "medium", "close-up"], ["push-in", "pan-left", "static", "pull-out"]
            while i <= n:
                grp = list(range(i, min(n, i + per - 1) + 1)) if len(shots) < k - 1 else list(range(i, n + 1))
                j = len(shots)
                shots.append({"sentences": grp, "size": sizes[j % 3], "camera": cams[j % 4], "action": f"A farmer works among coffee plants, moment {j+1}",
                              "motion": "leaves sway gently, hands pick cherries", "characters": ["amina"], "motion_priority": 5 - (j % 4)})
                i = grp[-1] + 1
            return {"shots": shots}
        if "thumbnail_prompt" in props:
            self.calls.append("meta")
            return {"title": "How Kenyan Coffee Is Grown", "description": "From seed to cup on a Kenyan hillside.", "tags": ["coffee", "kenya"],
                    "hashtags": ["#coffee", "#kenya"], "thumbnail_text": "Cherry to cup", "thumbnail_prompt": "red coffee cherries on a branch"}
        if "scope" in props:
            self.calls.append("router")
            return {"scope": "scenes", "scene_ids": ["s02"], "instruction": "make it punchier"}
        if set(props) == {"action", "motion"}:
            self.calls.append("shot_rewrite")
            return {"action": "A close view of hands sorting red cherries", "motion": "fingers sort cherries"}
        if "scores" in props and "subject" in schema["properties"]["scores"]["properties"]:
            self.calls.append("kf_qa")
            self.qa_calls += 1
            bad = self.qa_calls == 2                   # one keyframe fails once -> exercises the retry loop
            s = 2 if bad else 4
            return {"scores": {"subject": s, "style_match": 4, "anatomy": 4, "composition": 4, "artifacts": 4},
                    "verdict": "fail" if bad else "pass", "issues": ["hands look odd"] if bad else [], "prompt_fix": "clearly drawn hands" if bad else ""}
        if "scores" in props:
            self.calls.append("clip_qa")
            return {"scores": {"identity_consistency": 4, "motion_quality": 4, "artifacts": 4, "prompt_match": 4}, "verdict": "pass", "issues": []}
        if "overall" in props:
            self.calls.append("review")
            self.review_calls += 1
            ids = re.findall(r"^(s\d+):", user, flags=re.M)
            out = []
            for sid in ids:
                bad = sid == self.bad_scene_once and self.review_calls == 1
                out.append({"scene": sid, "coherence": 2 if bad else 4, "issues": ["style drift"] if bad else [], "fix": "match the warm golden palette" if bad else ""})
            return {"scenes": out, "overall": 3, "notes": "ok"}
        if "summary" in props and "narration" in props:
            self.calls.append("scene_rewrite")
            return {"title": "Punchier beat", "narration": _sentences(24, 11), "mood": "energetic", "summary": "A punchier version"}
        raise AssertionError(f"unrecognised schema {sorted(props)}")


# ============================================================ ComfyUI
class FakeComfy(_Srv):
    def __init__(self):
        self.store: dict[str, bytes] = {}
        self.history: dict[str, dict] = {}
        self.graphs: list[dict] = []
        self.uploads: list[str] = []
        self.fail_next_oom = False
        super().__init__()

    def make_handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/system_stats":
                    return _json(self, {"system": {}})
                if u.path.startswith("/object_info/"):
                    n = u.path.rsplit("/", 1)[1]
                    return _json(self, {n: {}})
                if u.path.startswith("/history/"):
                    pid = u.path.rsplit("/", 1)[1]
                    return _json(self, {pid: srv.history[pid]} if pid in srv.history else {})
                if u.path == "/view":
                    q = parse_qs(u.query)
                    data = srv.store[q["filename"][0]]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                _json(self, {})

            def do_POST(self):
                body = _body(self)
                if self.path == "/prompt":
                    g = json.loads(body)["prompt"]
                    err = srv.validate(g)
                    if err:
                        return _json(self, {"error": err}, 400)
                    return _json(self, {"prompt_id": srv.run(g)})
                if self.path == "/upload/image":
                    m = re.search(rb'filename="([^"]+)"', body)
                    srv.uploads.append(m.group(1).decode())
                    return _json(self, {"name": m.group(1).decode()})
                _json(self, {})
        return H

    # ---- the important part: reject graphs with dangling links / missing required inputs
    REQUIRED = {"UNETLoader": ["unet_name"], "UnetLoaderGGUF": ["unet_name"], "CLIPLoader": ["clip_name", "type"], "VAELoader": ["vae_name"],
                "CLIPTextEncode": ["clip", "text"], "KSamplerAdvanced": ["model", "positive", "negative", "latent_image", "steps", "cfg"],
                "WanImageToVideo": ["positive", "negative", "vae", "width", "height", "length", "start_image"],
                "SaveImage": ["images", "filename_prefix"], "VAEDecode": ["samples", "vae"], "LoadImage": ["image"],
                "SamplerCustomAdvanced": ["noise", "guider", "sampler", "sigmas", "latent_image"], "CFGGuider": ["model", "positive", "negative", "cfg"],
                "KSampler": ["model", "positive", "negative", "latent_image", "seed", "steps"]}

    def validate(self, g: dict):
        for nid, n in g.items():
            for k in self.REQUIRED.get(n["class_type"], []):
                if k not in n["inputs"]:
                    return f"node {nid} {n['class_type']} missing input {k}"
            for k, v in n["inputs"].items():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in g:
                    return f"node {nid}.{k} links to missing node {v[0]}"
        return None

    def run(self, g: dict) -> str:
        pid = f"p{len(self.history)+1}"
        self.graphs.append(g)
        kinds = {n["class_type"] for n in g.values()}
        prefix = next(n["inputs"]["filename_prefix"] for n in g.values() if n["class_type"] == "SaveImage")
        if self.fail_next_oom and "UnetLoaderGGUF" in kinds:
            self.fail_next_oom = False
            self.history[pid] = {"status": {"status_str": "error", "completed": False,
                                            "messages": [["execution_error", {"node_type": "KSamplerAdvanced", "exception_message": "CUDA out of memory"}]]}, "outputs": {}}
            return pid
        w = h = 64
        frames = 1
        seed = 0
        for n in g.values():
            i = n["inputs"]
            if n["class_type"] in ("EmptyFlux2LatentImage", "EmptySD3LatentImage"):
                w, h = i["width"], i["height"]
            if n["class_type"] in ("WanImageToVideo", "Wan22ImageToVideoLatent"):
                w, h, frames = i["width"], i["height"], 9      # tiny clips keep tests quick
            seed = i.get("noise_seed", i.get("seed", seed))
        files = []
        for f in range(frames):
            im = Image.new("RGB", (w, h))
            d = ImageDraw.Draw(im)
            for y in range(0, h, 4):
                c = int(255 * y / h)
                d.line((0, y, w, y), fill=((seed * 7 + f * 12) % 255, c, (200 - c // 2 + f * 5) % 255))
            d.ellipse((w // 4 + f * 3, h // 3, w // 2 + f * 3, h // 3 + w // 4), fill=(240, 200, 60))
            b = io.BytesIO()
            im.save(b, "PNG")
            name = f"{prefix}_{f+1:05d}_.png"
            self.store[name] = b.getvalue()
            files.append({"filename": name, "subfolder": "", "type": "output"})
        time.sleep(0.05)
        self.history[pid] = {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {"99": {"images": files}}}
        return pid


# ============================================================ HF file host (resumable)
class FakeHF(_Srv):
    def __init__(self):
        self.requests: list[str] = []
        super().__init__()

    def make_handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                srv.requests.append(self.path)
                data = (self.path.encode() * 40)[:4096]
                rng = self.headers.get("Range")
                if rng:
                    start = int(re.match(r"bytes=(\d+)-", rng).group(1))
                    self.send_response(206)
                    data = data[start:]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        return H


# ============================================================ Telegram
class FakeTelegram(_Srv):
    def __init__(self):
        self.updates: list[dict] = []
        self.sent: list[tuple[str, dict]] = []
        self.files: dict[str, bytes] = {}
        self._uid = 0
        self._mid = 100
        self.lock = threading.Lock()
        super().__init__()

    def push(self, update: dict):
        with self.lock:
            self._uid += 1
            self.updates.append({"update_id": self._uid, **update})

    def say(self, text: str, uid=42):
        self.push({"message": {"chat": {"id": uid}, "from": {"id": uid}, "text": text}})

    def press(self, data: str, uid=42):
        self.push({"callback_query": {"id": "cb", "from": {"id": uid}, "data": data, "message": {"chat": {"id": uid}, "message_id": 1}}})

    def methods(self, name):
        return [p for m, p in self.sent if m == name]

    def make_handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                data = srv.files.get(self.path.split("/file/bot")[-1].split("/", 1)[-1], b"")
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                raw = _body(self)
                method = self.path.rsplit("/", 1)[1]
                params = {}
                if self.headers.get("Content-Type", "").startswith("multipart"):
                    for m in re.finditer(rb'name="([^"]+)"(?:; filename="[^"]*")?\r\n(?:Content-Type: [^\r\n]+\r\n)?\r\n(.*?)\r\n--', raw, flags=re.S):
                        params[m.group(1).decode()] = m.group(2)[:200]
                    params["_size"] = len(raw)
                else:
                    params = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
                if method == "getMe":
                    return _json(self, {"ok": True, "result": {"username": "fakebot"}})
                if method == "getUpdates":
                    off = int(params.get("offset", 0))
                    t0 = time.time()
                    while time.time() - t0 < 1.0:
                        with srv.lock:
                            out = [u for u in srv.updates if u["update_id"] >= off]
                        if out:
                            return _json(self, {"ok": True, "result": out})
                        time.sleep(0.05)
                    return _json(self, {"ok": True, "result": []})
                if method == "getFile":
                    return _json(self, {"ok": True, "result": {"file_path": f"files/{params['file_id']}"}})
                srv.sent.append((method, params))
                srv._mid += 1
                _json(self, {"ok": True, "result": {"message_id": srv._mid}})
        return H
