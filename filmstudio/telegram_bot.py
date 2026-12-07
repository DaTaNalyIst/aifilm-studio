"""Telegram control surface. Plain Bot API over HTTPS long-polling (no extra dependencies, no public server).

Planning runs on the brain GPU and production on the media GPU, so you can plan the next video
while the previous one is still rendering."""
from __future__ import annotations

import html
import json
import os
import threading
import time
from pathlib import Path

import requests

from .app import Studio, gpu_stats
from .plan import plan_summary_html
from .profiles import PROFILES
from .project import Project
from .util import CancelToken, Cancelled, ffmpeg, fmt_dur, log, read_json, atomic_write_json

API = os.environ.get("TELEGRAM_API", "https://api.telegram.org")
MAX_UPLOAD = 49 * 1024 * 1024

HELP = """<b>🎬 AI Film Studio</b>
Send me an idea and I'll plan the whole film first, then shoot it only after you approve.

<b>Make a video</b>
• Just type the idea, e.g. <i>A 45-second Short on how Kenyan coffee is grown, energetic, with a line in Swahili</i>
• Flags: <code>--short</code> <code>--long</code> <code>--tiktok</code> <code>--shorts</code> <code>--youtube</code> <code>--lang sw</code> <code>--min 5</code> <code>--sec 45</code> <code>--draft</code> <code>--hq</code> <code>--hours 4</code>

<b>Review the plan</b>
/plan show the current plan · /script full script as a file
/revise &lt;feedback&gt; change the plan · /approve start production

<b>Settings (before approving)</b>
/tier draft|standard|hq · /budget &lt;gpu hours&gt; · /targets tiktok,shorts,youtube
/voice send a 10–20 s sample to clone · /voice reset · /music send a music bed · /music reset

<b>During &amp; after</b>
/status · /doctor · /reshoot s03 [note] · /export resend files · /projects · /open &lt;id&gt;
/cancel stop the running job · /stop end the session (saves GPU quota)"""


class TG:
    def __init__(self, token: str):
        self.base = f"{API}/bot{token}"
        self.file_base = f"{API}/file/bot{token}"

    def call(self, method: str, **params):
        files = params.pop("_files", None)
        for k, v in list(params.items()):
            if isinstance(v, (dict, list)):
                params[k] = json.dumps(v)
        r = requests.post(f"{self.base}/{method}", data=params, files=files, timeout=120 if files else 70)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram {method}: {data.get('description')}")
        return data["result"]

    def send(self, chat, text, **kw):
        last = None
        for i in range(0, max(1, len(text)), 3900):
            last = self.call("sendMessage", chat_id=chat, text=text[i:i + 3900], parse_mode="HTML", disable_web_page_preview=True, **kw)
        return last

    def edit(self, chat, mid, text, **kw):
        try:
            return self.call("editMessageText", chat_id=chat, message_id=mid, text=text[:3900], parse_mode="HTML", **kw)
        except RuntimeError as e:
            if "not modified" not in str(e):
                raise

    def upload(self, method: str, field: str, chat, path: Path, caption: str = "", **kw):
        with open(path, "rb") as f:
            return self.call(method, chat_id=chat, caption=caption[:1000], parse_mode="HTML", _files={field: (Path(path).name, f)}, **kw)

    def download(self, file_id: str) -> bytes:
        info = self.call("getFile", file_id=file_id)
        r = requests.get(f"{self.file_base}/{info['file_path']}", timeout=120)
        r.raise_for_status()
        return r.content


class Progress:
    """One status message per job, edited in place (throttled)."""

    def __init__(self, tg: TG, chat, title: str, bot):
        self.tg, self.chat, self.bot = tg, chat, bot
        self.title = title
        self.mid = tg.send(chat, f"⏳ {html.escape(title)}\nstarting…")["message_id"]
        self.last, self.last_stage = 0.0, ""

    def __call__(self, stage: str, done: int = 0, total: int = 0, msg: str = ""):
        self.bot.touch()
        now = time.time()
        if now - self.last < 4 and stage == self.last_stage and done < total:
            return
        self.last, self.last_stage = now, stage
        bar = ""
        if total:
            n = int(10 * done / total)
            bar = f"\n[{'█' * n}{'░' * (10 - n)}] {done}/{total}"
        try:
            self.tg.edit(self.chat, self.mid, f"⏳ <b>{html.escape(self.title)}</b>\n{html.escape(stage)}{bar}\n<i>{html.escape(msg)[:120]}</i>")
        except Exception as e:
            log.debug("progress edit failed: %s", e)

    def text(self, msg: str):
        self.bot.touch()
        try:
            self.tg.edit(self.chat, self.mid, f"⏳ <b>{html.escape(self.title)}</b>\n{html.escape(msg)}")
        except Exception:
            pass


class StudioBot:
    def __init__(self, studio: Studio, token: str | None = None):
        self.s = studio
        self.tg = TG(token or studio.cfg.telegram_token)
        self.allowed = studio.cfg.allowed_users
        self.state_path = studio.cfg.home / "bot_state.json"
        self.ctx: dict = read_json(self.state_path, {}) or {}
        self.last_activity = time.time()
        self.stop = threading.Event()
        self.plan_threads: list[threading.Thread] = []
        self.render_thread: threading.Thread | None = None
        self.cancel = CancelToken()
        self.offset = 0

    # ============================================================ infra
    def touch(self):
        self.last_activity = time.time()

    def busy(self) -> bool:
        return bool(self.render_thread and self.render_thread.is_alive()) or any(t.is_alive() for t in self.plan_threads)

    def _ctx(self, chat) -> dict:
        return self.ctx.setdefault(str(chat), {"project": None, "await": None})

    def _save(self):
        atomic_write_json(self.state_path, self.ctx)

    def _proj(self, chat) -> Project | None:
        return self.s.get_project(self._ctx(chat).get("project"))

    def run(self):
        me = self.tg.call("getMe")
        log.info("Telegram bot @%s online", me.get("username"))
        if not self.allowed:
            log.warning("TELEGRAM_ALLOWED_USERS is empty: the bot will refuse everyone.")
        while not self.stop.is_set():
            try:
                ups = self.tg.call("getUpdates", offset=self.offset, timeout=25, allowed_updates=["message", "callback_query"])
            except Exception as e:
                log.warning("poll error: %s", e)
                time.sleep(3)
                continue
            for u in ups:
                self.offset = u["update_id"] + 1
                try:
                    self.handle(u)
                except Exception as e:
                    log.exception("handler error")
                    chat = (u.get("message") or u.get("callback_query", {}).get("message") or {}).get("chat", {}).get("id")
                    if chat:
                        try:
                            self.tg.send(chat, f"⚠️ {html.escape(str(e))[:500]}")
                        except Exception:
                            pass

    def announce(self, text: str):
        for uid in self.allowed:
            try:
                self.tg.send(uid, text)
            except Exception:
                pass

    # ============================================================ dispatch
    def handle(self, u: dict):
        if "callback_query" in u:
            cq = u["callback_query"]
            if cq["from"]["id"] not in self.allowed:
                return
            self.touch()
            self.tg.call("answerCallbackQuery", callback_query_id=cq["id"])
            return self.on_button(cq["message"]["chat"]["id"], cq["data"])
        m = u.get("message")
        if not m:
            return
        chat, uid = m["chat"]["id"], m["from"]["id"]
        if uid not in self.allowed:
            self.tg.send(chat, f"Not authorised. Your Telegram user id is <code>{uid}</code>; add it to TELEGRAM_ALLOWED_USERS.")
            return
        self.touch()
        if m.get("voice") or m.get("audio") or m.get("document"):
            return self.on_media(chat, m)
        text = (m.get("text") or "").strip()
        if not text:
            return
        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            return self.on_command(chat, cmd.split("@")[0].lower(), arg.strip())
        c = self._ctx(chat)
        if c.get("await") == "feedback" and self._proj(chat):
            c["await"] = None
            self._save()
            return self.start_revise(chat, text)
        self.start_plan(chat, text)

    # ============================================================ commands
    def on_command(self, chat, cmd: str, arg: str):
        p = self._proj(chat)
        if cmd in ("/start", "/help"):
            return self.tg.send(chat, HELP)
        if cmd == "/new":
            return self.start_plan(chat, arg) if arg else self.tg.send(chat, "Tell me the idea: <code>/new a 1-minute story about…</code>")
        if cmd == "/plan":
            return self.show_plan(chat, p)
        if cmd == "/script":
            if not p:
                return self.tg.send(chat, "No project yet. Send me an idea.")
            from .plan import plan_markdown
            f = p.dir / "plan.md"
            f.write_text(plan_markdown(p.plan), encoding="utf-8")
            return self.tg.upload("sendDocument", "document", chat, f, "Full script & shot list")
        if cmd == "/revise":
            if not p:
                return self.tg.send(chat, "No plan to revise yet.")
            if arg:
                return self.start_revise(chat, arg)
            self._ctx(chat)["await"] = "feedback"
            self._save()
            return self.tg.send(chat, "✏️ What should change? Reply with your feedback (e.g. <i>make scene 3 funnier and shorter</i>).")
        if cmd in ("/approve", "/produce"):
            return self.start_production(chat, p)
        if cmd == "/tier":
            return self.set_opt(chat, p, tier=arg.lower())
        if cmd == "/budget":
            try:
                return self.set_opt(chat, p, hours=float(arg))
            except ValueError:
                return self.tg.send(chat, "Usage: <code>/budget 3.5</code> (GPU hours)")
        if cmd == "/targets":
            t = [x for x in arg.lower().replace(" ", "").split(",") if x in PROFILES]
            return self.set_opt(chat, p, targets=t) if t else self.tg.send(chat, "Usage: <code>/targets tiktok,shorts,youtube</code>")
        if cmd in ("/voice", "/music"):
            kind = cmd[1:]
            if arg == "reset":
                for d in ([p.input_dir] if p else []) + [self.s.cfg.home / "defaults"]:
                    (d / ("voice_sample.wav" if kind == "voice" else "music.mp3")).unlink(missing_ok=True)
                return self.tg.send(chat, f"{kind.capitalize()} reset to default.")
            self._ctx(chat)["await"] = kind
            self._save()
            return self.tg.send(chat, "🎙️ Send a 10–20 s voice message or audio file of a voice you have rights to use." if kind == "voice"
                                else "🎵 Send the music file (you must have the rights to use it).")
        if cmd == "/doctor":
            return self.tg.send(chat, "\n".join(("✅ " if ok else "❌ ") + html.escape(m) for ok, m in self.s.doctor()))
        if cmd == "/status":
            return self.status(chat, p)
        if cmd == "/reshoot":
            ids, _, note = arg.partition(" ")
            sids = [i for i in ids.replace(",", " ").split() if i.startswith("s")]
            if not p or not sids:
                return self.tg.send(chat, "Usage: <code>/reshoot s03 optional note</code>")
            return self.start_reshoot(chat, p, sids, note)
        if cmd == "/export":
            return self.send_outputs(chat, p)
        if cmd == "/projects":
            rows = [f"<code>{x.id}</code> · {html.escape(x.plan['bible']['title'])} · {x.state.get('stage')}" for x in Project.list(self.s.cfg.projects_dir)[:12]]
            return self.tg.send(chat, "\n".join(rows) or "No projects yet.")
        if cmd == "/open":
            q = self.s.get_project(arg)
            if not q:
                return self.tg.send(chat, "Unknown project id. See /projects.")
            self._ctx(chat)["project"] = q.id
            self._save()
            return self.show_plan(chat, q)
        if cmd == "/cancel":
            self.cancel.cancel()
            return self.tg.send(chat, "🛑 Cancelling the running job…")
        if cmd == "/stop":
            self.tg.send(chat, "👋 Shutting the session down to save GPU quota. Start the notebook again to resume.")
            self.stop.set()
            return
        self.tg.send(chat, "Unknown command. /help")

    # ============================================================ buttons
    def keyboard(self, pid: str) -> dict:
        return {"inline_keyboard": [
            [{"text": "✅ Approve & produce", "callback_data": f"approve:{pid}"}, {"text": "✏️ Revise", "callback_data": f"revise:{pid}"}],
            [{"text": "⚡ Draft", "callback_data": f"tier:{pid}:draft"}, {"text": "Standard", "callback_data": f"tier:{pid}:standard"},
             {"text": "⭐ HQ", "callback_data": f"tier:{pid}:hq"}],
            [{"text": "📱 TikTok+Shorts", "callback_data": f"tg:{pid}:tiktok,shorts"}, {"text": "▶️ YouTube", "callback_data": f"tg:{pid}:youtube"},
             {"text": "All", "callback_data": f"tg:{pid}:tiktok,shorts,youtube"}],
            [{"text": "📄 Script", "callback_data": f"script:{pid}"}, {"text": "❌ Discard", "callback_data": f"discard:{pid}"}]]}

    def on_button(self, chat, data: str):
        kind, _, rest = data.partition(":")
        pid, _, extra = rest.partition(":")
        p = self.s.get_project(pid)
        if not p:
            return self.tg.send(chat, "That project no longer exists.")
        self._ctx(chat)["project"] = pid
        self._save()
        if kind == "approve":
            return self.start_production(chat, p)
        if kind == "revise":
            self._ctx(chat)["await"] = "feedback"
            self._save()
            return self.tg.send(chat, "✏️ What should change? Reply with your feedback.")
        if kind == "tier":
            return self.set_opt(chat, p, tier=extra)
        if kind == "tg":
            return self.set_opt(chat, p, targets=extra.split(","))
        if kind == "script":
            return self.on_command(chat, "/script", "")
        if kind == "discard":
            import shutil
            shutil.rmtree(p.dir, ignore_errors=True)
            self._ctx(chat)["project"] = None
            self._save()
            return self.tg.send(chat, "🗑️ Discarded.")

    # ============================================================ actions
    def show_plan(self, chat, p: Project | None):
        if not p:
            return self.tg.send(chat, "No project yet. Send me an idea.")
        self.tg.send(chat, plan_summary_html(p.plan), reply_markup=self.keyboard(p.id))

    def set_opt(self, chat, p, **kw):
        if not p:
            return self.tg.send(chat, "No project yet. Send me an idea.")
        try:
            self.s.set_option(p, **{k: v for k, v in kw.items() if v})
        except ValueError as e:
            return self.tg.send(chat, str(e))
        self.show_plan(chat, p)

    def _spawn(self, fn, plan=False):
        t = threading.Thread(target=fn, daemon=True)
        if plan:
            self.plan_threads = [x for x in self.plan_threads if x.is_alive()] + [t]
        else:
            self.render_thread = t
        t.start()

    def start_plan(self, chat, text: str):
        def job():
            pr = Progress(self.tg, chat, "Planning your film", self)
            try:
                proj = self.s.new_project(text, progress=pr.text)
                self._ctx(chat)["project"] = proj.id
                self._save()
                self.tg.edit(chat, pr.mid, "✅ Plan ready.")
                self.show_plan(chat, proj)
                self.tg.send(chat, "Nothing has been rendered yet. Tap <b>Approve &amp; produce</b>, or tell me what to change.")
            except Exception as e:
                log.exception("planning failed")
                self.tg.edit(chat, pr.mid, f"⚠️ Planning failed: {html.escape(str(e))[:600]}")
        self._spawn(job, plan=True)

    def start_revise(self, chat, feedback: str):
        p = self._proj(chat)

        def job():
            pr = Progress(self.tg, chat, "Revising the plan", self)
            try:
                self.s.revise(p, feedback, progress=pr.text)
                self.tg.edit(chat, pr.mid, "✅ Plan updated.")
                self.show_plan(chat, self.s.get_project(p.id))
            except Exception as e:
                log.exception("revise failed")
                self.tg.edit(chat, pr.mid, f"⚠️ Revision failed: {html.escape(str(e))[:600]}")
        self._spawn(job, plan=True)

    def _render_job(self, chat, p: Project, title: str, fn):
        if self.render_thread and self.render_thread.is_alive():
            return self.tg.send(chat, "⏳ A production job is already running. Use /status, or /cancel it.")
        self.cancel.reset()

        def job():
            pr = Progress(self.tg, chat, title, self)
            try:
                res = fn(pr)
                self.tg.edit(chat, pr.mid, f"✅ <b>{html.escape(title)}</b> finished.")
                self.send_outputs(chat, self.s.get_project(p.id), res)
            except Cancelled:
                self.tg.edit(chat, pr.mid, "🛑 Cancelled. Progress is saved; /approve resumes.")
            except Exception as e:
                log.exception("production failed")
                self.tg.edit(chat, pr.mid, f"⚠️ <b>Production stopped</b>: {html.escape(str(e))[:700]}\nProgress is saved. Fix the cause, then /approve to resume.")
        self._spawn(job)

    def start_production(self, chat, p: Project | None):
        if not p:
            return self.tg.send(chat, "No plan to produce yet.")
        r = p.plan["render"]
        self.tg.send(chat, f"🎬 Production started: ~{fmt_dur(r['est_gpu_s'])} of GPU time. You can close the app; I'll message you when it's done.")
        self._render_job(chat, p, p.plan["bible"]["title"], lambda pr: self.s.produce(p, pr, self.cancel))

    def start_reshoot(self, chat, p: Project, sids: list[str], note: str):
        self._render_job(chat, p, f"Re-shooting {', '.join(sids)}", lambda pr: self.s.reshoot(p, sids, note, pr, self.cancel))

    def status(self, chat, p: Project | None):
        h = self.s.health()
        lines = ["<b>Studio status</b>",
                 f"Layout: {h['layout']} · session {h['hours']} h",
                 f"🧠 Brain {self.s.cfg.brain_model}: {'up' if h['brain'] else 'DOWN'}",
                 f"🎞️ ComfyUI: {'up' if h['comfy'] else 'DOWN'} · media GPU: {html.escape(h['busy'] or 'idle')}"]
        for g in h["gpus"]:
            role = "brain" if g["index"] == str(self.s.cfg.brain_gpu) and self.s.cfg.split else ("media" if g["index"] == str(self.s.cfg.media_gpu) else "")
            lines.append(f"GPU {g['index']} ({role}): {g['used_gb']}/{g['total_gb']} GB · {g['util']}%")
        if p:
            lines.append(f"\n<b>{html.escape(p.plan['bible']['title'])}</b>\n{html.escape(p.progress_summary())}")
        self.tg.send(chat, "\n".join(lines))

    def send_outputs(self, chat, p: Project | None, res: dict | None = None):
        if not p:
            return self.tg.send(chat, "No project.")
        files = (res or {}).get("files") or p.state.get("outputs")
        if not files:
            return self.tg.send(chat, "Nothing exported yet.")
        meta = read_json(files.get("metadata", ""), {}) or {}
        order = [t for t in ("tiktok", "shorts", "youtube") if t in files]
        sent_paths = set()
        for t in order:
            path = Path(files[t])
            cap = f"<b>{html.escape(meta.get('title', p.plan['bible']['title']))}</b>\n{PROFILES[t]['label']} · {fmt_dur(meta.get('duration_s', 0))}"
            if str(path) in sent_paths:
                continue
            if path.stat().st_size <= MAX_UPLOAD:
                self.tg.upload("sendVideo", "video", chat, path, cap, supports_streaming="true")
            else:
                prev = Path(files["preview"])
                self.tg.upload("sendVideo", "video", chat, prev, cap + "\n<i>Preview (full quality is too big for Telegram)</i>", supports_streaming="true")
                self.tg.send(chat, f"📁 Full-quality file: <code>{html.escape(str(path))}</code>")
            sent_paths.add(str(path))
        for k in ("thumbnail", "cover"):
            if k in files:
                self.tg.upload("sendPhoto", "photo", chat, Path(files[k]), k.capitalize())
        for k in ("captions", "metadata"):
            if k in files:
                self.tg.upload("sendDocument", "document", chat, Path(files[k]))
        if res and res.get("review", {}).get("overall"):
            self.tg.send(chat, f"🔎 Self-review: coherence {res['review']['overall']}/5. Use <code>/reshoot sNN note</code> to redo any scene.")

    # ============================================================ uploads
    def on_media(self, chat, m: dict):
        c = self._ctx(chat)
        kind = c.get("await")
        if kind not in ("voice", "music"):
            return self.tg.send(chat, "Send /voice or /music first, then the file.")
        obj = m.get("voice") or m.get("audio") or m.get("document")
        data = self.tg.download(obj["file_id"])
        d = self.s.cfg.home / "defaults"
        d.mkdir(parents=True, exist_ok=True)
        raw = d / "upload.bin"
        raw.write_bytes(data)
        name = "voice_sample.wav" if kind == "voice" else "music.mp3"
        dst = d / name
        if kind == "voice":
            ffmpeg(["-i", raw, "-t", "30", "-ac", "1", "-ar", "24000", dst])
        else:
            ffmpeg(["-i", raw, "-b:a", "192k", dst])
        raw.unlink(missing_ok=True)
        p = self._proj(chat)
        if p:
            import shutil
            shutil.copy(dst, p.input_dir / name)
        c["await"] = None
        self._save()
        self.tg.send(chat, f"✅ {kind.capitalize()} saved and will be used for this and future films. {'Only use voices you have rights to; output is watermarked.' if kind == 'voice' else ''}")
