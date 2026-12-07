"""Command line: everything the Telegram bot does, usable from a notebook cell or a shell."""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from .app import Studio
from .plan import plan_markdown, plan_summary_html
from .util import CancelToken, fmt_dur, log, setup_logging


def _cli_progress(stage, done=0, total=0, msg=""):
    print(f"  [{stage}] {done}/{total} {msg}", flush=True)


def serve(studio: Studio, idle_minutes: int | None = None, max_hours: float | None = None):
    """Run the Telegram bot until /stop, idle timeout, or the session limit. Returns why it ended."""
    from .telegram_bot import StudioBot
    bot = StudioBot(studio)
    idle = (idle_minutes if idle_minutes is not None else studio.cfg.idle_minutes) * 60
    limit = (max_hours if max_hours is not None else studio.cfg.max_hours) * 3600
    th = threading.Thread(target=bot.run, daemon=True, name="telegram")
    th.start()
    bot.announce(f"🟢 Studio online ({studio.cfg.brain_model} on GPU {studio.cfg.brain_gpu}, media on GPU {studio.cfg.media_gpu}). Send me an idea.")
    reason = "stopped"
    while not bot.stop.is_set():
        time.sleep(5)
        if not bot.busy() and time.time() - bot.last_activity > idle:
            reason = f"idle for {idle // 60} min"
            break
        if time.time() - studio.t_start > limit:
            reason = "session time limit"
            break
    if reason != "stopped":
        bot.announce(f"🔴 Studio going offline ({reason}). Start a new session to continue; all projects are saved.")
    bot.stop.set()
    return reason


def main(argv=None):
    ap = argparse.ArgumentParser(prog="studio.py", description="AI Film Studio")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new", help="plan a film from an idea (no GPU render yet)")
    s.add_argument("idea", nargs="+")
    for name in ("plan", "produce", "revise", "reshoot", "export"):
        q = sub.add_parser(name)
        q.add_argument("project")
        if name == "revise":
            q.add_argument("feedback", nargs="+")
        if name == "reshoot":
            q.add_argument("scenes")
            q.add_argument("note", nargs="*")
    sub.add_parser("bot", help="run the Telegram bot")
    sub.add_parser("status")
    sub.add_parser("doctor")
    sub.add_parser("projects")
    a = ap.parse_args(argv)
    setup_logging()
    st = Studio()
    if a.cmd == "new":
        p = st.new_project(" ".join(a.idea), _cli_progress)
        print(f"\nProject {p.id}\n")
        print(plan_markdown(p.plan))
        print(f"\nNext: python studio.py produce {p.id}")
    elif a.cmd == "plan":
        print(plan_markdown(st.get_project(a.project).plan))
    elif a.cmd == "revise":
        p = st.revise(st.get_project(a.project), " ".join(a.feedback), _cli_progress)
        print(plan_markdown(p.plan))
    elif a.cmd == "produce":
        res = st.produce(st.get_project(a.project), _cli_progress, CancelToken())
        print("\n".join(f"{k}: {v}" for k, v in res["files"].items()))
    elif a.cmd == "reshoot":
        res = st.reshoot(st.get_project(a.project), a.scenes.split(","), " ".join(a.note), _cli_progress)
        print("\n".join(f"{k}: {v}" for k, v in res["files"].items()))
    elif a.cmd == "export":
        print(st.get_project(a.project).state.get("outputs"))
    elif a.cmd == "bot":
        print("ended:", serve(st))
    elif a.cmd == "doctor":
        for ok, msg in st.doctor():
            print("OK  " if ok else "FAIL", msg)
    elif a.cmd == "status":
        print(st.health())
    elif a.cmd == "projects":
        from .project import Project
        for p in Project.list(st.cfg.projects_dir):
            print(p.id, "|", p.plan["bible"]["title"], "|", p.state.get("stage"))


if __name__ == "__main__":
    main()
