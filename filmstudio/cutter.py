"""Editing. The timeline comes from the REAL measured duration of every narrated sentence, so pictures
are cut to the voice, never the other way round. All frame boundaries are computed once from that
timeline in integer frames, so video and audio cannot drift apart however long the film is.

Cached by content hash: re-shooting one shot re-cuts that shot only."""
from __future__ import annotations

import hashlib
import json
import re
import wave
from pathlib import Path

from .profiles import PROFILES, VERTICAL, even
from .util import ffmpeg, ffprobe_duration, log, run

FPS = 30
FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]
_CAM_TO_KB = {"push-in": "zoom_in", "pull-out": "zoom_out", "pan-left": "pan_left", "pan-right": "pan_right",
              "tilt-up": "tilt_up", "tilt-down": "tilt_down", "tracking": "pan_right", "orbit": "pan_left", "static": "zoom_in"}
VENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-an"]


def font_path() -> str | None:
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return f
    return None


# ================================================================ timeline
def build_timeline(plan: dict, voice: dict, fps: int = FPS) -> dict:
    short = plan["brief"]["format"] == "short"
    gap, tail = (0.12, 0.15) if short else (0.22, 0.45)
    lead_first, lead = (0.0, 0.0) if short else (0.5, 0.25)
    t = 0.0
    scenes = []
    for si, sc in enumerate(plan["scenes"]):
        s0 = t
        cur = s0 + (lead_first if si == 0 else lead)
        sents = []
        for s in sc["sentences"]:
            d = voice[s["id"]]["dur"]
            sents.append({"id": s["id"], "text": s["text"], "start": cur, "end": cur + d})
            cur += d + gap
        end = sents[-1]["end"] + tail if sents else s0 + 2.0
        by_id = {s["id"]: s for s in sents}
        shots = []
        for k, sh in enumerate(sc["shots"]):
            first = by_id[sh["sentences"][0]]
            a = s0 if k == 0 else (by_id[sc["shots"][k - 1]["sentences"][-1]]["end"] + first["start"]) / 2
            if k + 1 < len(sc["shots"]):
                nxt = by_id[sc["shots"][k + 1]["sentences"][0]]
                b = (by_id[sh["sentences"][-1]]["end"] + nxt["start"]) / 2
            else:
                b = end
            shots.append({"id": sh["id"], "start": a, "end": b, "f0": round(a * fps), "f1": round(b * fps)})
        for sh in shots:
            sh["frames"] = max(2, sh["f1"] - sh["f0"])
        scenes.append({"id": sc["id"], "chapter": sc["chapter"], "start": s0, "end": end, "sentences": sents, "shots": shots,
                       "frames": sum(s["frames"] for s in shots)})
        t = end
    total_frames = sum(s["frames"] for s in scenes)
    return {"fps": fps, "scenes": scenes, "total_frames": total_frames, "total_s": total_frames / fps}


def boundary_kinds(plan: dict) -> list[str]:
    """Transition after scene i. Shorts cut hard (pace); long films dissolve, and fade through black between chapters."""
    sc = plan["scenes"]
    if plan["brief"]["format"] == "short":
        return ["cut"] * max(0, len(sc) - 1)
    return ["fadeblack" if sc[i]["chapter"] != sc[i + 1]["chapter"] else "dissolve" for i in range(len(sc) - 1)]


OVERLAP_S = {"dissolve": 0.4, "fadeblack": 0.6, "cut": 0.0}


# ================================================================ Ken Burns
def kb_filter(mode: str, w: int, h: int, frames: int, fps: int, zmax: float) -> str:
    n = max(frames, 2)
    z = {"zoom_in": f"1+({zmax}-1)*on/{n}", "zoom_out": f"{zmax}-({zmax}-1)*on/{n}"}.get(mode, f"{zmax}")
    x = {"pan_left": f"(iw-iw/zoom)*(1-on/{n})", "pan_right": f"(iw-iw/zoom)*on/{n}"}.get(mode, "iw/2-(iw/zoom/2)")
    y = {"tilt_up": f"(ih-ih/zoom)*(1-on/{n})", "tilt_down": f"(ih-ih/zoom)*on/{n}"}.get(mode, "ih/2-(ih/zoom/2)")
    return (f"scale={2*w}:{2*h}:force_original_aspect_ratio=increase:flags=lanczos,crop={2*w}:{2*h},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={w}x{h}:fps={fps},setsar=1,format=yuv420p")


# ================================================================ captions
def _words_with_times(sent: dict):
    words = sent["text"].split()
    if not words:
        return []
    weights = [len(re.sub(r"\W", "", w)) + 1 for w in words]
    tot = sum(weights)
    out, t = [], sent["start"]
    dur = sent["end"] - sent["start"]
    for w, wt in zip(words, weights):
        d = dur * wt / tot
        out.append((w, t, t + d))
        t += d
    return out


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def build_ass(timeline: dict, style: str, W: int, H: int) -> str:
    vertical = style == "vertical"
    size = int(H * (0.047 if vertical else 0.052))
    margin_v = int(H * (0.30 if vertical else 0.07))        # vertical: keeps captions above TikTok/Shorts UI
    max_chars, max_words = (17, 3) if vertical else (38, 7)
    hdr = ("[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\nWrapStyle: 2\n\n[V4+ Styles]\n"
           "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
           "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
           "Style: Cap,DejaVu Sans,%d,&H0000D6FF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,%d,2,2,%d,%d,%d,1\n\n"
           "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n") % (
        W, H, size, max(3, size // 14), int(W * 0.08), int(W * 0.08), margin_v)
    ev = []
    for sc in timeline["scenes"]:
        for s in sc["sentences"]:
            wt = _words_with_times(s)
            chunk, chars = [], 0
            for w in wt + [None]:
                if w is None or (chunk and (chars + len(w[0]) > max_chars or len(chunk) >= max_words)):
                    if chunk:
                        a, b = chunk[0][1], chunk[-1][2]
                        txt = ""
                        for word, ws, we in chunk:
                            word = word.replace("\\", "").replace("{", "(").replace("}", ")")
                            txt += "{\\kf%d}%s " % (max(1, round((we - ws) * 100)), word.upper() if vertical else word)
                        ev.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b + 0.04)},Cap,,0,0,0,,{txt.strip()}")
                    chunk, chars = [], 0
                if w is not None:
                    chunk.append(w)
                    chars += len(w[0]) + 1
    return hdr + "\n".join(ev) + "\n"


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(timeline: dict) -> str:
    cues = []
    for sc in timeline["scenes"]:
        for s in sc["sentences"]:
            words = _words_with_times(s)
            chunk = []
            for w in words + [None]:
                text = " ".join(x[0] for x in chunk)
                if w is None or (chunk and len(text) + len(w[0]) + 1 > 80):
                    if chunk:
                        lines = _wrap(text, 42)
                        cues.append((chunk[0][1], chunk[-1][2], lines))
                    chunk = []
                if w is not None:
                    chunk.append(w)
    out = []
    for i, (a, b, lines) in enumerate(cues, 1):
        out.append(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{lines}\n")
    return "\n".join(out)


def _wrap(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    mid = len(text) // 2
    cut = text.rfind(" ", 0, mid + 8)
    cut = cut if cut > 0 else text.find(" ", mid)
    return text if cut <= 0 else text[:cut] + "\n" + text[cut + 1:]


def chapters_text(plan: dict, timeline: dict) -> str:
    """YouTube chapter list (needs 0:00 first, 3+ entries, 10 s+ apart)."""
    first = {}
    for sc in timeline["scenes"]:
        first.setdefault(sc["chapter"], sc["start"])
    lines = []
    for ch in plan["outline"]:
        t = int(first.get(ch["id"], 0))
        lines.append(f"{t // 60}:{t % 60:02d} {ch['title']}" if t < 3600 else f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d} {ch['title']}")
    if lines:
        lines[0] = "0:00" + lines[0][lines[0].index(" "):]
    return "\n".join(lines)


# ================================================================ audio
def build_voice_track(timeline: dict, voice: dict, out: Path, sr: int = 48000):
    total = int(round(timeline["total_s"] * sr)) + sr // 2
    buf = bytearray(total * 2)
    for sc in timeline["scenes"]:
        for s in sc["sentences"]:
            with wave.open(voice[s["id"]]["wav"], "rb") as w:
                assert w.getframerate() == sr and w.getnchannels() == 1, "voice clips must be 48 kHz mono"
                data = w.readframes(w.getnframes())
            off = int(round(s["start"] * sr)) * 2
            data = data[: max(0, len(buf) - off)]
            buf[off: off + len(data)] = data
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(buf))


def _measure_loudness(args: list[str], lufs: float) -> dict:
    p = run(["ffmpeg", "-hide_banner", "-nostats", *args, "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    m = re.findall(r"\{[^{}]*\}", p.stderr, flags=re.S)
    return json.loads(m[-1]) if m else {}


def mix_audio(voice_wav: Path, music: Path | None, total_s: float, lufs: float, out: Path):
    """Voice cleanup + music bed ducked under the voice + two-pass loudness normalisation."""
    voice_chain = "highpass=f=70,acompressor=threshold=-18dB:ratio=3:attack=5:release=150:makeup=2"
    if music:
        fc = (f"[0:a]{voice_chain},asplit=2[vo][vsc];"
              f"[1:a]atrim=0:{total_s:.3f},asetpts=PTS-STARTPTS,volume=0.30,afade=t=in:d=1.5,afade=t=out:st={max(0, total_s - 2.5):.3f}:d=2.5[mu];"
              f"[mu][vsc]sidechaincompress=threshold=0.02:ratio=12:attack=15:release=400[duck];"
              f"[vo][duck]amix=inputs=2:duration=first:normalize=0[mix]")
        ins = ["-i", voice_wav, "-stream_loop", "-1", "-i", music]
    else:
        fc = f"[0:a]{voice_chain}[mix]"
        ins = ["-i", voice_wav]
    # pass 1: measure
    p = run(["ffmpeg", "-hide_banner", "-nostats", *map(str, ins), "-filter_complex", fc + f";[mix]loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json[o]",
             "-map", "[o]", "-t", f"{total_s:.3f}", "-f", "null", "-"])
    m = re.findall(r"\{[^{}]*\}", p.stderr, flags=re.S)
    meas = json.loads(m[-1]) if m else {}
    if meas and all(k in meas for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
        ln = (f"loudnorm=I={lufs}:TP=-1.5:LRA=11:measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
              f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:offset={meas['target_offset']}:linear=true")
    else:
        ln = f"loudnorm=I={lufs}:TP=-1.5:LRA=11"
    ffmpeg([*ins, "-filter_complex", fc + f";[mix]{ln},aresample=48000[o]", "-map", "[o]", "-t", f"{total_s:.3f}",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", out])


# ================================================================ cutter
class Cutter:
    def __init__(self, cfg, project, interp: str = "mci"):
        self.cfg, self.proj, self.interp = cfg, project, interp

    # ------------------------------------------------------------ segments
    def _hash(self, *parts) -> str:
        return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:10]

    def segment(self, shot: dict, tl: dict, W: int, H: int, fps: int, tail_frames: int, idx: int) -> Path:
        """One shot as a silent H.264 clip of exactly the right number of frames."""
        st = self.proj.shot(shot["id"])
        key = Path(st["keyframe"])
        clip = st.get("clip")
        frames = tl["frames"] + tail_frames
        sig = self._hash(frames, W, H, fps, shot["camera"], key.stat().st_mtime_ns, clip and Path(clip["mp4"]).stat().st_mtime_ns,
                         self.interp, idx % 4)
        out = self.proj.seg_dir / f"{shot['id']}_{sig}.mp4"
        if out.exists():
            return out
        for old in self.proj.seg_dir.glob(f"{shot['id']}_*.mp4"):
            old.unlink(missing_ok=True)
        if clip:
            self._video_seg(Path(clip["mp4"]), clip, frames, W, H, fps, out)
        else:
            mode = _CAM_TO_KB.get(shot["camera"], "zoom_in")
            if shot["camera"] == "static":
                mode = ["zoom_in", "zoom_out"][idx % 2]
            zmax = 1.16 if self.proj.plan["brief"]["format"] == "short" else 1.10
            ffmpeg(["-i", key, "-vf", kb_filter(mode, W, H, frames, fps, zmax), "-frames:v", frames, "-r", fps, *VENC, out])
        return out

    def _video_seg(self, mp4: Path, clip: dict, frames: int, W: int, H: int, fps: int, out: Path):
        native = clip["frames"] / clip["fps"]
        target = frames / fps
        stretch = max(0.8, min(1.5, target / native))
        hold = max(0.0, target - native * stretch) + 0.25
        interp = (f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1" if self.interp == "mci" else f"fps={fps}")
        vf = (f"setpts={stretch:.4f}*PTS,{interp},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},"
              f"unsharp=5:5:0.5:5:5:0.0,tpad=stop_mode=clone:stop_duration={hold:.3f},setsar=1,format=yuv420p")
        ffmpeg(["-i", mp4, "-vf", vf, "-frames:v", frames, "-r", fps, *VENC, out])

    def scene_file(self, scene_tl: dict, segs: list[Path]) -> Path:
        sig = self._hash([s.name for s in segs])
        out = self.proj.scene_dir / f"{scene_tl['id']}_{sig}.mp4"
        if out.exists():
            return out
        for old in self.proj.scene_dir.glob(f"{scene_tl['id']}_*.mp4"):
            old.unlink(missing_ok=True)
        lst = self.proj.scene_dir / f"{scene_tl['id']}.txt"
        lst.write_text("".join(f"file '{p.resolve()}'\n" for p in segs))
        ffmpeg(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
        return out

    def cut_scene(self, scene_tl: dict, W: int, H: int, fps: int, tail_frames: int) -> Path:
        segs = []
        for i, sh in enumerate(scene_tl["shots"]):
            plan_shot = next(s for s in self.proj.all_shots() if s["id"] == sh["id"])
            extra = tail_frames if i == len(scene_tl["shots"]) - 1 else 0
            segs.append(self.segment(plan_shot, sh, W, H, fps, extra, i))
        return self.scene_file(scene_tl, segs)

    # ------------------------------------------------------------ master
    def master_video(self, scene_files: list[Path], kinds: list[str], fps: int, out: Path):
        """Join scenes with cuts / dissolves / fade-through-black in a single pass."""
        if len(scene_files) == 1:
            ffmpeg(["-i", scene_files[0], "-c", "copy", out])
            return
        ins, fc, acc = [], [], "v0"
        frames = [round(ffprobe_duration(f) * fps) for f in scene_files]
        for i, f in enumerate(scene_files):
            ins += ["-i", f]
            fc.append(f"[{i}:v]fps={fps},setsar=1,format=yuv420p,settb=AVTB[n{i}]")
        fc.append("[n0]null[v0]")
        acc_frames = frames[0]
        for i in range(1, len(scene_files)):
            k = kinds[i - 1]
            if k == "cut":
                fc.append(f"[{acc}][n{i}]concat=n=2:v=1:a=0[v{i}]")
                acc_frames += frames[i]
            else:
                ov = round(OVERLAP_S[k] * fps)
                name = "fadeblack" if k == "fadeblack" else "fade"
                fc.append(f"[{acc}][n{i}]xfade=transition={name}:duration={ov / fps:.4f}:offset={(acc_frames - ov) / fps:.4f}[v{i}]")
                acc_frames += frames[i] - ov
            acc = f"v{i}"
        ffmpeg([*ins, "-filter_complex", ";".join(fc), "-map", f"[{acc}]", "-r", fps, "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
                "-pix_fmt", "yuv420p", "-an", out])

    # ------------------------------------------------------------ export
    def export(self, profile_key: str, master_v: Path, master_a: Path, out: Path, ass: Path | None, src_wh: tuple[int, int],
               scale: float = 1.0):
        pr = PROFILES[profile_key]
        W, H = even(pr["w"] * scale), even(pr["h"] * scale)
        sw, sh = src_wh
        if sw * H == sh * W:
            fit = f"[0:v]scale={W}:{H}:flags=lanczos[v0]"
        else:
            fit = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:4[bg];"
                   f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2[v0]")
        chain = fit + ";[v0]"
        if ass:
            esc = str(ass).replace("\\", "/").replace(":", "\\:")
            chain += f"ass='{esc}',"
        chain += "noise=alls=3:allf=t,format=yuv420p[v]"
        maxr = pr["maxrate"]
        ffmpeg(["-i", master_v, "-i", master_a, "-filter_complex", chain, "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "medium",
                "-profile:v", "high", "-crf", pr["crf"], "-maxrate", maxr, "-bufsize", f"{int(maxr[:-1]) * 2}M", "-r", pr["fps"],
                "-c:a", "copy", "-movflags", "+faststart", out])

    def telegram_preview(self, src: Path, out: Path, vertical: bool, limit_mb: float = 48.0):
        dur = max(1.0, ffprobe_duration(src))
        v_kbps = max(150, int((limit_mb * 8 * 1024) / dur - 64))
        scale = "scale=540:960" if vertical else "scale=960:540"
        ffmpeg(["-i", src, "-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-b:v", f"{min(v_kbps, 2500)}k",
                "-maxrate", f"{min(v_kbps, 2500)}k", "-bufsize", f"{min(v_kbps, 2500) * 2}k", "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", out])
        return out

    def frame_at(self, video: Path, t: float, out: Path) -> Path:
        ffmpeg(["-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", out])
        return out


def make_thumbnail(image: Path, text: str, out: Path, size: tuple[int, int]):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(image).convert("RGB")
    W, H = size
    r = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * r) + 1, int(im.height * r) + 1))
    im = im.crop(((im.width - W) // 2, (im.height - H) // 2, (im.width - W) // 2 + W, (im.height - H) // 2 + H))
    if text:
        fp = font_path()
        fs = int(H * (0.11 if W > H else 0.07))
        font = ImageFont.truetype(fp, fs) if fp else ImageFont.load_default()
        d = ImageDraw.Draw(im)
        words, lines, cur = text.upper().split(), [], ""
        for w in words:
            if cur and d.textlength(cur + " " + w, font=font) > W * 0.86:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        y = int(H * 0.62) if W > H else int(H * 0.68)
        for ln in lines[:3]:
            tw = d.textlength(ln, font=font)
            d.text(((W - tw) / 2, y), ln, font=font, fill=(255, 221, 0), stroke_width=max(3, fs // 12), stroke_fill=(0, 0, 0))
            y += int(fs * 1.15)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=90)
