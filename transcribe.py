# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27"]
# ///
"""Client for a Hebrish Transcribe deployment (modal_app.py).

    uv run transcribe.py recording.m4a --diarize --speakers 2 --timestamps segment
    uv run transcribe.py recording.m4a --diarize --rename "Speaker 1=Mike" --rename "Speaker 2=Moshe"
    uv run transcribe.py recording.m4a --voiceprints hf:you/your-private-voiceprints   # known voices get names

Writes <out>.json (the full result), <out>.md (readable transcript) and, with timestamps,
<out>.srt and <out>.vtt. <out> defaults to the audio path without its extension.

Where the deployment is: --url / --api-key, else TRANSCRIBE_URL / TRANSCRIBE_API_KEY, else
~/.config/hebrish-transcribe/config.json: {"url": "...", "api_key": "..."} or
{"url": "...", "api_key_cmd": "<shell command that prints the key>"}. Add "voiceprints": "hf:<repo>" there
to match every diarized recording against your pool of known voices by default (--no-identify skips it).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "hebrish-transcribe" / "config.json"


def settings(args) -> tuple[str, str]:
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    url = args.url or os.environ.get("TRANSCRIBE_URL") or cfg.get("url")
    key = args.api_key or os.environ.get("TRANSCRIBE_API_KEY") or cfg.get("api_key")
    if not key and cfg.get("api_key_cmd"):
        key = subprocess.run(cfg["api_key_cmd"], shell=True, capture_output=True, text=True, check=True).stdout.strip()
    if not url or not key:
        sys.exit(f"No deployment configured: pass --url/--api-key, set TRANSCRIBE_URL/TRANSCRIBE_API_KEY, or write {CONFIG}")
    args.voiceprints = args.voiceprints or (None if args.no_identify or not args.diarize else cfg.get("voiceprints"))
    return url.rstrip("/"), key


def ts(t: float, sep: str = ",") -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(round((s % 1) * 1000)):03d}"


def clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render_md(r: dict, title: str) -> str:
    lines = [f"# {title}", "", f"- Model: `{r.get('model')}`" + (f", diarization `{r['diarization_model']}`" if r.get("diarization_model") else ""),
             f"- Duration: {clock(r.get('duration', 0))}", ""]
    segs = r.get("segments")
    if not segs:
        return "\n".join(lines + [r["text"], ""])
    # merge consecutive segments of the same speaker into one paragraph
    paras: list[dict] = []
    for s in segs:
        if paras and s.get("speaker") == paras[-1].get("speaker") and "speaker" in s:
            paras[-1]["text"] += " " + s["text"]
        else:
            paras.append(dict(s))
    for p in paras:
        head = " ".join(x for x in [f"[{clock(p['start'])}]" if "start" in p else "", f"**{p['speaker']}:**" if "speaker" in p else ""] if x)
        lines += [f"{head} {p['text']}".strip(), ""]
    return "\n".join(lines)


def render_subs(segs: list[dict], vtt: bool) -> str:
    out = ["WEBVTT", ""] if vtt else []
    for i, s in enumerate(segs, 1):
        text = f"{s['speaker']}: {s['text']}" if "speaker" in s else s["text"]
        if not vtt:
            out.append(str(i))
        out += [f"{ts(s['start'], '.' if vtt else ',')} --> {ts(s['end'], '.' if vtt else ',')}", text, ""]
    return "\n".join(out)


def apply_renames(r: dict, renames: list[str]) -> None:
    m = dict(x.split("=", 1) for x in renames)
    for s in r.get("segments", []):
        if s.get("speaker") in m:
            s["speaker"] = m[s["speaker"]]
        for w in s.get("words", []):
            if w.get("speaker") in m:
                w["speaker"] = m[w["speaker"]]
    if "speakers" in r:
        r["speakers"] = [m.get(n, n) for n in r["speakers"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("audio", type=Path, help="audio file (anything ffmpeg reads), or a result .json with --render-only")
    ap.add_argument("--timestamps", choices=["none", "segment", "word"], default="segment")
    ap.add_argument("--diarize", action="store_true", help="label speakers (Speaker 1, Speaker 2, ...)")
    ap.add_argument("--speakers", type=int, help="exact number of speakers, if known")
    ap.add_argument("--voiceprints", metavar="hf:user/repo", help="name speakers from a pool of enrolled voices (implies --diarize)")
    ap.add_argument("--min-similarity", type=float, default=0.3, help="cosine needed to accept a voiceprint match")
    ap.add_argument("--no-identify", action="store_true", help="ignore the default voiceprints from the config file")
    ap.add_argument("--rename", action="append", default=[], metavar="'Speaker 1=Name'", help="name a speaker in the outputs")
    ap.add_argument("--render-only", action="store_true", help="re-render outputs from an existing result .json (e.g. after --rename)")
    ap.add_argument("-o", "--out", type=Path, help="output path without extension")
    ap.add_argument("--url"), ap.add_argument("--api-key")
    ap.add_argument("--poll", type=float, default=5.0, help="seconds between status checks")
    a = ap.parse_args()
    out = a.out or a.audio.with_suffix("")

    if a.render_only:
        r = json.loads(a.audio.read_text())
    else:
        url, key = settings(a)
        h = {"Authorization": f"Bearer {key}"}
        with httpx.Client(timeout=300) as c:
            data = {"timestamps": a.timestamps, "diarize": str(a.diarize).lower()}
            if a.speakers:
                data["num_speakers"] = str(a.speakers)
            if a.voiceprints:
                data.update({"voiceprints": a.voiceprints, "min_similarity": str(a.min_similarity), "diarize": "true"})
            with a.audio.open("rb") as f:
                resp = c.post(f"{url}/v1/transcripts", headers=h, data=data, files={"file": (a.audio.name, f)})
            resp.raise_for_status()
            job = resp.json()["id"]
            print(f"job {job} submitted", file=sys.stderr)
            t0 = time.monotonic()
            while True:
                s = c.get(f"{url}/v1/transcripts/{job}", headers=h).json()
                if s["status"] == "completed":
                    r = s["result"]
                    if r.get("identification"):
                        print("speakers: " + json.dumps(r["identification"]["best_match"]), file=sys.stderr)
                    break
                if s["status"] == "error":
                    sys.exit(f"job {job} failed: {s.get('error')}")
                print(f"  {s['status']} ({time.monotonic() - t0:.0f} s)", file=sys.stderr)
                time.sleep(a.poll)
    apply_renames(r, a.rename)
    Path(f"{out}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    Path(f"{out}.md").write_text(render_md(r, a.audio.stem))
    written = [f"{out}.json", f"{out}.md"]
    if r.get("segments") and "start" in r["segments"][0]:
        Path(f"{out}.srt").write_text(render_subs(r["segments"], vtt=False))
        Path(f"{out}.vtt").write_text(render_subs(r["segments"], vtt=True))
        written += [f"{out}.srt", f"{out}.vtt"]
    print("\n".join(written))


if __name__ == "__main__":
    main()
