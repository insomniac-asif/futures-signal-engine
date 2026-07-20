"""Harvest a YouTube channel's videos + auto-transcripts for the strategy analyzer.

Reusable for ANY channel:
    python -m analyzer.harvest "https://www.youtube.com/@Powelltrades/videos" --max 30

Writes:
    analyzer/data/<channel_slug>/transcripts/<video_id>.txt
    analyzer/data/<channel_slug>/index.json   (title, id, url, duration, words)

Transcripts only (no media) — auto-subs via yt-dlp, de-duped from rolling captions.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def _yt(args: list[str], timeout: int = 120) -> str:
    try:
        return subprocess.run(["yt-dlp", *args], capture_output=True,
                              text=True, timeout=timeout).stdout
    except Exception:
        return ""


def list_videos(url: str) -> list[dict]:
    out = _yt(["--flat-playlist", "--no-warnings",
               "--print", "%(title)s\t%(id)s\t%(duration)s\t%(channel)s", url])
    vids = []
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[1]:
            try:
                dur = float(p[2])
            except (ValueError, IndexError):
                dur = 0.0
            vids.append({"title": p[0], "id": p[1], "duration": dur,
                         "channel": p[3] if len(p) > 3 else ""})
    return vids


def _parse_vtt(path: Path) -> str:
    """VTT -> clean text. Auto-subs roll/repeat lines, so collapse dupes."""
    out: list[str] = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "-->" in ln or ln.strip().isdigit():
            continue
        if ln.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        ln = re.sub(r"<[^>]+>", "", ln)        # inline timing tags
        ln = re.sub(r"\[[^\]]+\]", "", ln).strip()
        if ln and ln not in out[-4:]:           # de-dupe rolling captions
            out.append(ln)
    return " ".join(out)


def fetch_transcript(video_id: str, dest: Path) -> str | None:
    with tempfile.TemporaryDirectory() as td:
        _yt(["--skip-download", "--write-auto-subs", "--write-subs",
             "--sub-langs", "en.*", "--sub-format", "vtt",
             "--output", f"{td}/%(id)s",
             f"https://www.youtube.com/watch?v={video_id}"])
        vtts = sorted(Path(td).glob(f"{video_id}*.vtt"))
        if not vtts:
            return None
        text = _parse_vtt(vtts[0])
        if len(text) < 200:
            return None
        dest.write_text(text, encoding="utf-8")
        return text


def harvest(url: str, max_videos: int = 100) -> Path:
    vids = list_videos(url)[:max_videos]
    if not vids:
        raise SystemExit("no videos found for " + url)
    slug = re.sub(r"\W+", "-", (vids[0]["channel"] or "channel")).strip("-").lower()
    base = DATA / slug
    tdir = base / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    index = []
    for v in vids:
        dest = tdir / f"{v['id']}.txt"
        if dest.exists() and dest.stat().st_size > 200:
            text = dest.read_text(encoding="utf-8")
        else:
            text = fetch_transcript(v["id"], dest)
        v["url"] = f"https://www.youtube.com/watch?v={v['id']}"
        v["words"] = len(text.split()) if text else 0
        v["has_transcript"] = bool(text)
        index.append(v)
        flag = "OK " if text else "-- "
        print(f"  {flag}{v['words']:>5}w  {v['title'][:62]}")
    (base / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    ok = sum(1 for v in index if v["has_transcript"])
    print(f"\n{ok}/{len(index)} transcripts -> {base}/")
    return base


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m analyzer.harvest <channel_url> [--max N]")
    mx = 100
    if "--max" in sys.argv:
        mx = int(sys.argv[sys.argv.index("--max") + 1])
    harvest(sys.argv[1], mx)
