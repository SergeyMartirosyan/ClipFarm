"""How posted clips do: read views etc. back from the platforms and report what works.

The poster calls collect() every STATS_EVERY_HOURS; it never fails a post. /views in Telegram and
`python -m clipfarm.cli views [--csv]` show the numbers next to what ClipFarm knows about each clip
(hook text, layout, length, text option, streamer, posting hour), so patterns stand out.

YouTube: views/likes/comments with the normal login; watch time and % watched need the
yt-analytics.readonly permission (youtube-login again) and the YouTube Analytics API turned on.
Instagram: views, reach, shares, saves, watch time need the insights permission on the token;
without it only likes and comments. TikTok posts are drafts for now, so no numbers.
"""

from __future__ import annotations

import csv
import io
import logging
import statistics
import time
from collections import defaultdict
from datetime import datetime
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

from .publish import PublishError

log = logging.getLogger(__name__)

PLATFORMS = ("youtube", "instagram", "tiktok")
SHORT = {"youtube": "YT", "instagram": "IG", "tiktok": "TT"}
STAT_FIELDS = ("views", "likes", "comments", "shares", "saves", "reach", "subs_gained", "avg_view_pct",
               "avg_watch_s")
# The numbers each platform can give (CSV columns).
PLATFORM_FIELDS = {
    "youtube": ("views", "likes", "comments", "shares", "subs_gained", "avg_view_pct", "avg_watch_s"),
    "instagram": ("views", "reach", "likes", "comments", "shares", "saves", "avg_watch_s"),
    "tiktok": ("views", "likes", "comments", "shares"),
}


# --- collecting -------------------------------------------------------------------------------------

def collect(db, publisher_for: Callable[[str], object], platforms: Iterable[str], clock=time.time,
            limit: int = 50, force: bool = False) -> dict[str, int]:
    """Refresh the numbers of posts that are due. Returns how many posts were read per platform.
    A note about missing permissions is kept in kv (stats_note_<platform>) for the report."""
    now = clock()
    done: dict[str, int] = {}
    for platform in platforms:
        publisher = publisher_for(platform)
        if publisher is None or not hasattr(publisher, "fetch_stats"):
            continue
        rows = db.posts_needing_stats(platform, now, limit=limit, force=force)
        if not rows:
            continue
        try:
            stats, note = publisher.fetch_stats([r["external_id"] for r in rows])
        except PublishError as exc:
            log.warning("Reading %s stats failed: %s", platform, exc)
            if not exc.transient:
                db.kv_set(f"stats_note_{platform}", f"{platform} stats couldn't be read: {exc}")
            continue
        except Exception:  # never let stats take the poster down
            log.exception("Reading %s stats failed", platform)
            continue
        for row in rows:
            if row["external_id"] in stats:
                db.save_post_stats(row["id"], now, **stats[row["external_id"]])
        db.kv_set(f"stats_note_{platform}", note or None)
        done[platform] = sum(1 for r in rows if r["external_id"] in stats)
        log.info("Read %s stats of %d posts%s", platform, done[platform], f" ({note})" if note else "")
    return done


# --- shaping ---------------------------------------------------------------------------------------

def clips_from_rows(rows) -> list[dict]:
    """Posts grouped per clip: {clip fields..., "platforms": {platform: {stat: value, "url": ...}}}."""
    clips: dict[int, dict] = {}
    for r in rows:
        c = clips.get(r["clip_id"])
        if c is None:
            c = clips[r["clip_id"]] = {
                "clip_id": r["clip_id"], "title": r["title"] or "", "hook": r["overlay_text"] or "",
                "layout": r["layout"] or "", "length": max(0.0, float(r["end"] or 0) - float(r["start"] or 0)),
                "option": int(r["text_choice"] or 0) or 1, "streamer": r["uploader"] or "",
                "source": r["source_title"] or "", "posted_at": r["posted_at"], "platforms": {},
            }
        c["posted_at"] = min(c["posted_at"] or r["posted_at"], r["posted_at"] or c["posted_at"])
        c["platforms"][r["platform"]] = {f: r[f] for f in STAT_FIELDS} | {"url": r["url"] or "",
                                                                         "fetched": r["fetched_at"] is not None}
    return list(clips.values())


def total_views(clip: dict) -> int | None:
    vals = [p["views"] for p in clip["platforms"].values() if p.get("views") is not None]
    return sum(vals) if vals else None


def fmt(n) -> str:
    if n is None:
        return "–"
    n = float(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1000:.0f}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return f"{n:.0f}"


def _length_bucket(s: float) -> str:
    return "<25s" if s < 25 else "25-40s" if s < 40 else ">40s"


def _hour_bucket(ts: float, tz: str) -> str:
    h = datetime.fromtimestamp(ts, ZoneInfo(tz)).hour
    start = h // 3 * 3
    return f"{start:02d}-{start + 3:02d}h"


def breakdowns(clips: list[dict], tz: str) -> list[tuple[str, list[tuple[str, int, int]]]]:
    """Median total views per group, for each way of grouping: [(label, [(group, median, n)])].
    Only groupings with at least two groups of numbers are kept."""
    keyed = [c for c in clips if total_views(c) is not None]
    ways = (
        ("Layout", lambda c: c["layout"] or "?"),
        ("Length", lambda c: _length_bucket(c["length"])),
        ("Posted", lambda c: _hour_bucket(c["posted_at"], tz)),
        ("Text option", lambda c: str(c["option"])),
        ("Streamer", lambda c: (c["streamer"] or "?")[:20]),
    )
    out = []
    for label, key in ways:
        groups: dict[str, list[int]] = defaultdict(list)
        for c in keyed:
            groups[key(c)].append(total_views(c))
        if len(groups) < 2:
            continue
        rows = sorted(((g, int(statistics.median(v)), len(v)) for g, v in groups.items()), key=lambda x: -x[1])
        out.append((label, rows[:6]))
    return out


def _clip_line(c: dict) -> str:
    parts = []
    for p in PLATFORMS:
        st = c["platforms"].get(p)
        if st and st.get("views") is not None:
            pct = f" {st['avg_view_pct']:.0f}%" if st.get("avg_view_pct") is not None else ""
            parts.append(f"{fmt(st['views'])} {SHORT[p]}{pct}")
    text = (c["hook"] or c["title"])[:60]
    extra = ", ".join(x for x in ((c["streamer"] or "")[:20], c["layout"], f"{c['length']:.0f}s") if x)
    return f"{' · '.join(parts) or 'no numbers yet'} | {text} ({extra})"


def report(rows, days: int, tz: str, notes: dict[str, str] | None = None) -> str:
    """The /views message: totals per platform, best and weakest clips, what does better."""
    clips = clips_from_rows(rows)
    if not clips:
        return f"No posts in the last {days} days yet."
    lines = [f"📊 Last {days} days: {len(clips)} clips posted"]
    for p in PLATFORMS:
        stats = [c["platforms"][p] for c in clips if p in c["platforms"]]
        views = [s["views"] for s in stats if s.get("views") is not None]
        if not stats:
            continue
        if not views:
            lines.append(f"{SHORT[p]}: {len(stats)} posts, no view numbers yet")
            continue
        line = f"{SHORT[p]}: {fmt(sum(views))} views · median {fmt(statistics.median(views))}/clip"
        pcts = [s["avg_view_pct"] for s in stats if s.get("avg_view_pct") is not None]
        if pcts:
            line += f" · watched {statistics.mean(pcts):.0f}% on average"
        watch = [s["avg_watch_s"] for s in stats if s.get("avg_watch_s") is not None]
        if watch:
            line += f" · {statistics.mean(watch):.1f}s watched"
        subs = [s["subs_gained"] for s in stats if s.get("subs_gained") is not None]
        if subs and sum(subs):
            line += f" · +{sum(subs)} subs"
        lines.append(line)

    ranked = sorted((c for c in clips if total_views(c) is not None), key=lambda c: -total_views(c))
    if ranked:
        lines += ["", "🏆 Best"] + [f"{i}. {_clip_line(c)}" for i, c in enumerate(ranked[:5], 1)]
        if len(ranked) > 7:
            lines += ["", "🥶 Weakest"] + [f"• {_clip_line(c)}" for c in ranked[-3:]]
    groups = breakdowns(clips, tz)
    if groups:
        lines += ["", "Median views per clip (number of clips):"]
        for label, rows_ in groups:
            lines.append(f"{label}: " + " · ".join(f"{g} {fmt(m)} ({n})" for g, m, n in rows_))
    waiting = sum(1 for c in clips if total_views(c) is None)
    if waiting:
        lines += ["", f"{waiting} clip(s) have no view numbers yet (they are read every few hours)."]
    for note in (notes or {}).values():
        if note:
            lines.append(f"⚠️ {note}")
    lines.append("Full table for Claude: .venv/bin/python -m clipfarm.cli views --csv")
    return "\n".join(lines)


def to_csv(rows, tz: str) -> str:
    """Every clip with its numbers per platform, one row each: for a spreadsheet or for Claude."""
    clips = clips_from_rows(rows)
    present = [p for p in PLATFORMS if any(p in c["platforms"] for c in clips)]
    head = ["clip_id", "posted", "streamer", "source", "title", "hook", "layout", "length_s", "text_option",
            "total_views"]
    for p in present:
        head += [f"{SHORT[p].lower()}_{f}" for f in PLATFORM_FIELDS[p]] + [f"{SHORT[p].lower()}_url"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(head)
    for c in sorted(clips, key=lambda c: c["posted_at"] or 0):
        row = [c["clip_id"], datetime.fromtimestamp(c["posted_at"], ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M"),
               c["streamer"], c["source"], c["title"], c["hook"], c["layout"], f"{c['length']:.0f}", c["option"],
               total_views(c) if total_views(c) is not None else ""]
        for p in present:
            st = c["platforms"].get(p) or {}
            row += [_cell(st.get(f)) for f in PLATFORM_FIELDS[p]] + [st.get("url", "")]
        w.writerow(row)
    return buf.getvalue()


def _cell(v) -> str:
    if v is None:
        return ""
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def notes(db) -> dict[str, str]:
    return {p: db.kv_get(f"stats_note_{p}") or "" for p in PLATFORMS}
