"""Clipping campaigns per link: required tags on the posts, and a prompt to submit each post.

    /campaign add core https://contentrewards.com/c/campaigns/... #fortnite deadline:30
    <twitch link> campaign:core #lacy            (in the group: that stream's clips join "core")

The clips of such a link carry the campaign's tags plus the link's own (#lacy) in every post
(caption, and the YouTube title), and nothing else gets them. When one goes out, the poster's
"📤 Posted" message says by when to submit it and links the campaign, with a ✅ Submitted button;
10 minutes before the deadline it reminds once if nobody tapped it.
"""

from __future__ import annotations

import re

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,30}$")
TAG_RE = re.compile(r"(?<![\w#])#(\w{1,60})")
CAMPAIGN_RE = re.compile(r"(?<!\w)campaign:(\S+)", re.I)
DEADLINE_RE = re.compile(r"(?<!\w)deadline:(\d{1,4})(?:m|min)?(?!\S)", re.I)
URL_RE = re.compile(r"https?://\S+")
TITLE_LIMIT = 100


def tags_of(text: str) -> list[str]:
    """'#Fortnite #lacy #fortnite' -> ['#fortnite', '#lacy'] (lowercase, no repeats, in order)."""
    out: list[str] = []
    for t in TAG_RE.findall(text or ""):
        tag = "#" + t.lower()
        if tag not in out:
            out.append(tag)
    return out


def link_options(text_after_url: str) -> tuple[str | None, list[str]]:
    """The campaign name and extra tags written after a link: '<link> 1:00:00-2:00:00 campaign:core #lacy'."""
    m = CAMPAIGN_RE.search(text_after_url or "")
    return (m.group(1).lower() if m else None), tags_of(text_after_url)


def merge_tags(*groups: str) -> str:
    out: list[str] = []
    for g in groups:
        for t in tags_of(g):
            if t not in out:
                out.append(t)
    return " ".join(out)


def parse_add(args: list[str]) -> tuple[str, str, str, int]:
    """'/campaign add NAME URL #tag … [deadline:30]' -> (name, url, tags, deadline). Raises ValueError."""
    if not args:
        raise ValueError("give it a name, e.g. /campaign add core <link> #fortnite")
    name = args[0].lower()
    if not NAME_RE.match(name):
        raise ValueError("the name may only have letters, digits, - and _ (e.g. core, foltyn)")
    rest = " ".join(args[1:])
    found = URL_RE.search(rest)
    url = found.group(0) if found else ""
    m = DEADLINE_RE.search(rest)
    deadline = int(m.group(1)) if m else 30
    if not 1 <= deadline <= 24 * 60:
        raise ValueError("deadline is in minutes, between 1 and 1440")
    tags = " ".join(tags_of(URL_RE.sub(" ", rest)))
    if not url:
        raise ValueError("add the campaign's link (where you submit clips)")
    return name, url, tags, deadline


def title_with_tags(title: str, tags: list[str], limit: int = TITLE_LIMIT) -> str:
    """The title with the tags after it, shortening the title (never the tags) to fit `limit`."""
    title = " ".join((title or "").split())
    missing = [t for t in tags if t.lower() not in title.lower().split()]
    if not missing:
        return title
    suffix = " ".join(missing)
    room = limit - len(suffix) - 1
    if room < 10:  # far too many tags for a title: the caption carries them
        return title
    if len(title) > room:
        title = title[: room - 1].rstrip() + "…"
    return f"{title} {suffix}"


def describe(row) -> str:
    tags = row["tags"] or "(no tags)"
    return f"• {row['name']}: {tags} · submit within {row['deadline_min']} min\n  {row['url']}"
