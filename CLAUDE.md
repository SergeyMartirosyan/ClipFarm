# CLAUDE.md

Guidance for Claude Code sessions working on ClipFarm, usually running **on the production server**
(Oracle VM, Ubuntu 24.04 ARM, 2 OCPU / 12 GB, ~44 GB disk, repo at `/home/ubuntu/ClipFarm`).
Several people (the owner and friends) may start sessions here: be careful, explain in plain language,
and ask before anything on the "ask first" list.

## What ClipFarm is

A Telegram bot that turns stream/video links (mainly Twitch VODs of GTA 6 streams, also YouTube) into
vertical 9:16 clips, lets the group approve them, and posts approved clips on a schedule to
**YouTube Shorts** (channel LosClipos), **Instagram Reels** (@los.clipos) and, once set up, **TikTok**.
README.md has the full picture; the code map is at its end.

Pipeline (`clipfarm/pipeline/run.py`): download (yt-dlp; long streams in parts via trimmed HLS
playlists) → transcript (faster-whisper) → signals (loudness, Twitch chat replay, game sounds via
YAMNet, viewer clips) → judge (Gemini free tier, Claude Haiku fallback with a monthly cap) proposes
clips with a payoff second and 3 text options → snap/keep-payoff → vision review of frames (ranking,
starts-late/ends-early, cutscene/spoiler) → render (layout detection, burned captions + hook text,
plus a hook-free master for swapping text) → Telegram.

## The three services

| Service | What it does |
|---|---|
| `clipfarm-bot` | Telegram bot in the group: links in, ✅ Post / ✏️ / ⏭ / 1️⃣2️⃣3️⃣ buttons, /queue /stats /schedule /views /campaigns |
| `clipfarm-worker` | Processes jobs one at a time (download → clips). A job can run for an hour or more |
| `clipfarm-poster` | Publishes approved clips at their scheduled slots, reports in Telegram, reads post stats back |

```bash
systemctl is-active clipfarm-bot clipfarm-worker clipfarm-poster
journalctl -u clipfarm-worker --since "-1h" --no-pager | tail -50     # also -bot / -poster
sudo systemctl restart clipfarm-bot          # safe any time
sudo systemctl restart clipfarm-poster       # avoid while a post is uploading (check its log first)
sudo systemctl restart clipfarm-worker       # interrupts the running job; it re-queues itself
```

Restart the service(s) whose code changed after a `git pull` (bot: `bot.py`/`messages.py`; worker:
`pipeline/`, `worker.py`; poster: `poster.py`/`publish/`). Check `/queue` or the worker log before
restarting the worker so you don't throw away a long job without telling the group.

## Everyday commands (run from `~/ClipFarm`)

```bash
.venv/bin/python -m clipfarm.check --no-telegram     # health check of every key/tool (read-only)
.venv/bin/python -m clipfarm.cli retry-failed [--platform instagram|youtube|tiktok] [--first]
.venv/bin/python -m clipfarm.cli ig-diagnose [--clip N]        # Instagram upload test, never publishes
.venv/bin/python -m clipfarm.cli section "<twitch/youtube url>" 1:00:00-1:01:00   # download test
.venv/bin/python -m clipfarm.cli reset-posts         # un-approve everything not yet posted (asks y/N)
.venv/bin/python -m clipfarm.cli youtube-login       # interactive: the owner pastes a URL back
.venv/bin/python -m clipfarm.cli tiktok-login        # interactive, same idea
.venv/bin/python -m clipfarm.cli make-cover data/art.jpg       # the fixed YouTube thumbnail
.venv/bin/python -m clipfarm.cli views [--csv] [--refresh]    # how posted clips do (read-only)
.venv/bin/pytest -q                                  # tests (~200, 1.5-3 min); see the note below
```

## Rules

**Never**
- Print, paste, cat, grep -v or otherwise show the contents of `.env`, `data/*_token.json`,
  `data/youtube_client.json` or `data/youtube_cookies.txt`. To check a setting exists, use
  `grep -c '^NAME=' .env` (prints a count, not the value). Never put a secret in a commit or message.
- Publish anything as a test. Posting is public on real accounts. To test Instagram use
  `ig-diagnose` (it stops before publishing); never call the publish functions by hand.
- Delete `data/clipfarm.db`, `data/clips/`, the token files, or run `git reset --hard` /
  `git clean` / `git checkout -- .` on the server (they would destroy data or local fixes).
- `git push` from the server, or commit there, unless the owner asks. Code changes normally arrive
  with `git pull` from the branch `claude/friendly-mccarthy-bxlhi6`.
- Reboot the machine, change firewall/SSH settings, or touch other services on this machine
  (e.g. `aua-register`, minecraft) unless asked.

**Ask first**
- Restarting the worker while a job runs; `reset-posts`; editing `.env` (say which line and why;
  the owner pastes secrets themselves); installing system packages; deleting anything under `data/`.
- Code edits on the server: keep them small, tell the owner exactly what changed, and say that the
  next `git pull` may conflict with them (they should end up in the repo).

**Fine without asking**
- Reading code, logs, `check`, `git status`/`git log`/`git diff`, `git pull`, running tests,
  `section` download tests, `ig-diagnose`, restarting the bot, `retry-failed` for posts that failed,
  `views` (also with `--refresh`: it only reads numbers).
- Running the tests, **but only if `tests/conftest.py` exists**. It keeps them off the real
  `.env` and `data/`. Without it (29 Nov 2026, jobs #65–#68) the tests claimed real queued jobs and
  deleted the download the worker was busy with. Never remove that file. If it's missing, don't run
  `pytest` here.

## Known issues and how they look

- **Gemini free tier** is often "busy" (503) or out of daily quota (429): normal. The judge and the
  vision review fall back to Claude Haiku (monthly cap in `FALLBACK_MONTHLY_CAP_USD`, see /stats).
- **Instagram** uses an EAA token (graph.facebook.com) with `INSTAGRAM_USER_ID`; it is not renewed
  automatically: when it stops working, the owner regenerates it in the Meta dashboard ("API setup
  with Unified login" → Generate token). "API access blocked (code 200)" means Meta wants the owner to
  confirm their identity in the Meta dashboard/Instagram. Direct uploads must not carry `cover_url`
  (Meta refuses them with ProcessingFailedError); a bare "Request processing failed" is otherwise a
  Meta hiccup and is retried. Retries are duplicate-proof (containers remembered in the kv table).
- **YouTube** uploads as public; while the Google OAuth app is in Testing mode the login expires
  after 7 days → `youtube-login` again. The fixed thumbnail needs a verified channel.
- **YouTube downloads** need `data/youtube_cookies.txt` (from a spare Google account) + deno; when
  they fail with "Sign in to confirm you're not a bot", the cookies need re-exporting.
  YouTube PO tokens come from `clipfarm-pot` (bgutil server 2.0.2 on 127.0.0.1:4416, code in
  `~/bgutil-pot/server`, unit file `deploy/clipfarm-pot.service`); its version must match the
  `bgutil-ytdlp-pot-provider` pin in requirements.txt. Not installed by `deploy/setup.sh`.
- **TikTok**: posts arrive as drafts in the TikTok app inbox until TikTok audits the app.
- **Campaigns**: `<link> campaign:core #lacy` gives that link's clips the campaign's tags (set with
  `/campaign add`) plus `#lacy`, and a "submit by HH:MM" prompt + one reminder after posting.
  Reach campaigns ban after one rule break: never post campaign clips without their required tags.
- **Long streams**: split into parts automatically; a part that failed can be resent as
  `<link> 2:00:00-4:01:00` in the group.

## Where things are

- `data/clipfarm.db` (SQLite: jobs, clips, posts, post_stats, campaigns, kv), `data/clips/job-N/try-M/clip-XX.mp4`
  (+ `.preview.mp4`, `.base.mp4` hook-free master), `data/work/` (downloads, transcripts),
  `data/cover.jpg`, token files. Local clips are deleted after `LOCAL_RETENTION_DAYS`.
- Website for TikTok/Instagram cover: Cloudflare (`losclipos.sergeymartirosyan7438.workers.dev`),
  source in `site/` (upload the folder together with `cover.jpg`).

## Talking to the owner

Plain, short language; numbered steps for anything they must do by hand; say what you checked and
what you could not. When a choice is genuinely theirs, ask with options. Content rights: only post
clips the owner is allowed to post (streamers' and Rockstar's content is theirs).
