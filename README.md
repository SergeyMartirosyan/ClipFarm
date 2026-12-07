# ClipFarm

Paste a video link into Telegram and get back vertical (9:16) clips of its most viral moments, with captions.
You approve each clip with a tap, and approved clips queue up for posting to YouTube Shorts, TikTok and Instagram Reels.

Built to run free on an Oracle Cloud Always Free ARM VM.

```
Telegram link ─► yt-dlp ─► transcript ─► signals + LLM judge ─► snap cuts ─► 9:16 render + captions ─► R2 ─► Telegram review
                           (subs or       (loudness, replay      (sentences,   (facecam / face /
                            Whisper)       heatmap → Gemini,      shot cuts)     blur layouts)
                                           Haiku fallback)
```

## Status

| Step | State |
|---|---|
| 1. Telegram bot + job queue (SQLite) | ✅ |
| 2. Download (yt-dlp) + transcript (YouTube subs / faster-whisper) | ✅ |
| 3. Signals + Gemini judge with Claude Haiku fallback and a monthly cap | ✅ |
| 4. Render: boundary snapping, layout detection, burned captions, preview, R2 | ✅ |
| 5. Telegram approval (Post / Edit title / Skip / Undo) | ✅ |
| 6a. Posting scheduler (slots per day, poster service, Telegram reports, /schedule) | ✅ |
| 6b. Instagram Reels (Instagram Login, direct upload or R2 URL, auto token refresh) | ✅ |
| 6c. YouTube Shorts (OAuth Desktop client, resumable upload) | ✅ |
| 6d. TikTok (Content Posting API: drafts to the app inbox, or direct posts) | ✅ |
| 7. VM setup script, systemd services, self-check | ✅ |
| Twitch signals: viewer clips (Helix API) + chat replay bursts and emotes | ✅ |
| Gemini watches frames of the top 20 candidates and ranks them against each other | ✅ |
| Game-sound tagging (YAMNet: gunfire, explosions, crowd, laughing, screaming) | ✅ |
| Viewer clips without a Twitch app (public route), chat replay retries + partial coverage | ✅ |
| Dead air trimmed from clip openings (only when quiet and no game sounds) | ✅ |
| Stats: views, % watched, likes/shares read back from YouTube and Instagram; /views report of what works | ✅ |
| On-screen text (ELIMINATED, VICTORY…) | ⏳ |

## How clips are picked

| Job | Tool |
|---|---|
| Transcript | YouTube English subtitles (json3) when available, otherwise **faster-whisper** `small.en` |
| Audience signals | **Twitch VODs:** clips viewers made (weighted by views, Helix API) and chat replay bursts with emote mood (KEKW = funny, Pog = hype, monkaS = shock), shifted 5 s earlier for chat delay. **YouTube:** "most replayed" heatmap. **All:** game sounds and reactions from **YAMNet** (gunfire/explosions/crashes, crowd, laughing, screaming), each judged against its own level in the stream; loudness spikes vs. the surrounding minute. Viewer clips come from the Twitch API with app credentials, otherwise from Twitch's public web API (unofficial, fails soft). Weights: viewer clips 2.0, chat 1.5, replay 1.5, sounds 1.2, loudness 1.0, or 0.5 when any other signal exists. |
| Judge | **Gemini** (free tier) reads the full timestamped transcript plus hot zones annotated with chat mood, and the list of viewer clip titles (which describe the on-screen action the transcript can't show), and returns scored clips as JSON. If a model is unavailable or overloaded it moves down a chain of Flash models picked from what your key can use, then falls back to **Claude Haiku 5.5** with the same prompt and schema. Fallback spend is logged and capped per month. |
| Taste learning | Your 5 latest approved and 5 latest skipped clips are added to the prompt as examples |
| Clean cuts | Start/end snap to sentence boundaries, then to shot cuts within 0.8 s (ffmpeg scene detection); length forced into 20–60 s. Silence before the first word is cut (keeping 0.3 s) only if that stretch is quiet and has no game sounds, since in gaming the silent part can be the action. |
| Vision review | The 20 best non-overlapping candidates are shown to Gemini as 6 frames each, with what was said and how chat reacted. It scores how much happens on screen and the opening, flags menus/loading/idle screens and cutscenes, rates the streamer's own reaction, checks 2 frames from before each clip for a late start, and ranks all candidates against each other (one request per video; Claude fallback when every Gemini model fails; fails soft). Cutscenes with little streamer reaction are dropped: publishers such as Rockstar remove standalone cutscenes, story compilations, endings and plot twists. |
| Ranking | `final = 0.5 × LLM score + 0.5 × signal strength + rank bonus (−1…+1) − 3 if menu/idle`, where the LLM score includes the visual score once reviewed; non-overlapping, top N |
| Layout | OpenCV **YuNet** face detection on 12 frames: small steady webcam face → `facecam` (cam 40% top / game 60% bottom); big face → `face` (9:16 crop on the speaker); else → `blur` (full frame over a blurred copy). Per-channel overrides in `presets.json`. |
| Captions | Whisper word timestamps on the clip, 3-word uppercase groups, the spoken word highlighted, burned in with ffmpeg/libass |
| Hook text | The AI writes a short context line (max 8 words, e.g. "POV: you trust your getaway driver"), shown in a white box for the whole clip: on the webcam/game seam, above the video, or near the top |
| Post texts | Per clip: YouTube title, an Instagram/TikTok caption with searchable words, 3-5 hashtags, and a cover frame (the most expressive one, picked by the vision review) |
| Length | Follows the story: setup → payoff → reaction, as short as the story allows, 15-60 s (`CLIP_MIN_SECONDS` / `CLIP_MAX_SECONDS`). The judge names the payoff second and a clip is never cut before it; the vision review also sees frames after the end and extends clips that stop before the payoff |
| Cutscenes | Allowed when funny or surprising, at most `MAX_CUTSCENES` (2) per video; story spoilers are always dropped |
| Text options | 3 per clip (on-video hook + post caption, different styles); pick 1/2/3 in Telegram. A hook-free master is kept per clip so another hook is put on in about a minute |

## Install on the VM (one command)

On an Ubuntu 22.04/24.04 VM (Oracle Cloud Ampere A1 works):

```bash
git clone -b claude/friendly-mccarthy-bxlhi6 https://github.com/SergeyMartirosyan/ClipFarm.git
cd ClipFarm
./deploy/setup.sh                       # ffmpeg, Python env, models, systemd services
nano .env                               # paste your keys (see below)
.venv/bin/python -m clipfarm.check      # checks every tool and key, says what's wrong
sudo systemctl restart clipfarm-bot clipfarm-worker
journalctl -u clipfarm-worker -f        # watch a job run
```

## Manual setup (local or on the VM)

Requirements: Python 3.10+, `ffmpeg` (with libass), and a font such as DejaVu Sans (`fonts-dejavu-core` on Ubuntu).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./scripts/fetch_models.sh          # face model + YAMNet sound model (~4.5 MB); Whisper downloads itself
cp .env.example .env               # then fill it in
cp presets.example.json presets.json   # optional
```

Fill in `.env` (all keys are described in `.env.example`):

- `TELEGRAM_BOT_TOKEN`: from @BotFather. `TELEGRAM_OWNER_ID`: your numeric id (ask @userinfobot). Only that user can use the bot.
- `GEMINI_API_KEY`: from Google AI Studio (free).
- `ANTHROPIC_API_KEY`: from console.anthropic.com. Optional, used only as the fallback. Also set a spend limit in the console.
- `R2_*`: Cloudflare R2 bucket and keys. Optional; without them, clips stay local only (posting still works).
- `TWITCH_CLIENT_ID` / `TWITCH_CLIENT_SECRET`: free app at dev.twitch.tv/console/apps. Enables viewer clips for Twitch VODs. Chat replay needs no credentials (`TWITCH_CHAT=1`), but it uses Twitch's unofficial web endpoint: if Twitch changes it, jobs continue without chat and the status message says so.
- `YTDLP_COOKIES`: a Netscape cookies file for YouTube. Usually needed from datacenter IPs ("Sign in to confirm you're not a bot").

## Run

Two processes share `data/clipfarm.db`:

```bash
.venv/bin/python -m clipfarm.bot      # Telegram: links in, approvals
.venv/bin/python -m clipfarm.worker   # processes one link at a time
```

Then send the bot a link. You'll get a status message that updates as the job runs, then each clip as a 720p preview with **✅ Post · ✏️ Edit title · ⏭ Skip**.
Bot commands: `/queue`, `/stats`.

Without Telegram (for testing):

```bash
.venv/bin/python -m clipfarm.cli process "https://www.youtube.com/watch?v=..." --clips 3
.venv/bin/python -m clipfarm.cli cleanup
.venv/bin/python -m clipfarm.cli section "https://www.twitch.tv/videos/..." 6:00:00-6:01:00   # download test for long-stream parts
```

## Posting

Approving a clip (✅ Post) books the next free slot on every connected platform: `POSTS_PER_DAY`
evenly spaced slots inside `POST_WINDOW` in `POST_TZ`, with a few minutes of jitter. The clip
caption shows when it goes out; ↩️ Undo cancels it; `/schedule` lists what's coming. A separate
service (`python -m clipfarm.poster`) publishes at the slot time, even while the worker is busy,
and replies under the clip in Telegram with the link (or the error). Temporary failures are retried
(5, 10, 20 min); permanent ones are reported once.

**Instagram** (Instagram API with Instagram Login, no Facebook Page): needs a professional account,
a Meta app with "API setup with Instagram login", your account added and a token generated there
(`INSTAGRAM_ACCESS_TOKEN`). The video is uploaded straight from the VM (resumable upload); with
Cloudflare R2 and a public bucket URL set, Instagram fetches it from R2 instead. The token is
refreshed automatically before it expires. `clipfarm.check` shows the account and today's quota.
The dashboard's newer "API setup with Unified login" hands out an **EAA…** token instead: that
works too (via graph.facebook.com) with the account id from the same page in `INSTAGRAM_USER_ID`.
EAA tokens aren't renewed automatically; the poster checks it every 6 h and says in the group when
it needs regenerating.

**YouTube Shorts** (YouTube Data API): a Google Cloud project with the YouTube Data API v3 enabled,
an OAuth client of type *Desktop app* saved as `data/youtube_client.json`, and your Google account
added as a test user. Then log in once on the VM:

```bash
.venv/bin/python -m clipfarm.cli youtube-login
```

Open the printed link, allow access, and paste back the address the browser ends on (a
`127.0.0.1:8765` page that doesn't load, which is expected). From then on approved clips are booked
for YouTube too. Uploads ask for `YOUTUBE_PRIVACY` (default `public`); Google keeps uploads from
unaudited API projects private, so each upload reads back its real privacy and the group is told if
it went up as Private. While the OAuth app is in *Testing* mode, Google ends the login after 7 days;
the poster notices and asks in the group for `youtube-login` again. A daily-quota error is retried
after 6 hours.

**TikTok** (Content Posting API): an app on developers.tiktok.com with Login Kit (redirect URI
`TIKTOK_REDIRECT_URI`, the `site/tiktok-callback.html` page) and the Content Posting API, scopes
`user.info.basic,video.upload,video.publish`, keys in `TIKTOK_CLIENT_KEY` / `TIKTOK_CLIENT_SECRET`.
Log in once with `.venv/bin/python -m clipfarm.cli tiktok-login`. Until TikTok audits the app it only
allows private posts, so `TIKTOK_MODE=draft` (default) sends each clip to the TikTok app's inbox to
post with a tap; `TIKTOK_MODE=direct` posts with `TIKTOK_PRIVACY`. TikTok's API has no custom cover
image, only a frame.

## Friends and a group chat

- `TELEGRAM_ALLOWED_USERS=222,333`: friends' numeric ids (from @userinfobot) who may send links and
  use the buttons. Everyone else is ignored. The owner (`TELEGRAM_OWNER_ID`) always has access.
- `TELEGRAM_CHAT_ID=-100…`: the group the bot works in. Once set, it **only** reacts there (private
  messages and other groups are ignored) and all status messages, clips and posting reports go there.
  Add the bot to the group, **make it an admin** (no rights needed; admins see all messages, so pasted
  links work), send `/chatid` there, put the id in `.env` and restart the bot and worker.
- In the group, just paste a link. Clips show who approved or skipped them. To rename, tap ✏️ and
  *reply* to the bot's question; normal chat never renames anything.
- Approved clips post to the **owner's** connected accounts.

## Telegram troubleshooting

`python -m clipfarm.check` prints the bot id it used and what Telegram answered.

- **429 "retry after N" on getMe, or a ~30 s hang then 429**: Telegram is refusing to *log the bot in*.
  This is tied to the bot or the owner account, not to your server, network or IP, so a relay or another
  server won't help. Every request after the countdown makes Telegram try the login again, so stop the
  bot and the checks (`sudo systemctl stop clipfarm-bot clipfarm-worker`), wait a few hours, then run
  the check once. If it persists: ask @SpamBot whether the account is limited, report it to @BotSupport,
  or create the bot from another Telegram account (`TELEGRAM_OWNER_ID` is who may *use* the bot, not who created it).
  The bot itself backs off on its own (60 s doubling to 30 min) instead of restarting in a loop.
- **401 Unauthorized**: wrong or revoked token, or an old token still exported in your shell.
- **Your network blocks api.telegram.org** (connection errors while other sites work): route through a
  Cloudflare Worker. Create a Worker, paste `deploy/telegram-relay.js`, deploy, and set
  `TELEGRAM_API_BASE=https://<worker>.workers.dev` in `.env`.

## Long streams

A 2-hour 1080p60 VOD is ~7 GB (~15 GB of disk while downloading) and ~45 min of Whisper on two cores,
so long streams are never processed in one piece:

- **A time range in the message** processes only that part: `<link> 1:30:00-3:30:00`
  (also `from 1h30m to 3h`, a single start time, or a Twitch `?t=1h30m` link: 2 hours from there).
  Only that section is downloaded.
- **Up to `SCOUT_ABOVE_HOURS` (12 h)**: split into `PART_HOURS` (2 h) parts with a 1-minute overlap,
  queued one after another; clips arrive part by part.
- **Longer**: scouted first, without downloading video: Twitch chat activity (one sample per minute),
  viewer clips and YouTube's replay heatmap pick the `SCOUT_PARTS` hottest windows, and only those are
  processed. With no such data the bot asks for a time range.

Clip times shown in Telegram are always times in the full stream.

## Storage

- `data/work/job-N/`: the source download and audio, deleted when the job ends.
- `data/clips/job-N/clip-XX.mp4` (+ `.preview.mp4`): kept `LOCAL_RETENTION_DAYS` days for posting.
- R2 `clips/YYYY-MM-DD/job-N/clip-XX.mp4` + `.json` metadata: deleted after `R2_RETENTION_DAYS` days (the worker runs cleanup every 6 h).

## Clipping campaigns

For paid clipping campaigns (Content Rewards etc.) that want certain hashtags and a link submitted
soon after posting. Add a campaign once in Telegram:

```
/campaign add core https://contentrewards.com/c/campaigns/... #fortnite deadline:30
```

then send links for it with `campaign:<name>` and any extra tags (e.g. the streamer):

```
https://www.twitch.tv/videos/2951372661 0:00:00-3:00:00 campaign:core #lacy
```

That stream's clips (all its parts) carry `#fortnite #lacy` in every post: in the caption and at
the end of the YouTube title (the title is shortened, never the tags). Other clips don't get them.
When such a clip goes out, the poster's `📤 Posted` message adds *"🎯 Submit to campaign core by
14:32 (30 min) → link"* with a **✅ Submitted** button; 10 minutes before the deadline it reminds
once if nobody tapped it. `/campaigns` lists them, `/campaign remove <name>` deletes one (links
already queued keep their tags). TikTok drafts get the note without a deadline: the clock starts
when the draft is published in the app.

## Stats

The poster reads the numbers of every posted clip back from the platforms (every `STATS_EVERY_HOURS`,
default 2): every 6 h in a post's first two days, then daily until it is 30 days old. `/views [days]`
in Telegram shows totals per platform, the best and weakest clips, and the median views per layout,
length, posting hour, text option and streamer. For the whole table (to paste to Claude or a
spreadsheet):

```bash
.venv/bin/python -m clipfarm.cli views --csv              # last 30 days; --days N to change
.venv/bin/python -m clipfarm.cli views --refresh          # read the latest numbers first
```

Read-only: nothing is posted or changed. What each platform needs:

- **YouTube views, likes, comments**: nothing extra, the upload login can read them.
- **YouTube watch time, % watched, subscribers gained, shares**: in Google Cloud turn on the
  **YouTube Analytics API** (APIs & Services > Library) for ClipFarm's project, then run
  `youtube-login` again and tick every box. Restart the poster afterwards.
- **Instagram views, reach, shares, saves, watch time**: the token needs the insights permission
  (`instagram_manage_insights` for EAA tokens, `instagram_business_manage_insights` for IGAA ones).
  Generate a new token in the Meta dashboard with it and replace `INSTAGRAM_ACCESS_TOKEN` in `.env`,
  then restart the poster. Without it only likes and comments are read.
- **TikTok**: no numbers while posts arrive as drafts.

Missing permissions show up as ⚠️ lines under `/views`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Unit tests cover parsing, signals, snapping, layout math, captions, the DB and the judge fallback and cap. The end-to-end test renders real clips with ffmpeg from a synthetic video, with yt-dlp, the LLM and Whisper stubbed.

## Code map

```
clipfarm/
├── bot.py           Telegram bot (python-telegram-bot)
├── worker.py        job loop, Telegram notifications, cleanup
├── cli.py           run the pipeline without Telegram
├── config.py        .env settings
├── db.py            SQLite: jobs, clips, posts, post_stats, llm_usage, kv
├── messages.py      Telegram texts + buttons
├── notify.py        tiny sync Telegram client for the worker
├── media.py         ffmpeg/ffprobe helpers, scene cuts
├── storage.py       R2 upload + retention, local cleanup
├── poster.py        publishes approved clips at their slots, reads their stats back
├── analytics.py     post stats: collecting, /views report, CSV
├── campaigns.py     clipping campaigns: tags per link, submit prompt
├── publish/
│   ├── schedule.py    posting slots
│   ├── instagram.py   Instagram Reels client
│   ├── youtube.py     YouTube Shorts client + login
│   └── tiktok.py      TikTok client + login
└── pipeline/
    ├── run.py         orchestrates one link end to end
    ├── download.py    yt-dlp: video, heatmap, English subtitles
    ├── transcribe.py  json3 parser, faster-whisper
    ├── signals.py     loudness, heatmap, Twitch, sound signals → weighted hot zones
    ├── sounds.py      YAMNet game-sound / reaction tagging
    ├── twitch.py      viewer clips (Helix) + chat replay (GQL) → signals
    ├── judge.py       prompt, schema, Gemini → Haiku fallback
    ├── vision.py      Gemini watches frames of the shortlist, ranks it
    ├── select.py      boundary snapping, overlap removal
    ├── layout.py      face detection → facecam / face / blur
    ├── captions.py    word groups → ASS subtitles
    └── render.py      ffmpeg filter graphs, preview
```

## Content rights

Only clip content you own or have permission to repost. Platforms detect reuploads quickly, and strikes can ban all connected accounts.
