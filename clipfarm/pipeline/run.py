"""The whole pipeline for one link. Shared by the worker (Telegram) and the CLI."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..db import Database
from ..media import extract_audio, probe, scene_cuts
from ..storage import R2, clip_key
from . import captions, download, layout as layout_mod, render, select, signals, sounds, transcribe, twitch, vision
from .judge import Candidate, Judge

log = logging.getLogger(__name__)

StatusFn = Callable[[str, str], None]


@dataclass
class RenderedClip:
    idx: int
    total: int
    candidate: Candidate
    layout: str
    final_path: Path
    preview_path: Path
    r2_key: str | None
    public_url: str | None
    offset: float = 0.0  # where the processed section starts in the full video (clip times are relative)
    base_path: Path | None = None  # the clip without hook text, for swapping in another text option


class PipelineError(RuntimeError):
    pass


@dataclass
class TwitchSignals:
    clips: list[twitch.ViewerClip]
    chat: twitch.ChatData | None
    notes: list[str]  # what worked / what didn't, shown in the job status


def fetch_twitch_signals(cfg, source: download.Source, duration: float, offset: float = 0.0) -> TwitchSignals | None:
    """Viewer clips + chat replay for a Twitch VOD. Each part fails independently:
    a missing signal makes picks weaker, never fails the job."""
    vid = twitch.vod_id(source.url, source.video_id, source.extractor)
    if not vid:
        return None
    out = TwitchSignals(clips=[], chat=None, notes=[])
    if cfg.twitch_client_id and cfg.twitch_client_secret:
        try:
            out.clips = twitch.Helix(cfg.twitch_client_id, cfg.twitch_client_secret).vod_clips(vid)
            out.notes.append(f"{len(out.clips)} viewer clips")
        except Exception as exc:
            log.warning("Twitch viewer clips unavailable: %s", exc)
            out.notes.append("viewer clips failed")
    elif source.uploader_id:
        try:
            out.clips = twitch.public_vod_clips(source.uploader_id, vid, source.timestamp)
            out.notes.append(f"{len(out.clips)} viewer clips (public route)")
        except Exception as exc:
            log.warning("Twitch viewer clips (public route) unavailable: %s", exc)
            out.notes.append("viewer clips failed (public route)")
    else:
        out.notes.append("viewer clips off (channel unknown)")
    if offset or out.clips:
        # Viewer clips of the whole VOD: keep those in this section, in file time.
        out.clips = [dataclasses.replace(c, offset=c.offset - offset) for c in out.clips
                     if offset - c.duration < c.offset < offset + duration]
    if cfg.twitch_chat:
        try:
            out.chat = twitch.ChatReplay().fetch(vid, duration, start=offset)
            cov = "" if out.chat.coverage >= 0.995 else f" ({100 * out.chat.coverage:.0f}% of the VOD)"
            out.notes.append(f"{out.chat.total} chat messages{cov}")
        except Exception as exc:
            log.warning("Twitch chat replay unavailable: %s", exc)
            out.notes.append("chat replay failed")
    return out


def audience_note(tw: TwitchSignals | None, start: float, end: float, snd: sounds.SoundData | None = None) -> str:
    """How the audience (and the stream's audio) reacted inside a clip, in words, for the vision review."""
    notes = []
    if snd is not None:
        s = snd.summary(start, end)
        if s:
            notes.append(s)
    if tw is None:
        return "; ".join(notes)
    if tw.chat is not None:
        # The busiest 12 s of chat within the clip (chat time = video time + delay).
        a, b = int(start) + twitch.CHAT_DELAY_SECONDS, int(end) + twitch.CHAT_DELAY_SECONDS
        window = tw.chat.rate[a:b]
        if window.size:
            peak = a + int(window.argmax())
            s = tw.chat.summary(max(a, peak - 4))
            if s:
                notes.append(s)
    for c in sorted(twitch.clips_near(tw.clips, start, end), key=lambda c: c.views, reverse=True)[:2]:
        notes.append(f'viewers clipped this: "{c.title}" ({c.views} views)')
    return "; ".join(notes)


def annotate_zones(zones: list[signals.HotZone], tw: TwitchSignals | None, snd: sounds.SoundData | None = None) -> None:
    """Attach what was heard, what chat said and which viewer clips cover each hot zone, for the judge."""
    if snd is not None:
        for z in zones:
            s = snd.summary(z.t - 3, z.t + 4)
            if s:
                z.notes.append(s)
    if tw is None:
        return
    for z in zones:
        if tw.chat is not None:
            summary = tw.chat.summary(z.t + twitch.CHAT_DELAY_SECONDS - 2)
            if summary:
                z.notes.append(summary)
        near = sorted(twitch.clips_near(tw.clips, z.t - 5, z.t + 5), key=lambda c: c.views, reverse=True)
        for c in near[:2]:
            z.notes.append(f'viewer clip "{c.title}" ({c.views} views)')


def process(
    url: str,
    job_id: int,
    cfg,
    *,
    transcriber: transcribe.Transcriber,
    db: Database | None = None,
    on_status: StatusFn = lambda status, detail: None,
    on_clip: Callable[[RenderedClip], None] = lambda clip: None,
    on_source: Callable[[download.Source], None] = lambda src: None,
    keep_workdir: bool = False,
    attempt: int = 1,
    section: tuple[float, float] | None = None,
) -> list[RenderedClip]:
    workdir = work_dir_for(cfg, url if section is None else f"{url}#{int(section[0])}-{int(section[1])}")
    # A re-run (after a worker restart) gets its own folder: earlier clips may already be approved.
    outdir = cfg.clips_dir / f"job-{job_id}" / f"try-{attempt}"
    if cfg.keep_last_source:
        drop_other_sources(cfg, keep=workdir)  # a big stream needs ~15 GB while downloading
    workdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        result = _process(url, job_id, cfg, workdir, outdir, transcriber, db, on_status, on_clip, on_source, section,
                          attempt)
    except BaseException:
        # Keep the (possibly multi-GB) download: sending the same link again skips re-downloading.
        # Old leftovers are removed by the regular cleanup.
        log.info("Job failed; keeping %s so a retry of this link reuses the download", workdir)
        raise
    if keep_workdir or cfg.keep_last_source:
        # Kept for re-runs of this link (download + transcript reused); the next new link removes it.
        for leftover in workdir.glob("clip-*"):
            leftover.unlink(missing_ok=True)
    else:
        shutil.rmtree(workdir, ignore_errors=True)
    return result


def drop_other_sources(cfg, keep: Path) -> None:
    """Delete downloads kept from other links, so only one stream is ever stored."""
    for d in cfg.work_dir.glob("src-*"):
        if d.is_dir() and d != keep:
            shutil.rmtree(d, ignore_errors=True)
            log.info("Removed the kept download of an earlier stream (%s)", d.name)


def work_dir_for(cfg, url: str) -> Path:
    """Scratch folder per source URL (not per job), so retries find the earlier download."""
    return cfg.work_dir / ("src-" + hashlib.sha1(url.strip().encode()).hexdigest()[:12])


def _process(url, job_id, cfg, workdir, outdir, transcriber, db, on_status, on_clip, on_source, section=None,
             attempt: int = 1):
    # 1. Download -------------------------------------------------------------
    from ..longform import hms

    on_status("downloading", f"{hms(section[0])}–{hms(section[1])}" if section else "")
    meta = download.probe_info(url, cfg.ytdlp_cookies)
    if meta.get("is_live"):
        raise PipelineError("That stream is still live. Send the link again once the VOD is available.")
    full = float(meta.get("duration") or 0)
    if section is not None and full:
        section = (max(0.0, section[0]), min(full, section[1]))
        if section[1] - section[0] < 60:
            raise PipelineError(f"That time range is outside the video (it is {hms(full)} long).")
    length = (section[1] - section[0]) if section else full
    if length and length > cfg.max_source_hours * 3600:
        raise PipelineError(
            f"That's {length / 3600:.1f} h in one piece; the limit is {cfg.max_source_hours:g} h (MAX_SOURCE_HOURS)."
        )
    offset = section[0] if section else 0.0
    source = download.download(url, workdir, cfg.ytdlp_cookies, section)
    if source.section_start is not None:
        offset = source.section_start  # the real start of the file (a segment boundary)
    if offset:
        # The file starts at `offset`: shift the video-wide replay heatmap into file time.
        source.heatmap = [
            {**seg, "start_time": seg.get("start_time", 0) - offset, "end_time": seg.get("end_time", 0) - offset}
            for seg in source.heatmap if seg.get("end_time", 0) > offset
        ]
    vinfo = probe(source.video_path)
    duration = vinfo.duration or source.duration
    source.duration = duration
    on_source(source)

    audio = None
    if vinfo.has_audio:
        audio = workdir / "audio.wav"
        done = workdir / "audio.done"
        if not (done.exists() and audio.exists()):
            done.unlink(missing_ok=True)
            extract_audio(source.video_path, audio)
            done.touch()

    # Twitch chat/clips download over the network while Whisper uses the CPU.
    with ThreadPoolExecutor(1) as pool:
        tw_future = pool.submit(fetch_twitch_signals, cfg, source, duration, offset)

        # 2. Transcript ---------------------------------------------------------
        cached = workdir / "transcript.json"
        segments: list[transcribe.Segment] = transcribe.load_segments(cached)
        if segments:
            on_status("transcribing", "reusing the transcript from the last run of this link")
        else:
            on_status("transcribing", "using site subtitles" if source.subtitles_path else "running Whisper")
            if source.subtitles_path:
                segments = transcribe.parse_json3(source.subtitles_path)
            if len(segments) < 10 and audio is not None:
                segments = transcriber.transcribe(audio)
            if segments:
                transcribe.save_segments(segments, cached)
        if not segments:
            raise PipelineError("No speech found; there's nothing for the judge to read.")

        if not tw_future.done():
            on_status("transcribing", "waiting for Twitch chat")
        tw = tw_future.result()

    # 3. Signals + judge --------------------------------------------------------
    extra: dict = {}
    if tw is not None:
        if tw.clips:
            extra[signals.VIEWER_CLIPS] = twitch.viewer_clip_signal(tw.clips, int(duration) + 1)
        if tw.chat is not None and tw.chat.total > 0:
            extra[signals.CHAT] = twitch.chat_signal(tw.chat)
    snd = None
    if audio is not None:
        tagger = sounds.load_tagger(cfg.sound_model_path, cfg.sound_labels_path)
        if tagger is not None:
            on_status("analyzing", "listening for game sounds and reactions")
            try:
                snd = tagger.tag(audio)
                extra[signals.SOUND] = sounds.sound_signal(snd)
            except Exception as exc:  # an optional signal must never fail the job
                log.warning("Sound tagging failed: %s", exc)
    loud = signals.loudness_per_second(audio) if audio is not None else None
    sig = signals.build_signals(duration, loud, source.heatmap, extra)
    on_status("analyzing", "signals: " + sig.describe() + (f"; {', '.join(tw.notes)}" if tw else ""))
    zones = signals.hot_zones(sig)
    annotate_zones(zones, tw, snd)
    judge = Judge(cfg, db)
    candidates = judge.pick(
        title=source.title,
        uploader=source.uploader,
        duration=duration,
        transcript=transcribe.format_for_llm(segments),
        zones=zones,
        viewer_clips=tw.clips if tw else None,
    )

    # Per-second "something happened in the game" signal for finding the cause of a reaction just
    # before a clip's start. Only game sounds (crash, explosion, gunfire, crowd): the streamer's own
    # shouting is the reaction itself, and chat lags behind the action.
    action = sounds.event_signal(snd) if snd is not None else None
    snapped: list[Candidate] = []
    for c in candidates:
        cuts = scene_cuts(source.video_path, c.start - 3, c.start + 3) + scene_cuts(
            source.video_path, c.end - 3, c.end + 3
        )
        start, end = select.snap_boundaries(
            c.start, c.end, segments, cuts, cfg.clip_min_seconds, cfg.clip_max_seconds, duration
        )
        kept = select.keep_payoff(start, end, c.payoff_at, segments, cfg.clip_max_seconds, duration)
        if kept != (start, end):
            log.info("Clip %.0f-%.0fs: extended to %.0f-%.0fs so it doesn't end before the payoff", start, end, *kept)
            start, end = kept
        cause = select.extend_to_cause(start, end, action, segments, cfg.clip_max_seconds)
        if cause < start:
            log.info("Clip %.0f-%.0fs: starting %.0fs earlier to include what caused the reaction",
                     start, end, start - cause)
            start = cause
        c = select.with_bounds(c, start, end)
        c.signal_score = sig.strength(start, end)
        c.extra["audience"] = audience_note(tw, start, end, snd)
        snapped.append(c)

    # Second look: Gemini watches frames of the best non-overlapping candidates and ranks them.
    shortlist = select.choose(snapped, max(cfg.clips_per_video, cfg.vision_candidates))  # cutscenes capped later
    if cfg.vision_review and cfg.gemini_api_key and len(shortlist) > 1:
        on_status("analyzing", f"AI is watching the top {len(shortlist)} candidates")
        note = vision.VisionReviewer(cfg, judge).review(source.video_path, shortlist, segments)
        log.info("Vision review: %s", note)
    for c in shortlist:  # the review may have moved an end past the end of the video
        c.end = min(c.end, duration)
    dropped = [c for c in shortlist if c.extra.get("exclude")]
    if dropped:
        log.info("Dropped %d candidates: %s", len(dropped), "; ".join(sorted({c.extra["exclude"] for c in dropped})))
        shortlist = [c for c in shortlist if not c.extra.get("exclude")]
    chosen = select.choose(shortlist, cfg.clips_per_video, max_cutscenes=cfg.max_cutscenes)
    for rank, c in enumerate(chosen, start=1):  # choose() returns best first
        c.extra["rank"] = rank
        if c.cover_at is None:  # no vision verdict: the strongest second of the clip
            a, b = int(c.start), max(int(c.start) + 1, int(c.end))
            window = sig.combined[a:b]
            c.cover_at = float(a + int(window.argmax())) if window.size else c.start + 1
    # Present in story order; scores and ranks are shown on each clip.
    chosen.sort(key=lambda c: c.start)
    if not chosen:
        raise PipelineError("The judge found no usable clips in this video.")

    # 4. Render -------------------------------------------------------------------
    presets = layout_mod.load_presets(cfg.presets_path)
    stream_cam = None
    cam_searched = False
    if vinfo.width > vinfo.height and (source.uploader or "").lower() not in presets and cfg.face_model_path.exists():
        on_status("rendering", "finding the streamer's webcam")
        stream_cam = layout_mod.find_stream_webcam(
            source.video_path, duration, vinfo.width, vinfo.height, cfg.face_model_path)
        cam_searched = True
        if stream_cam:
            log.info("Webcam found at x=%.0f y=%.0f (face %.0fx%.0f px)", *stream_cam)
        else:
            log.info("No fixed webcam in this stream: gameplay clips use the full picture")
    r2 = R2(cfg) if cfg.r2_enabled else None
    rendered: list[RenderedClip] = []
    for i, c in enumerate(chosen, start=1):
        on_status("rendering", f"{i}/{len(chosen)}")
        lay = layout_mod.choose_layout(
            source.video_path, c.start, c.end, vinfo.width, vinfo.height,
            cfg.face_model_path, source.uploader, presets,
            stream_cam=stream_cam, cam_searched=cam_searched,
        )
        ass_path = None
        words: list = []
        if audio is not None:
            clip_audio = extract_audio(source.video_path, workdir / f"clip-{i:02d}.wav", c.start, c.end)
            words = [w for s in transcriber.transcribe(clip_audio, words=True) for w in s.words]
            cut = select.dead_air_trim(
                words[0].start if words else 0.0, c.start, c.end - c.start, cfg.clip_min_seconds - 5,
                loud_db=loud, sound=extra.get(signals.SOUND),
            ) if words else 0.0
            if cut:
                log.info("Clip %d: trimming %.1fs of dead air before the first word", i, cut)
                c.start = round(c.start + cut, 2)
                words = [transcribe.Word(w.start - cut, w.end - cut, w.text) for w in words if w.end > cut]
        if words or c.overlay:
            ass_path = captions.write_ass(
                words, workdir / f"clip-{i:02d}.ass", margin_v=render.caption_margin(lay),
                hook=c.overlay, hook_pos=render.hook_position(lay), duration=c.end - c.start,
            )
        c.extra["cover_offset"] = round(min(max(0.0, (c.cover_at or c.start) - c.start), max(0.0, c.end - c.start - 0.5)), 2)
        # Several hook texts to choose from: also keep the clip without one, so another option can
        # be put on in a minute later (the source video is gone by then).
        base = base_ass = None
        if len({t["overlay"] for t in c.texts if t.get("overlay")}) > 1:
            base = outdir / f"clip-{i:02d}.base.mp4"
            if words:
                base_ass = captions.write_ass(words, workdir / f"clip-{i:02d}.base.ass",
                                              margin_v=render.caption_margin(lay), duration=c.end - c.start)
        final = render.render_clip(
            source.video_path, c.start, c.end, lay, ass_path, outdir / f"clip-{i:02d}.mp4", vinfo.has_audio,
            base_out=base, base_ass=base_ass,
        )
        preview = render.render_preview(final, outdir / f"clip-{i:02d}.preview.mp4")

        key = url_ = None
        if r2 is not None:
            key = clip_key(job_id, i, attempt)
            try:
                url_ = r2.upload(final, key, "video/mp4")
                r2.upload_json(
                    {
                        "source_url": url, "source_title": source.title,
                        "start": c.start + offset, "end": c.end + offset,
                        "title": c.title, "hashtags": c.hashtags, "reason": c.reason,
                        "llm_score": c.llm_score, "signal_score": c.signal_score, "judge_model": c.model,
                    },
                    key.replace(".mp4", ".json"),
                )
            except Exception as exc:  # a storage hiccup shouldn't lose a rendered clip
                log.warning("R2 upload failed for %s: %s", key, exc)
                key = url_ = None

        clip = RenderedClip(
            idx=i, total=len(chosen), candidate=c, layout=lay.kind,
            final_path=final, preview_path=preview, r2_key=key, public_url=url_, offset=offset, base_path=base,
        )
        rendered.append(clip)
        on_clip(clip)
    return rendered
