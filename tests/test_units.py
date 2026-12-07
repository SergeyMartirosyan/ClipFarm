import json
from types import SimpleNamespace

import numpy as np
import pytest

from clipfarm import db as dbm
from clipfarm import messages
from clipfarm.pipeline import captions, layout, select, signals, transcribe
from clipfarm.pipeline.judge import CLIP_SCHEMA, Candidate, _gemini_schema, build_user_prompt, parse_candidates
from clipfarm.pipeline.transcribe import Segment, Word


# --- transcript ------------------------------------------------------------------

def test_parse_json3_clamps_overlaps_and_skips_appends(tmp_path):
    data = {
        "events": [
            {"tStartMs": 0, "dDurationMs": 5000, "segs": [{"utf8": "hello"}, {"utf8": " world"}]},
            {"tStartMs": 2000, "dDurationMs": 10, "aAppend": 1, "segs": [{"utf8": "\n"}]},
            {"tStartMs": 3000, "dDurationMs": 4000, "segs": [{"utf8": "second  line"}]},
            {"tStartMs": 8000, "dDurationMs": 1000},
        ]
    }
    p = tmp_path / "subs.en.json3"
    p.write_text(json.dumps(data))
    segs = transcribe.parse_json3(p)
    assert [s.text for s in segs] == ["hello world", "second line"]
    assert segs[0].end == pytest.approx(3.0)  # clamped to the next line's start
    assert segs[1].end == pytest.approx(7.0)


def test_format_for_llm():
    out = transcribe.format_for_llm([Segment(1.25, 2, "hi"), Segment(65.0, 66, "there")])
    assert out == "[1.2] hi\n[65.0] there" or out == "[1.3] hi\n[65.0] there"


# --- signals -----------------------------------------------------------------------

def test_loudness_spike_becomes_hot_zone():
    db = np.full(600, -30.0, dtype=np.float32)
    db += np.random.default_rng(0).normal(0, 0.5, 600).astype(np.float32)
    db[300:304] = -8.0  # a shout
    sig = signals.build_signals(600, db, None)
    zones = signals.hot_zones(sig, limit=3)
    assert zones and abs(zones[0].t - 301) <= 3
    assert "loudness spike" in zones[0].reasons
    assert sig.strength(295, 310) == pytest.approx(1.0)


def test_heatmap_score_stretches_contrast():
    hm = [{"start_time": i * 10, "end_time": (i + 1) * 10, "value": 0.3} for i in range(10)]
    hm[4]["value"] = 1.0
    s = signals.heatmap_score(hm, 100)
    assert s[45] == pytest.approx(1.0) and s[5] == pytest.approx(0.0)


def test_no_signals_is_all_zero():
    sig = signals.build_signals(120, None, None)
    assert sig.combined.shape == (120,) and sig.combined.max() == 0
    assert signals.hot_zones(sig) == []


# --- judge parsing ---------------------------------------------------------------------

def test_parse_candidates_validates_and_clamps():
    raw = json.dumps({"clips": [
        {"start": 10, "end": 40, "title": "Good", "hashtags": ["#Gaming", "fail"], "hook": 12,
         "standalone": 7, "payoff": "8", "reason": "funny"},
        {"start": 50, "end": 40, "title": "backwards", "hashtags": [], "hook": 1, "standalone": 1,
         "payoff": 1, "reason": ""},
        {"start": 90, "end": 500, "title": "past end", "hashtags": [], "hook": 1, "standalone": 1,
         "payoff": 1, "reason": ""},
    ]})
    cands = parse_candidates(raw, duration=100, model="m")
    assert len(cands) == 1
    c = cands[0]
    assert c.hook == 10 and c.payoff == 8 and c.hashtags == ["gaming", "fail"]


def test_gemini_schema_drops_additional_properties():
    s = _gemini_schema(CLIP_SCHEMA)
    assert "additionalProperties" not in json.dumps(s)
    assert "additionalProperties" in json.dumps(CLIP_SCHEMA)  # original untouched


def test_prompt_contains_zones_and_taste():
    p = build_user_prompt(
        title="T", uploader="U", duration=100, transcript="[1.0] hi",
        zones=[signals.HotZone(50, 0.9, ["replay peak"])], want=5, min_len=20, max_len=60,
        approved_examples=['"A" (x)'], skipped_examples=['"B" (y)'],
    )
    assert "50s  0.90  replay peak" in p and "APPROVED" in p and "SKIPPED" in p and "[1.0] hi" in p


# --- boundary snapping + choosing ---------------------------------------------------------

SEGS = [Segment(float(t), float(t) + 4.5, f"s{t}") for t in range(0, 300, 5)]


def test_snap_moves_to_sentence_boundaries():
    s, e = select.snap_boundaries(11.5, 42.0, SEGS, [], 20, 60, 300)
    assert s == 10.0 and e == 44.5


def test_snap_prefers_nearby_scene_cut():
    s, e = select.snap_boundaries(11.5, 42.0, SEGS, [10.4], 20, 60, 300)
    assert s == 10.4


def test_snap_enforces_length():
    s, e = select.snap_boundaries(10, 200, SEGS, [], 20, 60, 300)
    assert e - s <= 60
    s, e = select.snap_boundaries(10, 15, SEGS, [], 20, 60, 300)
    assert e - s >= 20


def test_snap_near_video_end():
    s, e = select.snap_boundaries(290, 299, SEGS, [], 20, 60, 300)
    assert e <= 300 and e - s >= 20


def _cand(start, end, hook):
    return Candidate(start, end, "t", [], hook, 5, 5, "")


def test_choose_drops_overlaps_keeps_best():
    a, b, c = _cand(0, 30, 9), _cand(10, 40, 5), _cand(50, 80, 7)
    chosen = select.choose([b, a, c], limit=5)
    assert chosen == [a, c]


# --- layout -------------------------------------------------------------------------------

def test_layout_facecam_for_small_steady_face():
    faces = [[(100, 800, 120, 140)] for _ in range(10)]
    lay = layout.decide(faces, 1920, 1080)
    assert lay.kind == "facecam"
    cam, game = lay.cam, lay.main
    assert 0 <= cam.x and cam.x + cam.w <= 1920 and cam.y + cam.h <= 1080
    assert abs(cam.w / cam.h - 1080 / 768) < 0.05
    assert game.h == 1080 and abs(game.w / game.h - 1080 / 1152) < 0.01
    assert all(v % 2 == 0 for v in (cam.w, cam.h, game.w, game.h))


def test_layout_face_follow_for_big_face():
    faces = [[(1200, 200, 500, 600)] for _ in range(10)]
    lay = layout.decide(faces, 1920, 1080)
    assert lay.kind == "face"
    assert lay.main.h == 1080 and lay.main.x + lay.main.w <= 1920
    assert abs(lay.main.w / 1080 - 9 / 16) < 0.01


def test_layout_blur_without_faces_and_vertical_source():
    assert layout.decide([[] for _ in range(10)], 1920, 1080).kind == "blur"
    assert layout.decide([], 1080, 1920).kind == "vertical"


# --- captions -------------------------------------------------------------------------------

def test_caption_grouping_and_ass():
    words = [Word(0.0, 0.3, "So"), Word(0.3, 0.6, "this"), Word(0.6, 0.9, "is"),
             Word(0.9, 1.2, "crazy."), Word(2.5, 2.8, "Wait{x}")]
    groups = captions.group_words(words)
    assert [len(g) for g in groups] == [3, 1, 1]
    ass = captions.build_ass(words)
    assert ass.count("Dialogue:") == 5
    assert "WAIT(X)" in ass and "{x}" not in ass
    assert "0:00:00.00" in ass


# --- db + messages ----------------------------------------------------------------------------

def test_db_job_lifecycle_and_messages(tmp_path):
    d = dbm.Database(tmp_path / "t.db")
    j1, j2 = d.add_job("https://a"), d.add_job("https://b")
    assert d.queue_position(j2) == 2
    claimed = d.claim_next_job()
    assert claimed["id"] == j1 and claimed["status"] == "downloading"
    d.update_job(j1, status="rendering")
    assert d.requeue_stuck_jobs() == 1
    cid = d.add_clip(job_id=j1, idx=1, total=3, start=10, end=40, title="Hi", hashtags="a b",
                     final_score=7.5, layout="facecam", judge_model="m")
    clip = d.get_clip(cid)
    assert "Clip 1/3" in messages.clip_caption(clip) and "#a #b" in messages.clip_caption(clip)
    assert messages.clip_buttons(clip)[0][0][1] == f"ok:{cid}"
    d.set_clip_decision(cid, dbm.APPROVED)
    clip = d.get_clip(cid)
    assert "Approved" in messages.clip_caption(clip)
    assert messages.clip_buttons(clip) == [[("↩️ Undo", f"undo:{cid}")]]
    assert d.recent_decisions(dbm.APPROVED)[0]["id"] == cid
    d.record_llm_usage("anthropic", "m", 1000, 100, 0.01)
    assert d.spend_this_month("anthropic") == pytest.approx(0.01)
    d.kv_set("k", "v")
    assert d.kv_get("k") == "v"
    d.kv_set("k", None)
    assert d.kv_get("k") is None


# --- judge fallback ------------------------------------------------------------------------------

def _judge(tmp_path, monkeypatch, cap=2.0):
    import dataclasses

    from clipfarm.config import load_config
    from clipfarm.pipeline import judge as judge_mod

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    cfg = dataclasses.replace(
        load_config(env_file=str(tmp_path / "none.env")),
        gemini_api_key="g", anthropic_api_key="a", fallback_monthly_cap_usd=cap,
    )
    monkeypatch.setattr(judge_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(judge_mod.Judge, "_gemini_chain", lambda self: ["flash-a", "flash-b"])
    db = dbm.Database(tmp_path / "j.db")
    return judge_mod, judge_mod.Judge(cfg, db), db


GOOD = json.dumps({"clips": [{"start": 1, "end": 30, "title": "x", "hashtags": [], "hook": 5,
                              "standalone": 5, "payoff": 5, "reason": ""}]})
PICK = dict(title="t", uploader="u", duration=100, transcript="[1.0] hi", zones=[])


def test_judge_uses_gemini_when_it_works(tmp_path, monkeypatch):
    jm, j, _ = _judge(tmp_path, monkeypatch)
    monkeypatch.setattr(jm.Judge, "_call_gemini", lambda self, p, m: GOOD)
    monkeypatch.setattr(jm.Judge, "_call_claude", lambda self, p: pytest.fail("fallback used"))
    assert j.pick(**PICK)[0].model == "flash-a"


def test_judge_falls_back_to_claude(tmp_path, monkeypatch):
    jm, j, _ = _judge(tmp_path, monkeypatch)
    calls = []

    def boom(self, p, m):
        calls.append(m)
        raise RuntimeError("429 quota")

    monkeypatch.setattr(jm.Judge, "_call_gemini", boom)
    monkeypatch.setattr(jm.Judge, "_call_claude", lambda self, p: GOOD)
    assert j.pick(**PICK)[0].model == j.cfg.fallback_model
    assert calls == ["flash-a", "flash-b", "flash-a"]


def test_judge_respects_fallback_cap(tmp_path, monkeypatch):
    jm, j, db = _judge(tmp_path, monkeypatch, cap=0.5)
    db.record_llm_usage("anthropic", "m", 0, 0, 0.6)
    monkeypatch.setattr(jm.Judge, "_call_gemini", lambda self, p, m: "not json")
    monkeypatch.setattr(jm.Judge, "_call_claude", lambda self, p: pytest.fail("cap ignored"))
    with pytest.raises(jm.JudgeBudgetExceeded):
        j.pick(**PICK)



def test_claude_fallback_streams_with_room_for_thinking(tmp_path, monkeypatch):
    """Job #77: 18 clips + Haiku's thinking overflowed max_tokens=16000 and the reply was thrown away."""
    import anthropic

    jm, j, db = _judge(tmp_path, monkeypatch)
    seen = {}

    class Stream:
        def __init__(self, stop="end_turn"):
            self.stop = stop

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text=GOOD)],
                                   usage=SimpleNamespace(input_tokens=100_000, output_tokens=40_000))

    def stream(**kw):
        seen.update(kw)
        return Stream()

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    assert j.claude_json("sys", "prompt", CLIP_SCHEMA) == GOOD
    assert seen["max_tokens"] >= 64000 and seen["output_config"]["format"]["schema"] is CLIP_SCHEMA
    assert db.spend_this_month("anthropic") == pytest.approx((100_000 * 0.10 + 40_000 * 0.50) / 1e6)

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(
        messages=SimpleNamespace(stream=lambda **kw: Stream("max_tokens"))))
    with pytest.raises(jm.JudgeError, match="cut off"):
        j.claude_json("sys", "prompt", CLIP_SCHEMA)

# --- config + gemini model picking ---------------------------------------------------------------

def test_empty_env_values_fall_back_to_defaults(tmp_path, monkeypatch):
    from clipfarm.config import load_config

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("TELEGRAM_API_BASE", "")
    monkeypatch.setenv("GEMINI_MODEL", "")
    cfg = load_config(env_file=str(tmp_path / "none.env"))
    assert cfg.telegram_api_base == "https://api.telegram.org"
    assert cfg.gemini_model == "gemini-flash-latest"


def test_pick_flash_model_prefers_stable_newest_full_flash():
    from clipfarm.pipeline.judge import pick_flash_model

    names = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.0-flash-preview",
             "gemini-2.5-pro", "gemini-2.5-flash-preview-tts", "gemini-2.5-flash-image", "embedding-001"]
    assert pick_flash_model(names) == "gemini-2.5-flash"
    assert pick_flash_model(["gemini-3.0-flash-preview", "gemini-2.0-flash-lite"]) == "gemini-3.0-flash-preview"
    assert pick_flash_model(["gemini-2.5-pro"]) is None


def test_resolve_gemini_model_falls_back_when_missing():
    from types import SimpleNamespace

    from clipfarm.pipeline import judge as jm

    jm._RESOLVED_MODELS.clear()
    models = [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
              SimpleNamespace(name="models/gemini-2.5-flash-lite", supported_actions=["generateContent"]),
              SimpleNamespace(name="models/text-embedding-004", supported_actions=["embedContent"])]
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: models))
    assert jm.resolve_gemini_model(client, "gemini-flash-latest") == "gemini-2.5-flash"
    assert jm.resolve_gemini_model(client, "gemini-2.5-flash-lite") == "gemini-2.5-flash-lite"
    jm._RESOLVED_MODELS.clear()


def test_overloaded_model_moves_to_next_in_chain(tmp_path, monkeypatch):
    jm, j, _ = _judge(tmp_path, monkeypatch)

    def call(self, p, m):
        if m == "flash-a":
            raise RuntimeError("503 UNAVAILABLE high demand")
        return GOOD

    monkeypatch.setattr(jm.Judge, "_call_gemini", call)
    assert j.pick(**PICK)[0].model == "flash-b"


def test_gemini_model_chain_order():
    from types import SimpleNamespace

    from clipfarm.pipeline import judge as jm

    jm._RESOLVED_MODELS.clear()
    names = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.8-flash-lite", "gemini-3.9-flash-preview", "gemini-3.8-pro"]
    models = [SimpleNamespace(name=f"models/{n}", supported_actions=["generateContent"]) for n in names]
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: models))
    assert jm.gemini_model_chain(client, "gemini-flash-latest") == [
        "gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.9-flash-preview"]
    jm._RESOLVED_MODELS.clear()


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(dbm.SCHEMA.replace("    vision_note         TEXT NOT NULL DEFAULT '',\n", ""))
    con.close()
    d = dbm.Database(path)
    cid = d.add_clip(job_id=d.add_job("u"), idx=1, total=1, start=0, end=30, title="t", vision_note="saw a goal")
    assert d.get_clip(cid)["vision_note"] == "saw a goal"
    dbm.Database(path)  # second open must not try to add the column again


# --- webcam: fixed across the stream vs. faces in the game -------------------------------------

def _cam_samples():
    """80 frames across a 1920x1080 stream: the streamer's cam face sits bottom-left in ~60% of
    them (head moving a little); a cutscene character's face shows up mid-screen in a few."""
    import random

    rng = random.Random(1)
    samples = []
    for i in range(80):
        faces = []
        if i % 5 != 0 and i % 7 != 0:
            faces.append((120 + rng.uniform(-15, 15), 820 + rng.uniform(-10, 10), 110, 130))
        if 30 <= i < 36:
            faces.append((900 + i * 20, 300, 140, 170))  # game character, moving
        samples.append(faces)
    return samples


def test_webcam_found_from_fixed_face_not_game_faces():
    cam = layout.webcam_from_faces(_cam_samples(), 1920, 1080)
    assert cam is not None
    assert 100 <= cam[0] <= 140 and 800 <= cam[1] <= 840


def test_no_webcam_when_faces_only_come_from_the_game():
    samples = [[(400 + 60 * (i % 9), 200 + 40 * (i % 5), 120, 140)] if i % 3 == 0 else [] for i in range(80)]
    assert layout.webcam_from_faces(samples, 1920, 1080) is None


def test_clip_where_cam_is_hidden_shows_the_game():
    cam = (120.0, 820.0, 110.0, 130.0)
    hidden = [[(1500, 300, 140, 170)] for _ in range(12)]          # only a cutscene face
    assert not layout.webcam_visible(hidden, cam, 1920, 1080)
    assert layout.decide(hidden, 1920, 1080, allow_facecam=False).kind == "blur"
    visible = [[(125, 815, 112, 128)] if i % 2 else [] for i in range(12)]  # cam face in half the frames
    assert layout.webcam_visible(visible, cam, 1920, 1080)


def test_choose_layout_uses_stream_cam(monkeypatch, tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    cam = (120.0, 820.0, 110.0, 130.0)
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: [[(1500, 300, 140, 170)] for _ in range(12)])
    lay = layout.choose_layout("v", 0, 30, 1920, 1080, model, stream_cam=cam, cam_searched=True)
    assert lay.kind == "blur"  # cam hidden: no zoom into a game face
    lay = layout.choose_layout("v", 0, 30, 1920, 1080, model, stream_cam=None, cam_searched=True)
    assert lay.kind == "blur"  # stream has no webcam at all
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: [[(125, 815, 112, 128)] for _ in range(12)])
    lay = layout.choose_layout("v", 0, 30, 1920, 1080, model, stream_cam=cam, cam_searched=True)
    assert lay.kind == "facecam" and lay.cam.x < 200


# --- views pack: hook overlay, post caption, cover, scores ------------------------------------------

def test_judge_returns_three_text_options_payoff_and_cutscene():
    texts = [{"overlay": "He would NOT stay down", "caption": "Bro just kept coming 💀"},
             {"overlay": "POV: the NPC has plot armor", "caption": "Why won't he die 😭"},
             {"overlay": "How is he still alive", "caption": "GTA 6 NPCs are built different 🔥"}]
    raw = json.dumps({"clips": [{"start": 10, "end": 55, "title": "t", "hashtags": ["gta6"], "hook": 8,
                                 "standalone": 7, "payoff": 8, "reason": "r", "payoff_at": 50, "cutscene": True,
                                 "texts": texts}]})
    c = parse_candidates(raw, 100, "m")[0]
    assert c.overlay == "He would NOT stay down" and c.caption == "Bro just kept coming 💀"
    assert len(c.texts) == 3 and c.payoff_at == 50 and c.cutscene
    assert "texts" in CLIP_SCHEMA["properties"]["clips"]["items"]["required"]
    # An older single-text answer still works.
    old = json.dumps({"clips": [{"start": 10, "end": 35, "title": "t", "hashtags": [], "hook": 8, "standalone": 7,
                                 "payoff": 8, "reason": "r", "overlay": "Speed thought he was a stealth expert",
                                 "caption": "Speed tries stealth."}]})
    c = parse_candidates(old, 100, "m")[0]
    assert c.overlay == "Speed thought he was a stealth expert" and len(c.texts) == 1 and c.payoff_at is None


def test_hook_overlay_in_ass_without_emoji():
    ass = captions.build_ass([Word(0.1, 0.5, "hi")], hook='"POV: he trusted the getaway driver 😂🔥"',
                             hook_pos=(5, 540, 768), duration=24.0)
    hook_line = [l for l in ass.splitlines() if ",Hook," in l and l.startswith("Dialogue")][0]
    assert "\\an5\\pos(540,768)" in hook_line and hook_line.endswith("POV: he trusted the getaway driver")
    assert "0:00:24.00" in hook_line and "😂" not in ass
    no_event = captions.build_ass([], hook="x", duration=0)
    assert "Style: Hook," in no_event and ",Hook," not in no_event  # style defined, no event without a duration
    assert captions.hook_font_size("short") > captions.hook_font_size("a" * 50)


def test_telegram_caption_shows_ai_score_rank_and_texts(tmp_path):
    d = dbm.Database(tmp_path / "t.db")
    cid = d.add_clip(job_id=d.add_job("u"), idx=2, total=12, start=0, end=24, title="Stealth master",
                     llm_score=8.4, rank=1, overlay_text="He did NOT see this coming",
                     caption="Speed tries stealth in GTA 6.", layout="facecam", judge_model="m")
    text = messages.clip_caption(d.get_clip(cid))
    assert "🤖 AI 8.4/10 · #1 of 12" in text
    assert "🔝 On video: He did NOT see this coming" in text and "📝 Speed tries stealth in GTA 6." in text


def test_story_length_by_default(tmp_path, monkeypatch):
    from clipfarm.config import load_config

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("CLIP_MIN_SECONDS", raising=False)
    monkeypatch.delenv("CLIP_MAX_SECONDS", raising=False)
    cfg = load_config(env_file=str(tmp_path / "none.env"))
    assert (cfg.clip_min_seconds, cfg.clip_max_seconds, cfg.max_cutscenes) == (15, 60, 2)
