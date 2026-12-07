"""Campaigns per link: tags on the posts, the submit prompt, ✅ Submitted, the reminder."""

from types import SimpleNamespace

import pytest

from clipfarm import bot, campaigns
from clipfarm import db as dbm
from tests.test_group import FRIEND, GROUP, _cfg as _bot_cfg, _ctx, _message, run
from tests.test_longform import _worker
from tests.test_posting import FakePublisher, _poster

CORE = "https://contentrewards.com/c/campaigns/229a8097"


# --- parsing ----------------------------------------------------------------------------------------

def test_link_options():
    assert campaigns.link_options(" 1:00:00-3:00:00 campaign:Core #Lacy #lacy") == ("core", ["#lacy"])
    assert campaigns.link_options(" #fortnite") == (None, ["#fortnite"])
    assert campaigns.link_options("") == (None, [])
    assert campaigns.merge_tags("#fortnite", "#lacy #Fortnite") == "#fortnite #lacy"


def test_parse_add():
    assert campaigns.parse_add(["core", CORE, "#Fortnite", "deadline:45"]) == ("core", CORE, "#fortnite", 45)
    assert campaigns.parse_add(["foltyn", CORE]) == ("foltyn", CORE, "", 30)
    for bad in ([], ["Bad Name!", CORE], ["core", "#fortnite"], ["core", CORE, "deadline:0"]):
        with pytest.raises(ValueError):
            campaigns.parse_add(bad)


def test_title_with_tags_never_cuts_the_tags():
    assert campaigns.title_with_tags("Nick wins", ["#fortnite", "#lacy"]) == "Nick wins #fortnite #lacy"
    assert campaigns.title_with_tags("Nick wins #fortnite", ["#fortnite"]) == "Nick wins #fortnite"
    long = campaigns.title_with_tags("x" * 120, ["#fortnite", "#stableronaldo"])
    assert len(long) <= 100 and long.endswith("… #fortnite #stableronaldo")


# --- database ---------------------------------------------------------------------------------------

def test_campaign_store_and_submit_marks(tmp_path):
    d = dbm.Database(tmp_path / "t.db")
    d.set_campaign("core", CORE, "#fortnite", 30)
    d.set_campaign("core", CORE, "#fortnite #chapter8", 20)  # update, not a second row
    assert [(r["name"], r["tags"], r["deadline_min"]) for r in d.list_campaigns()] == [("core", "#fortnite #chapter8", 20)]
    assert d.delete_campaign("core") and not d.delete_campaign("core")


# --- the bot -----------------------------------------------------------------------------------------

def test_link_with_campaign_gets_its_tags(tmp_path):
    ctx = _ctx(tmp_path, _bot_cfg(telegram_chat_id=GROUP))
    db = ctx.bot_data["db"]
    db.set_campaign("core", CORE, "#fortnite", 30)
    update, replies = _message(FRIEND, GROUP, "https://www.twitch.tv/videos/2951372661 0:00:00-3:00:00 campaign:core #Lacy",
                               "supergroup")
    run(bot.on_text(update, ctx))
    job = db.get_job(1)
    assert (job["campaign"], job["post_tags"], job["range_end"]) == ("core", "#fortnite #lacy", 3 * 3600)
    assert "🎯 campaign core · #fortnite #lacy" in replies[0]


def test_unknown_campaign_is_not_queued(tmp_path):
    ctx = _ctx(tmp_path, _bot_cfg(telegram_chat_id=GROUP))
    update, replies = _message(FRIEND, GROUP, "https://www.twitch.tv/videos/1 campaign:cor #lacy", "supergroup")
    run(bot.on_text(update, ctx))
    assert ctx.bot_data["db"].get_job(1) is None and "No campaign called 'cor'" in replies[0]


def _cmd(tmp_path, args, ctx=None):
    ctx = ctx or _ctx(tmp_path, _bot_cfg())
    ctx.args = args
    update, replies = _message(FRIEND, 1, "/campaign", "private")
    run(bot.cmd_campaign(update, ctx))
    return ctx, replies


def test_campaign_command(tmp_path):
    ctx, replies = _cmd(tmp_path, ["add", "core", CORE, "#fortnite", "deadline:30"])
    assert "Added campaign core: #fortnite" in replies[0] and "campaign:core" in replies[0]
    _, replies = _cmd(tmp_path, [], ctx)
    assert "core: #fortnite · submit within 30 min" in replies[0] and CORE in replies[0]
    _, replies = _cmd(tmp_path, ["add", "Bad!"], ctx)
    assert replies[0].startswith("⚠️")
    _, replies = _cmd(tmp_path, ["remove", "core"], ctx)
    assert "Removed campaign core" in replies[0] and ctx.bot_data["db"].list_campaigns() == []


def test_submitted_button(tmp_path):
    ctx = _ctx(tmp_path, _bot_cfg())
    db = ctx.bot_data["db"]
    job = db.add_job("u", chat_id=1, campaign="core")
    cid = db.add_clip(job_id=job, idx=1, total=1, start=0, end=30, title="t")
    db.schedule_post(cid, "youtube", 100)
    post = db.posts_for_clip(cid)[0]
    answers, edits = [], []

    async def answer(text=None, **kw):
        answers.append(text)

    async def edit_message_text(text, **kw):
        edits.append(text)

    q = SimpleNamespace(data=f"sub:{post['id']}", from_user=SimpleNamespace(id=FRIEND, first_name="Friend", username=None),
                        message=SimpleNamespace(chat=SimpleNamespace(id=1), text="📤 Posted to YouTube: L"),
                        answer=answer, edit_message_text=edit_message_text)
    run(bot.on_button(SimpleNamespace(callback_query=q), ctx))
    assert answers == ["Marked as submitted 👍"] and edits == ["📤 Posted to YouTube: L\n✅ Submitted (Friend)"]
    assert db.get_post(post["id"])["submitted_by"] == "Friend"
    run(bot.on_button(SimpleNamespace(callback_query=q), ctx))
    assert answers[-1] == "Already marked as submitted by Friend."


# --- the worker passes the campaign on to the parts of a long stream ------------------------------------

def test_parts_keep_the_campaign(tmp_path, monkeypatch):
    w, _ = _worker(tmp_path, monkeypatch, {"duration": 10 * 3600})
    job_id = w.db.add_job("https://www.twitch.tv/videos/9", chat_id=-100, campaign="core", post_tags="#fortnite #lacy")
    w.handle(w.db.claim_next_job())
    parts = [j for j in w.db.recent_jobs(10) if j["id"] != job_id]
    assert parts and all(p["campaign"] == "core" and p["post_tags"] == "#fortnite #lacy" for p in parts)


# --- the poster -----------------------------------------------------------------------------------------

def _campaign_poster(tmp_path, link_tags="#fortnite #lacy", campaign="core"):
    pub = FakePublisher()
    p, d, cid, tg, _, t = _poster(tmp_path, pub, clip_fields={"hashtags": "lacy fortnite clutch"})
    d.set_campaign("core", CORE, "#fortnite", 30)
    d.update_job(d.get_clip(cid)["job_id"], campaign=campaign, post_tags=link_tags)
    return p, d, cid, tg, pub, t


def test_campaign_tags_go_on_the_post_once(tmp_path):
    p, d, cid, tg, pub, _ = _campaign_poster(tmp_path, link_tags="#fortnite #lacy #chapter8")
    p.tick()
    item = pub.items[0]
    assert item.title == "Speed falls off #fortnite #lacy #chapter8"
    # the clip already had #lacy and #fortnite among its hashtags: only #chapter8 is added to the caption
    assert item.text == "Speed falls off\n\n#lacy #fortnite #clutch\n\n#chapter8"
    assert item.hashtags == ["lacy", "fortnite", "clutch", "chapter8"]


def test_posted_message_has_submit_prompt_and_button(tmp_path):
    p, d, cid, tg, _, _ = _campaign_poster(tmp_path)
    sent = []
    tg.send_message = lambda chat, text, keyboard=None, reply_to=None: sent.append((text, keyboard)) or 1
    p.tick()
    text, keyboard = sent[0]
    post = d.posts_for_clip(cid)[0]
    assert "🎯 Submit to campaign core by 04:33 (30 min) → " + CORE in text  # posted at 200 s = 04:03 Yerevan
    assert keyboard == {"inline_keyboard": [[{"text": "✅ Submitted", "callback_data": f"sub:{post['id']}"}]]}


def test_reminder_once_before_the_deadline_unless_submitted(tmp_path):
    p, d, cid, tg, _, t = _campaign_poster(tmp_path)
    sent = []
    tg.send_message = lambda chat, text, keyboard=None, reply_to=None: sent.append(text) or 1
    p.tick()  # posts at t=200
    t["now"] = 200 + 19 * 60
    p.tick()
    assert len(sent) == 1  # too early
    t["now"] = 200 + 21 * 60
    p.tick()
    p.tick()
    assert len(sent) == 2 and sent[1].startswith("⏰ 9 min left to submit the Instagram post to campaign core")
    # a second post that was marked as submitted gets no reminder, nor does one past its deadline
    post = d.posts_for_clip(cid)[0]
    d.update_post(post["id"], reminded_at=None)
    d.mark_submitted(post["id"], "Anna")
    assert d.posts_to_remind(t["now"]) == []
    d.update_post(post["id"], submitted_at=None)
    assert d.posts_to_remind(200 + 31 * 60) == []


def test_clip_without_campaign_is_unchanged(tmp_path):
    p, d, cid, tg, pub, _ = _campaign_poster(tmp_path, link_tags="", campaign="")
    p.tick()
    assert pub.items[0].title == "Speed falls off" and "🎯" not in tg.sent[0][1]
