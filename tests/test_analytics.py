"""Reading post stats back (YouTube / Instagram, mocked) and the /views report."""

import json
from types import SimpleNamespace

import httpx

from clipfarm import analytics
from clipfarm import db as dbm
from clipfarm.poster import Poster
from clipfarm.publish import PublishError
from clipfarm.publish import youtube as yt
from clipfarm.publish.instagram import Instagram
from tests.test_posting import _cfg

DAY = 86400
NOW = 1_800_000_000.0


def _db_with_posts(tmp_path, posts):
    """posts: [(platform, external_id, posted_ago_seconds, clip_fields)]"""
    d = dbm.Database(tmp_path / "t.db")
    job = d.add_job("u", chat_id=5)
    d.update_job(job, uploader="Foltyn")
    ids = []
    for i, (platform, ext, ago, clip) in enumerate(posts):
        fields = dict(job_id=job, idx=i + 1, total=len(posts), start=0, end=30, title=f"Clip {i}",
                      status=dbm.POSTED, layout="facecam") | clip
        cid = d.add_clip(**fields)
        d.schedule_post(cid, platform, NOW - ago)
        post = d.posts_for_clip(cid)[0]
        d.update_post(post["id"], status=dbm.POST_POSTED, external_id=ext, posted_at=NOW - ago)
        ids.append(post["id"])
    return d, ids


# --- which posts are due ------------------------------------------------------------------------------

def test_due_posts_first_unread_then_by_age(tmp_path):
    d, (young, old, ancient) = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {}), ("youtube", "v2", 10 * DAY, {}),
                                                        ("youtube", "v3", 60 * DAY, {})])
    assert {r["id"] for r in d.posts_needing_stats("youtube", NOW)} == {young, old, ancient}  # never read
    for pid in (young, old, ancient):
        d.save_post_stats(pid, NOW - 7 * 3600, views=10)
    # 7 h ago: the young post (every 6 h) is due, the 10-day one (daily) isn't, the 60-day one never again
    assert [r["id"] for r in d.posts_needing_stats("youtube", NOW)] == [young]
    assert {r["id"] for r in d.posts_needing_stats("youtube", NOW, force=True)} == {young, old}
    assert d.posts_needing_stats("instagram", NOW) == []


def test_missing_numbers_keep_their_old_value(tmp_path):
    d, (pid,) = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {})])
    d.save_post_stats(pid, NOW - 100, views=50, avg_view_pct=71.5)
    d.save_post_stats(pid, NOW, views=80)
    row = d.stats_rows(0)[0]
    assert (row["views"], row["avg_view_pct"], row["fetched_at"]) == (80, 71.5, NOW)


# --- YouTube ----------------------------------------------------------------------------------------

class Google:
    def __init__(self, analytics_error=None):
        self.analytics_error = analytics_error
        self.analytics_params = None

    def __call__(self, req: httpx.Request):
        if str(req.url).startswith(yt.TOKEN_URL):
            return httpx.Response(200, json={"access_token": "A1", "expires_in": 3599})
        if req.url.path == "/youtube/v3/videos":
            assert req.url.params["part"] == "statistics"
            items = [{"id": v, "statistics": {"viewCount": "1200", "likeCount": "30", "commentCount": "4"}}
                     for v in req.url.params["id"].split(",") if v != "gone"]
            return httpx.Response(200, json={"items": items})
        if req.url.host == "youtubeanalytics.googleapis.com":
            if self.analytics_error:
                return httpx.Response(403, json={"error": {"message": self.analytics_error[1],
                                                           "errors": [{"reason": self.analytics_error[0]}]}})
            self.analytics_params = dict(req.url.params)
            return httpx.Response(200, json={
                "columnHeaders": [{"name": n} for n in ("video", "views", "averageViewDuration",
                                                        "averageViewPercentage", "subscribersGained", "shares")],
                "rows": [["v1", 1100, 21, 74.2, 3, 5]]})
        return httpx.Response(404, json={"error": {"message": "unknown"}})


def _yt(tmp_path, google, scope=yt.SCOPES):
    cfg = _cfg(tmp_path)
    cfg.youtube_client_path.write_text(json.dumps({"installed": {"client_id": "cid", "client_secret": "sec"}}))
    cfg.youtube_token_path.write_text(json.dumps({"refresh_token": "R1", "scope": scope}))
    return yt.YouTube(cfg, http=httpx.Client(transport=httpx.MockTransport(google)), clock=lambda: NOW)


def test_youtube_stats_with_watch_time(tmp_path):
    g = Google()
    stats, note = _yt(tmp_path, g).fetch_stats(["v1", "gone"])
    assert note == ""
    assert stats["v1"] == {"views": 1200, "likes": 30, "comments": 4, "avg_watch_s": 21.0, "avg_view_pct": 74.2,
                           "subs_gained": 3, "shares": 5}
    assert stats["gone"] == {}  # deleted: answered, nothing to store
    assert g.analytics_params["filters"] == "video==v1,gone" and g.analytics_params["ids"] == "channel==MINE"


def test_youtube_old_login_gets_views_and_a_note(tmp_path):
    old_scope = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
    g = Google()
    stats, note = _yt(tmp_path, g, scope=old_scope).fetch_stats(["v1"])
    assert stats["v1"]["views"] == 1200 and "avg_view_pct" not in stats["v1"]
    assert "youtube-login" in note and g.analytics_params is None


def test_youtube_analytics_api_turned_off(tmp_path):
    g = Google(analytics_error=("accessNotConfigured", "YouTube Analytics API has not been used in project 1"))
    stats, note = _yt(tmp_path, g).fetch_stats(["v1"])
    assert stats["v1"]["views"] == 1200 and "YouTube Analytics API" in note


# --- Instagram --------------------------------------------------------------------------------------

class Graph:
    def __init__(self, known_metrics=("views",), insights_allowed=True):
        self.known = known_metrics
        self.allowed = insights_allowed
        self.calls = []

    def __call__(self, req: httpx.Request):
        path, params = req.url.path, req.url.params
        self.calls.append(path)
        if path.endswith("/insights"):
            if not self.allowed:
                return httpx.Response(400, json={"error": {"message": "Application does not have permission", "code": 10}})
            if "m_gone" in path:
                return httpx.Response(400, json={"error": {"message": "Unsupported get request", "code": 100}})
            metrics = params["metric"].split(",")
            if metrics[0] not in self.known:
                return httpx.Response(400, json={"error": {"message": f"(#100) metric[0] must be one of ...", "code": 100}})
            data = [{"name": metrics[0], "values": [{"value": 5000}]}, {"name": "reach", "values": [{"value": 4100}]},
                    {"name": "likes", "values": [{"value": 250}]}, {"name": "shares", "total_value": {"value": 12}},
                    {"name": "saved", "values": [{"value": 9}]}, {"name": "ig_reels_avg_watch_time",
                                                                   "values": [{"value": 8400}]}]
            return httpx.Response(200, json={"data": data})
        if params.get("fields") == "like_count,comments_count":
            return httpx.Response(200, json={"like_count": 33, "comments_count": 2, "id": path.strip("/")})
        return httpx.Response(404, json={"error": {"message": "unknown " + path, "code": 803}})


def _ig(tmp_path, graph):
    cfg = _cfg(tmp_path)
    return Instagram(cfg, dbm.Database(cfg.db_path), http=httpx.Client(transport=httpx.MockTransport(graph)))


def test_instagram_insights(tmp_path):
    stats, note = _ig(tmp_path, Graph()).fetch_stats(["m1", "m_gone"])
    assert note == ""
    assert stats["m1"] == {"views": 5000, "reach": 4100, "likes": 250, "comments": None, "shares": 12, "saves": 9,
                           "avg_watch_s": 8.4}
    assert stats["m_gone"] == {}


def test_instagram_older_api_falls_back_to_plays_and_remembers(tmp_path):
    g = Graph(known_metrics=("plays",))
    ig = _ig(tmp_path, g)
    stats, _ = ig.fetch_stats(["m1", "m2"])
    assert stats["m1"]["views"] == 5000 and stats["m2"]["views"] == 5000
    assert len([c for c in g.calls if c.endswith("/insights")]) == 3  # m1 twice, m2 straight with "plays"


def test_instagram_without_insights_permission_reads_likes(tmp_path):
    g = Graph(insights_allowed=False)
    stats, note = _ig(tmp_path, g).fetch_stats(["m1", "m2"])
    assert stats == {"m1": {"likes": 33, "comments": 2}, "m2": {"likes": 33, "comments": 2}}
    assert "instagram_business_manage_insights" in note
    assert len([c for c in g.calls if c.endswith("/insights")]) == 1  # not asked again for m2


# --- collecting and the poster -------------------------------------------------------------------------

class FakeStats:
    def __init__(self, stats=None, note="", error=None):
        self.stats, self.note, self.error, self.asked = stats or {}, note, error, []

    def maybe_refresh(self):
        return False

    def fetch_stats(self, ids):
        self.asked.append(ids)
        if self.error:
            raise self.error
        return {i: self.stats.get(i, {}) for i in ids}, self.note


def test_collect_stores_numbers_and_notes(tmp_path):
    d, (p1, p2) = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {}), ("instagram", "m1", 3600, {})])
    pubs = {"youtube": FakeStats({"v1": {"views": 900}}, note="needs login"),
            "instagram": SimpleNamespace(), "tiktok": None}  # no fetch_stats / not connected: skipped
    got = analytics.collect(d, pubs.get, ["youtube", "instagram", "tiktok"], clock=lambda: NOW)
    assert got == {"youtube": 1}
    assert d.stats_rows(0)[0]["views"] == 900 and d.kv_get("stats_note_youtube") == "needs login"
    # read again within 6 h: nothing due
    assert analytics.collect(d, pubs.get, ["youtube"], clock=lambda: NOW + 3600) == {}


def test_collect_survives_errors(tmp_path):
    d, _ = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {})])
    pub = FakeStats(error=PublishError("network", transient=True))
    assert analytics.collect(d, {"youtube": pub}.get, ["youtube"], clock=lambda: NOW) == {}
    assert d.posts_needing_stats("youtube", NOW)  # still due: tried again next round
    boom = FakeStats(error=ValueError("bug"))
    assert analytics.collect(d, {"youtube": boom}.get, ["youtube"], clock=lambda: NOW) == {}


def test_poster_reads_stats_every_few_hours(tmp_path):
    cfg = _cfg(tmp_path)
    d, _ = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {})])
    pub = FakeStats({"v1": {"views": 10}})
    t = {"now": NOW}
    poster = Poster(cfg=cfg, db=d, tg=False, publishers={"youtube": pub}, clock=lambda: t["now"])
    poster.tick()
    t["now"] += 3600
    poster.tick()  # within STATS_EVERY_HOURS (2): not again
    assert len(pub.asked) == 1
    t["now"] += 7 * 3600
    poster.tick()
    assert len(pub.asked) == 2


# --- report ------------------------------------------------------------------------------------------

def _report_db(tmp_path):
    posts = []
    for i in range(10):
        layout = "facecam" if i % 2 else "blur"
        posts.append(("youtube", f"v{i}", DAY + i * 3600, {"layout": layout, "overlay_text": f"POV hook {i}",
                                                         "end": 20 + i * 4, "text_choice": i % 3}))
    d, ids = _db_with_posts(tmp_path, posts)
    for i, pid in enumerate(ids):
        d.save_post_stats(pid, NOW, views=1000 * (i + 1), avg_view_pct=60 + i)
    return d


def test_report_shows_totals_best_weakest_and_patterns(tmp_path):
    d = _report_db(tmp_path)
    text = analytics.report(d.stats_rows(0), 7, "Asia/Yerevan", {"instagram": "needs insights", "youtube": ""})
    assert "10 clips posted" in text and "YT: 55k views" in text and "watched 64% on average" in text
    best = text.split("🏆 Best\n")[1].split("\n")[0]
    assert best.startswith("1. 10k YT 69% | POV hook 9 (Foltyn, facecam, 56s)")
    assert "🥶 Weakest" in text and "Layout: facecam" in text and "Length:" in text and "Text option:" in text
    assert "⚠️ needs insights" in text and "Streamer:" not in text  # one streamer only: no breakdown


def test_report_and_csv_with_no_numbers_yet(tmp_path):
    d, _ = _db_with_posts(tmp_path, [("youtube", "v1", 3600, {}), ("instagram", "m1", 3600, {})])
    text = analytics.report(d.stats_rows(0), 7, "Asia/Yerevan")
    assert "YT: 1 posts, no view numbers yet" in text and "2 clip(s) have no view numbers yet" in text
    assert analytics.report([], 7, "Asia/Yerevan") == "No posts in the last 7 days yet."


def test_csv_has_one_row_per_clip_with_platform_columns(tmp_path):
    d = _report_db(tmp_path)
    lines = analytics.to_csv(d.stats_rows(0), "Asia/Yerevan").splitlines()
    head = lines[0].split(",")
    assert len(lines) == 11 and "yt_views" in head and "yt_avg_view_pct" in head and "ig_views" not in head
    first = dict(zip(head, lines[1].split(",")))
    assert first["streamer"] == "Foltyn" and first["text_option"] == "1" and first["yt_views"] in ("10000", "1000")
