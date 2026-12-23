"""Keyless crowd sentiment: lexicon, parsers, fetch discipline, both tools.

Offline: every HTTP call goes through a fake that serves small payloads cut
down from what StockTwits, Reddit and the RSS feeds really return.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.message import Message
from email.utils import format_datetime

import pytest

from tradingview_mcp.core.services import social_sentiment_service as svc

NOW = 1_766_500_000.0  # a fixed clock; every timestamp below is relative to it


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    for store in (svc._cache, svc._absent, svc._backoff, svc._history):
        store.clear()
    monkeypatch.setattr(svc, "_fear_greed_reading",
                        lambda: ({"value": 50, "label": "Neutral"}, None))
    yield
    for store in (svc._cache, svc._absent, svc._backoff, svc._history):
        store.clear()


# ── Payload builders ──────────────────────────────────────────────────────────

def _rfc822(minutes_ago: float) -> str:
    return format_datetime(datetime.fromtimestamp(NOW - minutes_ago * 60, timezone.utc))


def _iso(minutes_ago: float) -> str:
    return datetime.fromtimestamp(NOW - minutes_ago * 60, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def rss(items) -> bytes:
    """items: (title, minutes_ago) or (title, minutes_ago, publisher)."""
    rows = []
    for it in items:
        title, ago = it[0], it[1]
        source = f"<source url=\"https://x.example\">{it[2]}</source>" if len(it) > 2 else ""
        shown = f"{title} - {it[2]}" if len(it) > 2 else title
        rows.append(f"<item><title><![CDATA[{shown}]]></title>"
                    f"<pubDate>{_rfc822(ago)}</pubDate>"
                    f"<category>Markets</category>{source}</item>")
    return ("<?xml version=\"1.0\" encoding=\"UTF-8\"?><rss version=\"2.0\"><channel>"
            "<title>feed</title>" + "".join(rows) + "</channel></rss>").encode("utf-8")


def atom(items) -> bytes:
    rows = "".join(
        f"<entry><title>{t}</title><published>{_iso(ago)}</published></entry>"
        for t, ago in items)
    return ("<?xml version=\"1.0\" encoding=\"utf-8\"?>"
            "<feed xmlns=\"http://www.w3.org/2005/Atom\"><title>f</title>"
            + rows + "</feed>").encode("utf-8")


def stocktwits(labels, span_min=20.0, body="just a message") -> bytes:
    n = len(labels)
    msgs = []
    for i, lab in enumerate(labels):
        ago = span_min * i / max(n - 1, 1)
        msgs.append({
            "id": i, "body": f"{body} {i}", "created_at": _iso(ago),
            "user": {"username": f"trader{i}"},
            "entities": {"sentiment": {"basic": lab} if lab else None},
        })
    return json.dumps({"symbol": {"symbol": "BTC.X"}, "messages": msgs,
                       "response": {"status": 200}}).encode("utf-8")


def reddit(posts) -> bytes:
    """posts: (title, minutes_ago, score, comments[, flags])."""
    children = []
    for p in posts:
        flags = p[4] if len(p) > 4 else {}
        children.append({"kind": "t3", "data": {
            "title": p[0], "created_utc": NOW - p[1] * 60, "score": p[2],
            "num_comments": p[3], "subreddit": "x", "author": "someone",
            "selftext": "full body text never shown",
            "stickied": flags.get("stickied", False),
            "over_18": flags.get("over_18", False),
        }})
    return json.dumps({"kind": "Listing", "data": {"children": children}}).encode("utf-8")


def http_error(code, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("https://x.example", code, "err", headers, None)


class FakeHTTP:
    """Serves the first route whose fragment is in the URL; records calls."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                if isinstance(payload, BaseException):
                    raise payload
                return payload
        raise AssertionError(f"unexpected url {url}")

    def count(self, fragment):
        return sum(1 for u in self.calls if fragment in u)


def _install(monkeypatch, routes):
    fake = FakeHTTP(routes)
    monkeypatch.setattr(svc, "_http_get", fake)
    return fake


CURATED = {
    "coindesk.com": rss([
        ("Bitcoin surges to record high as ETF inflows climb", 30),
        ("Ether slips as traders book profits", 90),
        ("Regulators publish stablecoin guidance", 200),
        ("Bitcoin miners report steady output", 1600),
        ("Solana outage halts block production", 1700),
    ] + [(f"Old market wrap {i}", 1500 + i * 30) for i in range(10)]),
    "cointelegraph.com": rss([
        ("Bitcoin surges to a record high as ETF inflows climb", 35),
        ("XRP falls 19% in a month as sellers keep the upper hand", 120),
    ]),
    "decrypt.co": rss([("Morning Minute: Bitcoin rally extends", 60)]),
    "theblock.co": rss([("Exchange hacked, $13M stolen from hot wallet", 45)]),
}


# ── Lexicon ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,sign", [
    ("Bitcoin surges to record high as ETF inflows climb", 1),
    ("XRP falls 19% as sellers dump", -1),
    ("Exchange hacked, funds stolen", -1),
    ("\U0001F680\U0001F680 to the moon", 1),
    ("\U0001F4C9 rekt again", -1),
    ("All-time high incoming", 1),
    ("Massive sell-off hits alts", -1),
    ("Bitcoin is not crashing", 1),
    ("No rally in sight", -1),
    ("Bitcoin fails to rally", -1),
    ("Solana slips below $60", -1),
])
def test_lexicon_reads_the_obvious_cases(text, sign):
    score = svc.score_text(text)
    assert score * sign > 0.2, (text, score)
    assert -1.0 <= score <= 1.0


def test_neutral_and_empty_text_score_zero():
    assert svc.score_text("") == 0.0
    assert svc.score_text("Ethereum Foundation publishes a research note") == 0.0


def test_a_phrase_is_scored_as_one_unit_not_its_words():
    # "sell" alone is mildly bearish; "sell-off" is the stronger phrase.
    assert svc.score_text("a sell-off") < svc.score_text("a sell")


def test_a_question_counts_less_than_a_statement():
    assert abs(svc.score_text("Is bitcoin about to crash?")) < abs(
        svc.score_text("Bitcoin is about to crash"))


def test_words_after_but_outweigh_words_before():
    assert svc.score_text("Bitcoin dips but bulls buy the dip") > 0
    assert svc.score_text("Bitcoin rallies but bears dump it") < 0


def test_emphasis_in_capitals_counts_more_unless_all_text_is_capitals():
    assert svc.score_text("SOL CRASHING hard") < svc.score_text("SOL crashing hard")
    assert svc.score_text("SOL CRASHING HARD") == svc.score_text("sol crashing hard")


@pytest.mark.parametrize("text", [
    "Bitcoin pares gains after Fed decision",
    "Bitcoin pares early gains",
    "Ether gives up gains as the dollar firms",
    "Bitcoin erases weekly gains",
    "Solana trims gains",
    "Traders sell the rally",
    "Desks sell the rallies in altcoins",
    "Crypto winter is back for altcoins",
])
def test_giving_back_gains_and_selling_rallies_read_bearish(text):
    # "gains" and "rally" alone are bullish; these phrases are not.
    assert svc.score_text(text) <= -0.2, (text, svc.score_text(text))


@pytest.mark.parametrize("text", [
    "Bitcoin sentiment climbs out of extreme fear",
    "Market mood moves out of fear",
    "Crypto sentiment exits extreme fear",
])
def test_leaving_fear_reads_mildly_bullish(text):
    score = svc.score_text(text)
    assert 0 < score < 0.5, (text, score)


@pytest.mark.parametrize("text", [
    "Investors flee crypto out of fear",
    "Whales stay on the sidelines out of fear",
    "Holders sell out of fear",
])
def test_out_of_fear_as_a_cause_is_not_bullish(text):
    # "out of fear" without a verb of movement is a reason, not a recovery.
    assert svc.score_text(text) < 0.2, (text, svc.score_text(text))


@pytest.mark.parametrize("sym,title", [
    ("SUI", "Sui price jumps 12% as TVL hits record"),
    ("OP", "Optimism upgrade goes live on mainnet"),
    ("ATOM", "Cosmos hub vote passes"),
])
def test_a_coin_named_by_its_name_counts_as_a_mention(sym, title):
    assert svc._mentions({"title": title, "cats": []}, svc._mention_re(sym))


@pytest.mark.parametrize("sym,title", [
    ("OP", "Market optimism returns to stocks"),
    ("ATOM", "Physicists map the cosmos"),
])
def test_a_common_word_in_lower_case_is_not_a_mention(sym, title):
    assert not svc._mentions({"title": title, "cats": []}, svc._mention_re(sym))


@pytest.mark.parametrize("text", [
    "Bitcoin, the No. 1 cryptocurrency, rallies",
    "The No 2 token surges",
])
def test_no_before_a_number_is_a_rank_not_a_negator(text):
    assert svc.score_text(text) >= 0.2, (text, svc.score_text(text))


# ── Symbols and mentions ──────────────────────────────────────────────────────

@pytest.mark.parametrize("typed,base", [
    ("btc", "BTC"), ("BTCUSDT", "BTC"), ("BINANCE:BTCUSDT.P", "BTC"),
    ("BTC-USD", "BTC"), ("eth/usdt", "ETH"), ("sol_usdc", "SOL"), ("USDT", "USDT"),
])
def test_base_asset(typed, base):
    assert svc.base_asset(typed) == base


def test_tickers_match_in_capitals_only_and_names_in_any_case():
    p = svc._mention_re("SOL")
    assert p.search("Solana ETF filings") and p.search("SOL breaks out")
    assert p.search("$sol pumps")
    assert not p.search("el sol brilla")


# ── Parsers ───────────────────────────────────────────────────────────────────

def test_rss_parser_strips_the_google_news_publisher_suffix():
    items = svc.parse_feed(rss([("Bitcoin rallies", 10, "Reuters")]))
    assert items[0]["title"] == "Bitcoin rallies"
    assert items[0]["publisher"] == "Reuters"
    assert items[0]["ts"] == pytest.approx(NOW - 600)


def test_atom_feeds_parse_too():
    items = svc.parse_feed(atom([("Ether &amp; friends rally", 5)]))
    assert items[0]["title"] == "Ether & friends rally"
    assert items[0]["ts"] == pytest.approx(NOW - 300)


def test_a_feed_declaring_entities_is_refused():
    evil = (b"<?xml version=\"1.0\"?><!DOCTYPE r [<!ENTITY a \"aaaa\">]>"
            b"<rss><channel><item><title>&a;</title></item></channel></rss>")
    with pytest.raises(ValueError):
        svc.parse_feed(evil)


def test_stocktwits_parser_keeps_only_the_authors_tag_and_time():
    rows = svc.parse_stocktwits(stocktwits(["Bullish", None, "Bearish"]))
    assert [r["label"] for r in rows] == ["Bullish", None, "Bearish"]
    assert all("user" not in r and "username" not in r for r in rows)


def test_reddit_parser_drops_adult_posts_and_carries_no_author():
    rows = svc.parse_reddit(reddit([("ok", 5, 10, 2), ("nsfw", 5, 10, 2, {"over_18": True})]))
    assert [r["title"] for r in rows] == ["ok"]
    assert "author" not in rows[0] and "selftext" not in rows[0]


# ── Fetch discipline: cache, backoff, stale copy ──────────────────────────────

URL = "https://cointelegraph.com/rss"


def test_a_fresh_answer_is_reused_without_a_second_request(monkeypatch):
    fake = _install(monkeypatch, {"cointelegraph": rss([("a", 1)])})
    assert svc._fetch(URL, "rss", svc.parse_feed, NOW).status == "ok"
    assert svc._fetch(URL, "rss", svc.parse_feed, NOW + 60).status == "ok"
    assert fake.count("cointelegraph") == 1


def test_a_429_backs_the_host_off_and_says_so(monkeypatch):
    fake = _install(monkeypatch, {"cointelegraph": http_error(429, retry_after=1200)})
    first = svc._fetch(URL, "rss", svc.parse_feed, NOW)
    assert first.status == "unavailable" and "429" in first.reason
    again = svc._fetch(URL, "rss", svc.parse_feed, NOW + 600)
    assert again.status == "unavailable" and "next try in" in again.reason
    assert fake.count("cointelegraph") == 1, "no request while backing off"
    svc._fetch(URL, "rss", svc.parse_feed, NOW + 1300)
    assert fake.count("cointelegraph") == 2, "Retry-After honoured, then retried"


def test_a_failure_serves_the_last_good_copy_marked_stale(monkeypatch):
    _install(monkeypatch, {"cointelegraph": rss([("a", 1)])})
    svc._fetch(URL, "rss", svc.parse_feed, NOW)
    _install(monkeypatch, {"cointelegraph": OSError("connection reset")})
    later = svc._fetch(URL, "rss", svc.parse_feed, NOW + 1000)
    assert later.status == "stale" and later.data and later.age_s == pytest.approx(1000)


def test_a_403_is_reported_as_refused_and_left_alone_for_an_hour(monkeypatch):
    fake = _install(monkeypatch, {"reddit.com": http_error(403)})
    url = svc._REDDIT.format(sub="Bitcoin", listing="hot", limit=50)
    got = svc._fetch(url, "reddit", svc.parse_reddit, NOW)
    assert got.status == "unavailable" and got.reason.startswith("refused")
    svc._fetch(url, "reddit", svc.parse_reddit, NOW + 3000)
    assert fake.count("reddit.com") == 1


def test_a_404_is_remembered_for_that_url_only(monkeypatch):
    fake = _install(monkeypatch, {"FOO.X": http_error(404), "BTC.X": stocktwits(["Bullish"])})
    foo = svc._STOCKTWITS.format(sym="FOO")
    assert svc._fetch(foo, "stocktwits", svc.parse_stocktwits, NOW).status == "unavailable"
    assert svc._fetch(foo, "stocktwits", svc.parse_stocktwits, NOW + 10).status == "unavailable"
    assert fake.count("FOO.X") == 1
    btc = svc._STOCKTWITS.format(sym="BTC")
    assert svc._fetch(btc, "stocktwits", svc.parse_stocktwits, NOW + 10).status == "ok"


def test_a_changed_page_shape_is_named_not_crashed_on(monkeypatch):
    _install(monkeypatch, {"reddit.com": b"<html>blocked</html>"})
    url = svc._REDDIT.format(sub="Bitcoin", listing="hot", limit=50)
    got = svc._fetch(url, "reddit", svc.parse_reddit, NOW)
    assert got.status == "unavailable" and got.reason == "unexpected response format"


def test_the_cache_is_bounded(monkeypatch):
    _install(monkeypatch, {"example": rss([("a", 1)])})
    for i in range(svc._CACHE_MAX + 20):
        svc._fetch(f"https://h{i}.example/rss", "rss", svc.parse_feed, NOW)
    assert len(svc._cache) == svc._CACHE_MAX


class GatedHTTP:
    """Holds every request until ``release`` is set, then answers ``answer``."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []
        self.release = threading.Event()

    def __call__(self, url):
        self.calls.append(url)
        self.release.wait(5)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def _race(fake, callers=4):
    """Start ``callers`` fetches of URL at once, let the first one in, then
    give the others time to arrive before the answer comes back."""
    with ThreadPoolExecutor(max_workers=callers) as pool:
        futures = [pool.submit(svc._fetch, URL, "rss", svc.parse_feed, NOW)
                   for _ in range(callers)]
        deadline = time.monotonic() + 5
        while not fake.calls and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.2)
        fake.release.set()
        return [f.result() for f in futures]


def test_concurrent_callers_of_one_url_share_a_single_request(monkeypatch):
    fake = GatedHTTP(rss([("Bitcoin rallies", 1)]))
    monkeypatch.setattr(svc, "_http_get", fake)
    results = _race(fake)
    assert len(fake.calls) == 1, "one request, the other callers reuse its answer"
    assert all(r.status == "ok" and r.data for r in results)
    assert svc._inflight == {}, "the per-URL locks go once nobody waits on them"


def test_concurrent_callers_share_a_failure_instead_of_knocking_again(monkeypatch):
    fake = GatedHTTP(http_error(429))
    monkeypatch.setattr(svc, "_http_get", fake)
    results = _race(fake)
    assert len(fake.calls) == 1, "a 429 is not followed by more requests"
    assert all(r.status == "unavailable" and "429" in r.reason for r in results)
    assert sum("next try in" in r.reason for r in results) == len(results) - 1
    assert svc._inflight == {}


def test_two_sentiment_calls_at_once_ask_google_news_once(monkeypatch):
    fake = _install(monkeypatch, _routes(["Bullish"] * 9 + ["Bearish"] * 3))
    served = svc._http_get

    def slow_google(url):
        if "news.google.com" in url:
            time.sleep(0.3)
        return served(url)

    monkeypatch.setattr(svc, "_http_get", slow_google)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(lambda _i: svc.social_sentiment("BTC", now=NOW), range(2)))
    assert fake.count("news.google.com") == 1
    assert [o["sources"]["google_news"]["status"] for o in outs] == ["ok", "ok"]
    assert outs[0]["sources"]["google_news"] == outs[1]["sources"]["google_news"]


# ── crypto_headlines ──────────────────────────────────────────────────────────

def test_headlines_are_deduplicated_scored_and_tallied(monkeypatch):
    _install(monkeypatch, CURATED)
    out = svc.crypto_headlines(None, hours=24, limit=3, now=NOW)
    titles = [h["title"] for h in out["headlines"]]
    assert len(titles) == 3
    assert out["duplicates_merged"] == 1
    merged = next(h for h in out["headlines"] if "record high" in h["title"])
    assert merged["source"] == "CoinDesk" and merged["also_in"] == ["Cointelegraph"]
    assert merged["score"] > 0.2
    tally = out["tally"]
    # Seven headlines in the window, one of them the same story twice.
    assert tally["headlines"] == 6, "the tally counts every match, not just the shown"
    assert tally["bullish"] + tally["bearish"] + tally["neutral"] == 6
    assert out["unavailable_sources"] == [] and out["as_of"].startswith("2025-12-")
    assert "lexicon" in out["note"] and "Twitter" in out["note"]


def test_a_coin_filter_keeps_its_headlines_and_adds_google_news(monkeypatch):
    routes = dict(CURATED)
    routes["news.google.com"] = rss([("Bitcoin ETF flows turn positive", 50, "Reuters"),
                                     ("Bitcoin surges to record high as ETF inflows climb",
                                      40, "Yahoo")])
    fake = _install(monkeypatch, routes)
    out = svc.crypto_headlines("btc", hours=24, limit=10, now=NOW)
    titles = [h["title"] for h in out["headlines"]]
    assert all("itcoin" in t for t in titles)
    assert "Bitcoin ETF flows turn positive" in titles
    assert any(h["source"] == "Reuters" for h in out["headlines"])
    record = next(h for h in out["headlines"] if "record high" in h["title"])
    assert record["source"] == "CoinDesk", "a curated feed keeps its name over Google News"
    assert "Yahoo" in record["also_in"]
    assert "bitcoin+when%3A2d" in next(u for u in fake.calls if "google" in u)


def test_google_news_headlines_must_name_the_coin_too(monkeypatch):
    routes = dict(CURATED)
    routes["news.google.com"] = rss([("Bitcoin ETF flows turn positive", 50, "Reuters"),
                                     ("Gold hits a record as the dollar slides", 20, "AP")])
    _install(monkeypatch, routes)
    out = svc.crypto_headlines("btc", hours=24, limit=30, now=NOW)
    titles = [h["title"] for h in out["headlines"]]
    assert "Bitcoin ETF flows turn positive" in titles
    assert not any("Gold" in t for t in titles), "a search hit is not a mention"
    assert out["tally"]["headlines"] == len(titles)


def test_the_window_drops_older_headlines_and_flags_short_coverage(monkeypatch):
    _install(monkeypatch, CURATED)
    out = svc.crypto_headlines(None, hours=1, limit=30, now=NOW)
    assert all(h["age_h"] <= 1 for h in out["headlines"])
    wide = svc.crypto_headlines(None, hours=168, limit=30, now=NOW)
    assert "coverage_note" in wide


def test_one_feed_down_is_listed_and_the_rest_still_answer(monkeypatch):
    routes = dict(CURATED)
    routes["decrypt.co"] = http_error(503)
    _install(monkeypatch, routes)
    out = svc.crypto_headlines(None, now=NOW)
    assert out["unavailable_sources"] == [{"source": "Decrypt", "reason": "HTTP 503"}]
    assert out["sources"]["Decrypt"] == "unavailable"
    assert out["headlines"]


def test_every_feed_down_is_an_error_not_an_empty_list(monkeypatch):
    _install(monkeypatch, {name: OSError("down") for name in
                           ("coindesk", "cointelegraph", "decrypt", "theblock")})
    out = svc.crypto_headlines(None, now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert len(out["error"]["unavailable_sources"]) == 4


@pytest.mark.parametrize("kwargs", [{"hours": 0}, {"hours": 200}, {"limit": 0},
                                    {"limit": 31}, {"symbol": "B T C!"}])
def test_headline_parameters_are_checked(kwargs):
    assert svc.crypto_headlines(**kwargs)["error"]["code"] == "INVALID_PARAMETER"


# ── social_sentiment ──────────────────────────────────────────────────────────

_BULLISH_POSTS = [
    ("Bitcoin to the moon, buying more \U0001F680", 60, 900, 300),
    ("Daily discussion", 30, 5000, 9000, {"stickied": True}),
    ("Bullish breakout confirmed, thanks u/somebody", 120, 400, 50),
    ("Bitcoin rally extends", 200, 100, 10),
    ("Why bitcoin will hit new highs", 300, 50, 5),
    ("Accumulating sats every week", 400, 40, 3),
]
_NEUTRAL_POSTS = [
    ("Which hardware wallet do you use for bitcoin?", 60, 900, 300),
    ("Daily discussion", 30, 5000, 9000, {"stickied": True}),
    ("Bitcoin node setup guide, thanks u/somebody", 120, 400, 50),
    ("Explaining the bitcoin halving schedule", 200, 100, 10),
    ("My first bitcoin purchase story", 300, 50, 5),
    ("Lightning channel fees this week", 400, 40, 3),
]


def _routes(st_labels, tone="bullish", st_body="just a message"):
    """StockTwits with the given tags; Reddit and Google News bullish or neutral."""
    routes = dict(CURATED)
    routes["api.stocktwits.com"] = stocktwits(st_labels, body=st_body)
    headline = ("Bitcoin price jumps on ETF approval" if tone == "bullish"
                else "Bitcoin conference schedule announced")
    routes["news.google.com"] = rss(
        [(f"{headline} {i}", 60 * i + 10, f"Pub{i}") for i in range(6)]
        + [("Bitcoin steady", 60 * 24 + 30 + 60 * i, "PubX") for i in range(4)])
    routes["reddit.com/r/Bitcoin/"] = reddit(_BULLISH_POSTS if tone == "bullish"
                                             else _NEUTRAL_POSTS)
    # r/CryptoCurrency/new: bitcoin named in 7 of the last 6 hours' posts,
    # and in 6 of the 30 older ones, so attention can be compared.
    routes["reddit.com/r/CryptoCurrency/"] = reddit(
        [("Bitcoin weekly thread", 30 * i, 10, 1) for i in range(1, 8)]
        + [("Bitcoin older thread" if i % 5 == 0 else "Random altcoin news",
            60 * 8 + 30 * i, 10, 1) for i in range(30)])
    return routes


def test_a_bullish_crowd_reads_bullish_with_per_source_detail(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 9 + ["Bearish"] * 3 + [None] * 4))
    out = svc.social_sentiment("BTCUSDT", now=NOW)
    assert out["symbol"] == "BTC" and out["read"] == "bullish" and out["tilt"] > 0.15
    st = out["sources"]["stocktwits"]
    assert st["labelled"] == 12 and st["bull_share_labelled"] == 0.75
    assert st["messages"] == 16 and st["per_hour"] == pytest.approx(45.0)
    rd = out["sources"]["reddit"]
    assert rd["subreddits"] == ["r/Bitcoin", "r/CryptoCurrency"]
    assert rd["items"] >= 5 and rd["attention_ratio"] is not None
    news = out["sources"]["news"]
    # Two bitcoin stories in the day: the one CoinDesk and Cointelegraph both
    # carry counts once.
    assert news["feeds"] == 4 and news["items"] == 2
    assert out["sources"]["google_news"]["previous_24h"] == 4
    assert out["unavailable_sources"] == []
    assert out["summary"].startswith("bullish: StockTwits 9 bull / 3 bear")
    assert "estimated" in out["method"] and "measured" in out["method"]
    assert not any(k.startswith("_") for s in out["sources"].values() for k in s)


def test_top_items_lead_with_engaged_posts_and_never_show_bodies_or_names(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 5, st_body="SECRET-BODY-TEXT"))
    out = svc.social_sentiment("BTC", now=NOW)
    top = out["top_items"]
    assert 3 <= len(top) <= 5
    assert top[0]["source"] == "r/Bitcoin" and top[0]["upvotes"] == 900
    assert all(t["title"] != "Daily discussion" for t in top), "pinned posts are skipped"
    dumped = json.dumps(out)
    for leaked in ("SECRET-BODY-TEXT", "u/somebody", "trader1", "someone",
                   "full body text never shown"):
        assert leaked not in dumped
    assert any(t.get("outlets") for t in top), "news fills the rest of the five"


def test_google_news_stories_that_do_not_name_the_coin_are_set_aside(monkeypatch):
    routes = _routes(["Bullish"] * 9 + ["Bearish"] * 3)
    routes["news.google.com"] = rss(
        [(f"Bitcoin price jumps on ETF approval {i}", 60 * i + 10, f"Pub{i}") for i in range(6)]
        + [(f"Stocks plunge as tariffs bite {i}", 5 + i, "Wire") for i in range(5)]
        + [("Bitcoin steady", 60 * 24 + 30 + 60 * i, "PubX") for i in range(4)]
        + [("Oil slides on supply fears", 60 * 30, "Wire")])
    _install(monkeypatch, routes)
    out = svc.social_sentiment("BTC", now=NOW)
    gn = out["sources"]["google_news"]
    assert gn["items"] == 6 and gn["bearish_share"] == 0
    assert gn["previous_24h"] == 4
    assert gn["off_topic"] == 6
    assert "Google News 6, positive" in out["summary"]
    shown = " ".join(t["title"] for t in out["top_items"])
    assert "Stocks plunge" not in shown and "Oil slides" not in shown


def test_a_capped_google_news_count_is_shown_as_a_floor(monkeypatch):
    routes = _routes(["Bullish"] * 9 + ["Bearish"] * 3)
    routes["news.google.com"] = rss(
        [(f"Bitcoin headline number {i}", 5 + 10 * i, "Pub") for i in range(100)])
    _install(monkeypatch, routes)
    out = svc.social_sentiment("BTC", now=NOW)
    gn = out["sources"]["google_news"]
    assert gn["capped"] is True and gn["items"] == 100
    assert "Google News 100+ (capped)" in out["summary"]
    assert gn["attention_ratio"] is None


def test_reddit_refusing_is_reported_and_not_retried_in_the_same_call(monkeypatch):
    routes = _routes(["Bullish"] * 6 + ["Bearish"] * 6)
    routes["reddit.com/r/Bitcoin/"] = http_error(403)
    fake = _install(monkeypatch, routes)
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["sources"]["reddit"] == {"status": "unavailable"}
    reasons = {u["source"]: u["reason"] for u in out["unavailable_sources"]}
    assert "HTTP 403" in reasons["reddit"]
    assert fake.count("reddit.com") == 1
    assert "reddit unavailable" in out["summary"]


def test_a_one_sided_crowd_gets_a_contrarian_note(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 18 + ["Bearish"] * 2))
    out = svc.social_sentiment("BTC", now=NOW)
    assert "contrarian_note" in out
    assert "90% of tagged StockTwits posts bullish" in out["contrarian_note"]
    assert "not a buy signal" in out["contrarian_note"]


def test_extreme_fear_against_a_bullish_read_is_called_a_split(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 7 + ["Bearish"] * 2, tone="neutral"))
    monkeypatch.setattr(svc, "_fear_greed_reading",
                        lambda: ({"value": 10, "label": "Extreme Fear"}, None))
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["read"] == "bullish"
    note = out["contrarian_note"]
    assert note.startswith("Fear & Greed 10 (Extreme Fear)") and "split" in note


def test_a_balanced_crowd_gets_no_contrarian_note(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 6 + ["Bearish"] * 6, tone="neutral"))
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["read"] == "mixed"
    assert "contrarian_note" not in out


def test_fear_greed_failing_is_listed_not_hidden(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 6))
    monkeypatch.setattr(svc, "_fear_greed_reading", lambda: (None, "alternative.me down"))
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["fear_greed"] is None
    assert {"source": "fear_greed", "reason": "alternative.me down"} in out["unavailable_sources"]


def test_every_source_down_is_an_error_envelope(monkeypatch):
    _install(monkeypatch, {"stocktwits": OSError("x"), "reddit": OSError("x"),
                           "google": OSError("x"), "coindesk": OSError("x"),
                           "cointelegraph": OSError("x"), "decrypt": OSError("x"),
                           "theblock": OSError("x")})
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    sources = {u["source"] for u in out["error"]["unavailable_sources"]}
    assert {"stocktwits", "reddit", "CoinDesk", "Google News"} <= sources


def test_too_little_to_read_is_quiet(monkeypatch):
    routes = {k: rss([]) for k in ("coindesk", "cointelegraph", "decrypt", "theblock",
                                   "news.google.com")}
    routes["api.stocktwits.com"] = stocktwits([None, None])
    routes["reddit.com"] = reddit([])
    _install(monkeypatch, routes)
    out = svc.social_sentiment("BTC", now=NOW)
    assert out["read"] == "quiet" and out["tilt"] is None


def test_attention_baseline_builds_from_earlier_calls(monkeypatch):
    _install(monkeypatch, _routes(["Bullish"] * 16))
    first = svc.social_sentiment("BTC", now=NOW)
    assert first["sources"]["stocktwits"]["baseline_per_hour"] is None
    for step in range(1, 4):
        svc._cache.clear()
        out = svc.social_sentiment("BTC", now=NOW + step * 3600)
    st = out["sources"]["stocktwits"]
    assert st["baseline_per_hour"] == pytest.approx(45.0)
    assert st["attention_ratio"] == pytest.approx(1.0)


def test_an_unlisted_coin_says_stocktwits_has_no_stream(monkeypatch):
    routes = _routes([])
    routes["api.stocktwits.com"] = http_error(404)
    routes["reddit.com/r/CryptoMarkets/"] = reddit([("ZZZ coin pumps", 30, 5, 1)])
    _install(monkeypatch, routes)
    out = svc.social_sentiment("ZZZ", now=NOW)
    reasons = {u["source"]: u["reason"] for u in out["unavailable_sources"]}
    assert reasons["stocktwits"] == "not found (HTTP 404)"
    assert out["sources"]["reddit"]["subreddits"] == ["r/CryptoMarkets", "r/CryptoCurrency"]


def test_messages_all_in_one_second_give_no_rate_rather_than_a_huge_one(monkeypatch):
    routes = _routes([])
    routes["api.stocktwits.com"] = stocktwits(["Bullish"] * 3, span_min=0.0)
    _install(monkeypatch, routes)
    st = svc.social_sentiment("BTC", now=NOW)["sources"]["stocktwits"]
    assert st["messages"] == 3 and st["per_hour"] is None and st["attention_ratio"] is None


def test_a_bad_symbol_is_refused():
    assert svc.social_sentiment("B T C!")["error"]["code"] == "INVALID_PARAMETER"


def test_the_answer_stays_compact(monkeypatch):
    """Agents pay per token: a full answer must stay small."""
    _install(monkeypatch, _routes(["Bullish"] * 9 + ["Bearish"] * 3))
    out = svc.social_sentiment("BTC", now=NOW)
    assert len(json.dumps(out, separators=(",", ":"))) < 3500
    assert len(json.dumps(svc.crypto_headlines(None, now=NOW), separators=(",", ":"))) < 3000

