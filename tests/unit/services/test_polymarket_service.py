"""Polymarket odds, offline: every HTTP answer is faked.

The payloads below are trimmed copies of what Gamma and the Data API served
on 2026-12-23 (same field names and types: Gamma sends outcomes, prices and
token ids as JSON strings, and liquidity and volume partly as strings)."""
import asyncio
import gzip
import http.client
import io
import json
import urllib.error
import urllib.parse
from datetime import datetime, timezone

import pytest

from tradingview_mcp.core.services import polymarket_service as pm

NOW = datetime(2026, 12, 23, 15, 30, tzinfo=timezone.utc).timestamp()


def _market(slug, question, p_bid, p_ask, *, label="", last=None, liq=50_000.0,
            vol=200_000.0, vol24=5_000.0, end="2026-12-24T17:00:00Z", closed=False,
            d1=None, w1=None, outcomes=("Yes", "No"), mid=None, tokens=("111", "222")):
    mid = mid if mid is not None else ((p_bid or 0) + (p_ask if p_ask is not None else 1)) / 2
    return {
        "id": str(abs(hash(slug)) % 10**6), "slug": slug, "question": question,
        "groupItemTitle": label, "outcomes": json.dumps(list(outcomes)),
        "outcomePrices": json.dumps([str(round(mid, 4)), str(round(1 - mid, 4))]),
        "bestBid": p_bid, "bestAsk": p_ask, "lastTradePrice": last,
        "liquidityNum": liq, "liquidity": str(liq), "volumeNum": vol, "volume": str(vol),
        "volume24hr": vol24, "oneDayPriceChange": d1, "oneWeekPriceChange": w1,
        "endDate": end, "closed": closed, "active": True,
        "clobTokenIds": json.dumps(list(tokens)),
        "description": "This market will resolve to Yes if the thing happens.",
    }


def _event(slug, title, markets, *, end="2026-12-24T17:00:00Z", series="", liq=None,
           vol24=10_000.0, closed=False):
    return {
        "id": str(abs(hash(slug)) % 10**6), "slug": slug, "title": title, "endDate": end,
        "closed": closed, "active": True, "seriesSlug": series, "volume24hr": vol24,
        "liquidity": liq if liq is not None else sum(m["liquidityNum"] for m in markets),
        "markets": markets,
    }


def _ladder(asset, day, strikes, end, series):
    """An 'above $K on <day>' event; strikes as (K, bid, ask)."""
    return _event(
        f"{asset}-above-on-{day}", f"{asset.title()} above ___ on {day}?",
        [_market(f"{asset}-above-{k}-{day}", f"Will the price of {asset.title()} be above "
                 f"${k:,} on {day}?", b, a, label=f"{k:,}", end=end, liq=30_000.0,
                 vol24=10_000.0)
         for k, b, a in strikes], end=end, series=series)


# BTC, recorded 2026-12-23: the next-day ladder and one five days out. The
# 48,000 strike is priced ABOVE 46,000's on purpose: a real ladder breaks
# monotonicity now and then, and the cleaner must fix it.
BTC_SOON = _ladder("bitcoin", "december-23-2026",
                   [(44000, 0.99, 1.0), (46000, 0.70, 0.72)],
                   "2026-12-23T16:30:00Z", "btc-multi-strikes-weekly")  # 1 h away: skipped
BTC_DAY = _ladder("bitcoin", "december-24-2026",
                  [(42000, 0.98, 0.99), (44000, 0.915, 0.93), (46000, 0.40, 0.42),
                   (48000, 0.43, 0.45), (50000, 0.02, 0.03), (52000, 0.005, 0.01)],
                  "2026-12-24T17:00:00Z", "btc-multi-strikes-weekly")
BTC_WEEK = _ladder("bitcoin", "december-29-2026",
                   [(40000, 0.94, 0.95), (44000, 0.77, 0.78), (46000, 0.55, 0.56),
                    (48000, 0.30, 0.32), (52000, 0.05, 0.07)],
                   "2026-12-29T17:00:00Z", "btc-multi-strikes-weekly")
BTC_LATE = _ladder("bitcoin", "january-08-2027", [(46000, 0.5, 0.52), (50000, 0.2, 0.22)],
                   "2027-01-08T17:00:00Z", "btc-multi-strikes-weekly")  # past the week

# ETH: no strike ladder today, only price buckets (they sum to 105%).
ETH_RANGE = _event("ethereum-price-on-december-24-2026", "Ethereum price on December 24?", [
    _market("eth-lt-1300", "Will the price of Ethereum be less than $1,300?", None, 0.02,
            label="<1,300"),
    _market("eth-1300-1400", "between $1,300 and $1,400?", 0.04, 0.05, label="1,300-1,400"),
    _market("eth-1400-1500", "between $1,400 and $1,500?", 0.58, 0.61, label="1,400-1,500"),
    _market("eth-1500-1600", "between $1,500 and $1,600?", 0.36, 0.39, label="1,500-1,600"),
    _market("eth-gt-1600", "greater than $1,600?", 0.02, 0.03, label=">1,600"),
], series="ethereum-neg-risk-weekly")

TOUCH_BTC = _event("what-price-will-bitcoin-hit-december-21-27-2026",
                   "What price will Bitcoin hit December 21-27?", [
    _market("btc-up-50k", "Will Bitcoin reach $50,000 December 21-27?", 0.18, 0.20,
            label="↑ 50,000", end="2026-12-28T05:00:00Z"),
    _market("btc-up-52k", "Will Bitcoin reach $52,000 December 21-27?", 0.065, 0.073,
            label="↑ 52,000", end="2026-12-28T05:00:00Z"),
    _market("btc-up-48k", "Will Bitcoin reach $48,000 December 21-27?", 0.999, 1.0,
            label="↑ 48,000", end="2026-12-28T05:00:00Z", closed=True, mid=1.0),
    _market("btc-dn-44k", "Will Bitcoin dip to $44,000 December 21-27?", 0.40, 0.42,
            label="↓ 44,000", end="2026-12-28T05:00:00Z"),
], end="2026-12-28T05:00:00Z", series="bitcoin-hit-price-weekly")

FED = [
    _event("fed-decision-in-march-2027", "Fed Decision in March?", [
        _market("fed-mar-hike", "Will the Fed increase rates by 25 bps after March?", 0.60, 0.62,
                label="25 bps increase", end="2027-03-18T00:00:00Z"),
    ], end="2027-03-18T00:00:00Z", liq=594_766.0),
    _event("fed-decision-in-january-2027", "Fed Decision in January?", [
        _market("fed-jan-hike", "Will the Fed increase rates by 25 bps after January?",
                0.87, 0.88, label="25 bps increase", end="2027-01-28T00:00:00Z", d1=0.03,
                w1=0.10, liq=885_327.0),
        _market("fed-jan-hold", "Will there be no change after January?", 0.11, 0.12,
                label="No change", end="2027-01-28T00:00:00Z", d1=-0.03, liq=680_489.0),
    ], end="2027-01-28T00:00:00Z", liq=2_692_426.0),
    _event("fed-decision-in-december-2026", "Fed Decision in December?", [
        _market("fed-dec", "Will the Fed hike in December?", 0.99, 1.0, label="25 bps increase",
                end="2026-12-10T00:00:00Z"),
    ], end="2026-12-10T00:00:00Z", liq=50_000.0),  # already past
    _event("how-many-dissent-january", "How many dissent at the January Fed meeting?", [
        _market("dissent-0", "0 dissents?", 0.65, 0.67, label="0", end="2027-01-28T00:00:00Z"),
    ], end="2027-01-28T00:00:00Z", liq=9_610.0),
]
RECESSION = [
    _event("us-recession-by-end-of-2027", "US recession by end of 2027?", [
        _market("us-recession-by-end-of-2027", "US recession by end of 2027?", 0.30, 0.31,
                end="2027-12-31T00:00:00Z", liq=24_760.0, w1=-0.07)],
        end="2027-12-31T00:00:00Z"),
    _event("japan-recession-in-2026", "Japan recession in 2026?", [
        _market("japan-recession-in-2026", "Japan recession in 2026?", 0.16, 0.17,
                end="2027-05-01T00:00:00Z", liq=285.0)], end="2027-05-01T00:00:00Z"),
    _event("us-recession-2026-thin", "US recession tomorrow?", [
        _market("us-recession-thin", "US recession tomorrow?", 0.40, 0.45,
                end="2027-02-01T00:00:00Z", liq=900.0)], end="2027-02-01T00:00:00Z"),
]
ETF_JUNK = [
    _event("bitcoin-etf-flows-on-december-28-2026", "Bitcoin ETF Flows on December 28?", [
        _market("btc-etf-flows", "Bitcoin ETF Flows on December 28?", 0.49, 0.51,
                end="2026-12-28T00:00:00Z", liq=40_000.0)], end="2026-12-28T00:00:00Z"),
    _event("usa500-etf-opens-up-or-down", "USA500 ETF Opens Up or Down on December 23?", [
        _market("usa500", "USA500 ETF Opens Up or Down on December 23?", 0.5, 0.52,
                end="2026-12-24T00:00:00Z", liq=35_158.0)], end="2026-12-24T00:00:00Z"),
    _event("sol-etf-approved-2027", "Solana ETF approved by March 31?", [
        _market("sol-etf-approved", "Solana ETF approved by March 31?", 0.42, 0.44,
                end="2027-03-31T00:00:00Z", liq=60_000.0)], end="2027-03-31T00:00:00Z"),
]
REGULATION = [
    _event("clarity-act-signed-into-law-in-2026",
           "Clarity Act (H.R.3633) signed into law in 2026?", [
        _market("clarity-act-signed-into-law-in-2026",
                "Clarity Act (H.R.3633) signed into law in 2026?", 0.002, 0.003,
                end="2027-01-01T00:00:00Z", liq=237_305.0, vol24=81_216.0)],
        end="2027-01-01T00:00:00Z"),
    _event("which-senators-will-vote-for-the-clarity-act",
           "Which Senators will vote for the Clarity Act?", [
        _market("sen-a", "Mike Lee?", 0.006, 0.007, end="2027-01-02T00:00:00Z"),
        _market("sen-b", "Mark Warner?", 0.002, 0.003, end="2027-01-02T00:00:00Z"),
    ], end="2027-01-02T00:00:00Z"),
]


class FakeGamma:
    """Routes a URL to a payload; ``fail`` maps a key to an exception to raise."""

    def __init__(self):
        self.calls = []
        self.fail = {}
        self.series = {
            "btc-multi-strikes-weekly": [BTC_SOON, BTC_DAY, BTC_WEEK, BTC_LATE],
            "ethereum-multi-strikes-weekly": [],
            "ethereum-neg-risk-weekly": [ETH_RANGE],
            "bitcoin-hit-price-weekly": [TOUCH_BTC],
            "ethereum-hit-price-weekly": [],
            "solana-hit-price-weekly": [],
        }
        self.search = {"fed decision": FED, "recession": RECESSION,
                       "crypto etf approval": ETF_JUNK, "clarity act": REGULATION,
                       "crypto market structure": REGULATION[:1], "bitcoin reserve": []}
        self.markets = {}
        self.events = {}
        self.history = {}

    def __call__(self, url):
        self.calls.append(url)
        parts = urllib.parse.urlsplit(url)
        q = urllib.parse.parse_qs(parts.query)
        key = parts.path
        for name, exc in self.fail.items():
            if name in url:
                raise exc
        if parts.path == "/events" and "series_slug" in q:
            out = []
            for s in q["series_slug"]:
                if s not in self.series:
                    raise urllib.error.HTTPError(url, 500, "boom", {}, None)
                out.extend(self.series[s])
            return out
        if parts.path == "/events":
            return self.events.get(q["slug"][0], [])
        if parts.path == "/public-search":
            return {"events": self.search.get(q["q"][0].lower(), []),
                    "pagination": {"hasMore": False}}
        if parts.path == "/markets":
            (field, values), = q.items()
            return self.markets.get((field, values[0]), [])
        if parts.path == "/v2/prices-history":
            return {"data": self._prices(url, q), "pagination": {"has_more": False}}
        raise AssertionError(f"unexpected url {key}")

    def _prices(self, url, q):
        """The Data API's daily buckets as served live: a bucket stamped 00:00 on
        D holds D's opening price. Without ``end`` the live price stands in for
        today's bucket; with ``end`` the window closes on a point stamped a
        minute before it. ``end`` is refused past 15 days or with ``interval``."""
        start = int(q["start"][0]) if "start" in q else None
        end = int(q["end"][0]) if "end" in q else None
        if end is not None and ("interval" in q or start is None or end - start > 15 * DAY):
            raise urllib.error.HTTPError(url, 400, "bad window", {}, None)
        rows = []
        for r in self.history.get(q["token_id"][0], []):
            ts = r["timestamp"]
            if start is not None and ts < start:
                continue
            if end is None and r.get("end_point"):
                continue
            if end is not None and (r.get("live") or ts >= end):
                continue
            rows.append({k: v for k, v in r.items() if k not in ("live", "end_point")})
        return rows


@pytest.fixture
def gamma(monkeypatch):
    pm._reset()
    fake = FakeGamma()
    monkeypatch.setattr(pm, "_open", fake)
    marks = {"BTCUSDT": 46_395.2, "ETHUSDT": 1_492.0, "SOLUSDT": 58.3}
    monkeypatch.setattr(pm, "_spot", lambda perp: marks[perp])
    yield fake
    pm._reset()


def _http_error(code, retry_after=None):
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    return urllib.error.HTTPError("https://x", code, "err", headers, None)


# ── The price a market implies ────────────────────────────────────────────────

def test_implied_probability_follows_polymarkets_display_rule():
    assert pm._implied(0.40, 0.42, 0.55, 0.41)[:2] == (pytest.approx(0.41), "mid")
    # A missing bid counts as 0: an ask of 0.007 alone reads 0.35%, as Polymarket shows.
    assert pm._implied(None, 0.007, None, None)[0] == pytest.approx(0.0035)
    # Spread over 10 cents: the last trade, not a mid nobody can deal at.
    assert pm._implied(0.20, 0.50, 0.31, 0.35)[:2] == (0.31, "last_trade")
    assert pm._implied(None, None, None, 0.62)[:2] == (0.62, "listed")
    assert pm._implied(None, None, None, None) == (None, None, None)


def test_missing_numbers_stay_missing_and_grade_thin():
    raw = _market("m", "Q?", 0.5, 0.52)
    for k in ("volume24hr", "oneDayPriceChange", "liquidityNum", "liquidity"):
        raw.pop(k)
    row = pm._row(pm._market(raw))
    assert row["volume_24h_usd"] is None and row["change_24h_pp"] is None
    assert row["liquidity_usd"] is None
    assert row["quality"] == "thin", "no liquidity reported is not a signal"


def test_outcomes_add_up_after_rounding():
    row = pm._row(pm._market(_market("m", "Q?", 0.003, 0.004)))
    assert row["outcomes"] == {"Yes": 0.4, "No": 99.6}


# ── polymarket_search ─────────────────────────────────────────────────────────

def test_search_returns_odds_changes_and_flags_thin_markets_last(gamma):
    out = pm.search("recession", limit=10, now=NOW)
    qs = [r["question"] for r in out["markets"]]
    assert qs[0] == "US recession by end of 2027?"
    assert qs[-1] in ("Japan recession in 2026?", "US recession tomorrow?")
    top = out["markets"][0]
    assert top["outcomes"] == {"Yes": 30.5, "No": 69.5}
    assert top["change_7d_pp"] == -7.0 and top["change_24h_pp"] is None
    assert top["liquidity_usd"] == 24_760 and top["end_date"] == "2027-12-31"
    assert top["quality"] == "light" and top["price_basis"] == "mid"
    assert out["thin_markets"] == 2
    assert "US recession by end of 2027?" in out["read"] and "thin" in out["read"]
    assert out["as_of"] == "2026-12-23T15:30:00Z"
    assert out["sources"] == {"polymarket_search": "ok"} and out["unavailable_sources"] == []
    url = gamma.calls[0]
    assert "q=recession" in url and "events_status=active" in url


def test_search_drops_expired_markets_and_caps_each_event(gamma):
    out = pm.search("fed decision", limit=25, now=NOW)
    slugs = [r["slug"] for r in out["markets"]]
    assert "fed-dec" not in slugs, "a market past its end date is not trading"
    assert slugs == ["fed-mar-hike", "fed-jan-hike", "fed-jan-hold", "dissent-0"]
    capped = pm.search("fed decision", limit=1, now=NOW)
    assert [r["slug"] for r in capped["markets"]] == ["fed-mar-hike"]
    assert capped["omitted"] == 3, "two other events' firsts and January's second"


def test_search_only_thin_says_so(gamma):
    gamma.search["junk"] = [RECESSION[1]]
    out = pm.search("junk", now=NOW)
    assert "all thin" in out["read"]


def test_search_validates_its_arguments(gamma):
    assert pm.search("", now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert pm.search("x" * 101, now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert pm.search("fed", limit=0, now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert pm.search("fed", limit=26, now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert not gamma.calls


def test_search_is_cached(gamma):
    pm.search("recession", now=NOW)
    pm.search("Recession ", now=NOW + 60)
    assert len(gamma.calls) == 1


def test_a_429_backs_off_and_says_so(gamma):
    gamma.fail["public-search"] = _http_error(429, retry_after=120)
    out = pm.search("recession", now=NOW)
    assert out["error"]["code"] == "UPSTREAM_RATE_LIMIT" and out["error"]["retryable"]
    assert out["error"]["unavailable_sources"] == ["polymarket"]
    assert out["error"]["retry_after_s"] == 120
    gamma.fail.clear()
    again = pm.search("fed decision", now=NOW)
    assert again["error"]["code"] == "UPSTREAM_RATE_LIMIT", "still inside the backoff"
    assert len(gamma.calls) == 1, "nothing sent while backing off"


def test_one_failure_pauses_nothing_two_in_a_row_pause_the_host(gamma):
    gamma.fail["q=a"] = _http_error(500)
    assert pm.search("a", now=NOW)["error"]["code"] == "UPSTREAM_ERROR"
    assert pm.search("recession", now=NOW)["markets"], "one odd answer blanks nothing"
    pm.search("a", now=NOW)
    gamma.fail["q=b"] = _http_error(502)
    pm.search("b", now=NOW)
    sent = len(gamma.calls)
    out = pm.search("fed decision", now=NOW)
    assert "resume in" in out["error"]["message"] and len(gamma.calls) == sent


def test_a_failing_host_serves_the_last_good_answer_marked_stale(gamma, monkeypatch):
    pm.search("recession", now=NOW)
    gamma.fail["public-search"] = _http_error(503)
    monkeypatch.setattr(pm.time, "time", lambda: NOW + 600)
    out = pm.search("recession", now=NOW + 600)
    assert out["markets"] and out["sources"]["polymarket_search"].startswith("stale")
    monkeypatch.setattr(pm.time, "time", lambda: NOW + 4000)
    assert pm.search("recession", now=NOW + 4000)["error"]["code"] == "UPSTREAM_ERROR"


def test_a_bad_request_is_not_retried_as_an_outage(gamma):
    gamma.fail["public-search"] = _http_error(422)
    out = pm.search("recession", now=NOW)
    assert out["error"]["retryable"] is False
    assert not pm._retry_at, "a refused query does not pause the host"


def test_the_cache_is_bounded(gamma):
    for i in range(pm._CACHE_MAX_ENTRIES + 20):
        pm.search(f"q{i}", now=NOW)
    assert len(pm._cache) == pm._CACHE_MAX_ENTRIES


# ── polymarket_crypto_odds ────────────────────────────────────────────────────

def test_btc_ladder_becomes_a_monotonic_distribution_with_a_median(gamma):
    out = pm.crypto_odds(now=NOW)
    btc = out["assets"]["BTC"]
    day, week = btc["expiries"]
    assert day["expiry"] == "2026-12-24T17:00:00Z", "the ladder an hour from settling is skipped"
    assert week["expiry"] == "2026-12-29T17:00:00Z", "the furthest within eight days"
    probs = [p for _, p in day["p_above"]]
    assert probs == sorted(probs, reverse=True)
    assert day["monotonic_fixes"] == 2, "46k and 48k pooled"
    pooled = dict(day["p_above"])
    assert pooled[46000] == pooled[48000] == 42.5, "41% and 44% pooled to their mean"
    # 44k: 92.25%, 46k: 42.5%; P(above) crosses 50% and 90% between them.
    assert day["median"] == round(44000 + (0.9225 - 0.5) / (0.9225 - 0.425) * 2000)
    assert day["range_80"][0] == round(44000 + (0.9225 - 0.9) / (0.9225 - 0.425) * 2000)
    assert day["range_80"][1] == round(48000 + (0.425 - 0.1) / (0.425 - 0.025) * 2000)
    assert day["median_vs_spot_pct"] == round((day["median"] / 46395.2 - 1) * 100, 2)
    assert day["from"] == "above-strike ladder" and day["quality"] == "ok"
    assert btc["spot"] == 46395
    assert "BTC 12-24: median" in out["read"] and "spot 46.4k" in out["read"]


def test_eth_falls_back_to_price_buckets(gamma):
    out = pm.crypto_odds(now=NOW)
    eth = out["assets"]["ETH"]["expiries"][0]
    assert eth["from"] == "price-range buckets"
    assert eth["buckets_summed_pct"] == 105.0, "normalised, and said so"
    above = dict(eth["p_above"])
    assert above[1400] > above[1500] > above[1600]
    assert 1400 < eth["median"] < 1500
    assert out["sources"]["ETH price-ranges"] == "ok"


def test_a_dead_series_is_named_not_zeroed(gamma):
    out = pm.crypto_odds(now=NOW)
    sol = out["assets"]["SOL"]
    assert sol["expiries"] is None and "missing" in sol
    assert "SOL above-strikes" in out["unavailable_sources"]
    assert "SOL price-ranges" in out["unavailable_sources"]
    assert "source(s) unavailable" in out["read"]


def test_touch_ladder_reads_up_down_and_what_already_traded(gamma):
    touch = pm.crypto_odds(now=NOW)["assets"]["BTC"]["touch_this_week"]
    assert touch["up"] == [[50000, 19.0], [52000, 6.9]]
    assert touch["down"] == [[44000, 41.0]]
    assert touch["touched_up_to"] == 48000


def test_macro_markets_pass_sanity_filters(gamma):
    macro = pm.crypto_odds(now=NOW)["macro"]
    fed = macro["fed_next_meeting"]
    assert fed["event"] == "Fed Decision in January?", "the next meeting, not a past one"
    assert fed["outcomes"][0] == {"outcome": "25 bps increase", "pct": 87.5,
                                  "change_24h_pp": 3.0, "change_7d_pp": 10.0}
    assert [r["slug"] for r in macro["recession"]] == ["us-recession-by-end-of-2027"]
    assert [r["slug"] for r in macro["etf"]] == ["sol-etf-approved"], "flows and index ETFs out"
    assert [r["slug"] for r in macro["regulation"]] == ["clarity-act-signed-into-law-in-2026"]
    assert macro["regulation"][0]["yes_pct"] == 0.2


def test_everything_down_is_an_error_not_an_empty_answer(gamma, monkeypatch):
    gamma.fail["polymarket.com"] = urllib.error.URLError("no route")
    monkeypatch.setattr(pm, "_spot", lambda perp: (_ for _ in ()).throw(OSError("geo")))
    out = pm.crypto_odds(now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR" and out["error"]["retryable"]
    assert "search: fed decision" in out["error"]["unavailable_sources"]


def test_odds_fall_back_to_the_last_good_ladder_while_gamma_fails(gamma):
    pm.crypto_odds(now=NOW)
    gamma.fail["gamma-api"] = urllib.error.URLError("timed out")
    later = pm.crypto_odds(now=NOW + 400)  # past the 5-minute freshness window
    assert later["assets"]["BTC"]["expiries"], "the cached ladder stands in"
    assert later["sources"]["BTC above-strikes"].startswith("stale")
    assert later["macro"]["fed_next_meeting"]["event"] == "Fed Decision in January?"


def test_spot_failure_leaves_the_odds_intact(gamma, monkeypatch):
    monkeypatch.setattr(pm, "_spot", lambda perp: (_ for _ in ()).throw(OSError("geo")))
    out = pm.crypto_odds(now=NOW)
    btc = out["assets"]["BTC"]
    assert btc["spot"] is None and btc["expiries"]
    assert "median_vs_spot_pct" not in btc["expiries"][0]
    assert "binance mark BTC" in out["unavailable_sources"]


# ── polymarket_market ─────────────────────────────────────────────────────────

DAY = 86_400
TODAY0 = int(NOW // DAY * DAY)  # 2026-12-23 00:00 UTC


def _daily_rows(opens, yesterday_close, live, days_back):
    """Data API rows: ``opens`` stamped 00:00 from ``days_back`` days ago up to
    yesterday (each the day's opening price), yesterday's close stamped 23:59
    (served only with ``end``) and the live price (served only without)."""
    first = TODAY0 - days_back * DAY
    rows = [{"timestamp": first + i * DAY, "price": p} for i, p in enumerate(opens)]
    rows.append({"timestamp": TODAY0 - 60, "price": yesterday_close, "end_point": True})
    rows.append({"timestamp": int(NOW), "price": live, "live": True})
    return rows


def _recession_history():
    # Opens 12-16 .. 12-22, i.e. the closes of 12-15 .. 12-21; 12-22 closed at 30.5%.
    return _daily_rows([0.36, 0.34, 0.355, 0.335, 0.33, 0.31, 0.305], 0.305, 0.305, 7)


def test_one_market_with_daily_history_and_biggest_moves(gamma):
    raw = RECESSION[0]["markets"][0]
    raw = dict(raw, events=[{"slug": "us-recession-by-end-of-2027",
                             "title": "US recession by end of 2027?"}])
    gamma.markets[("slug", "us-recession-by-end-of-2027")] = [raw]
    gamma.history["111"] = _recession_history()
    out = pm.market("us-recession-by-end-of-2027", 7, now=NOW)
    m = out["market"]
    assert m["outcomes"] == {"Yes": 30.5, "No": 69.5} and m["open"] is True
    assert m["url"] == "https://polymarket.com/event/us-recession-by-end-of-2027"
    h = out["history"]
    assert h["daily_pct"] == [["2026-12-16", 34.0], ["2026-12-17", 35.5], ["2026-12-18", 33.5],
                              ["2026-12-19", 33.0], ["2026-12-20", 31.0], ["2026-12-21", 30.5],
                              ["2026-12-22", 30.5], ["2026-12-23", 30.5]]
    assert "UTC day's close" in h["basis"] and "live" in h["basis"]
    assert h["net_change_pp"] == -3.5 and h["high_pct"] == 35.5 and h["low_pct"] == 30.5
    assert h["biggest_moves"] == [{"date": "2026-12-18", "change_pp": -2.0},
                                  {"date": "2026-12-20", "change_pp": -2.0},
                                  {"date": "2026-12-17", "change_pp": 1.5}]
    assert h["of"] == "Yes"
    assert "-3.5 pp over 7 d" in out["read"] and "Light market" in out["read"]
    hist_url = gamma.calls[-1]
    assert "token_id=111" in hist_url and "bucket_seconds=86400" in hist_url
    assert f"start={TODAY0 - 7 * DAY}" in hist_url
    assert f"end={TODAY0}" in hist_url, "the window ends on yesterday's close"


def test_daily_moves_are_dated_by_the_day_they_happened(gamma):
    """Recorded live for BTC > $48k on Dec 24: hourly buckets put the -21 pp drop
    on 12-21 and a +41.5 pp day on 12-22 (from 9% to 50.5%). Labelling a 00:00
    bucket as its own day moved each move a day late and lost 12-22's close."""
    gamma.markets[("slug", "bitcoin-above-48k-on-december-24-2026")] = [
        _market("bitcoin-above-48k-on-december-24-2026",
                "Will the price of Bitcoin be above $48,000 on December 24?", 0.19, 0.20,
                tokens=("777", "778"))]
    gamma.history["777"] = _daily_rows([0.255, 0.38, 0.30, 0.09], 0.505, 0.195, 4)
    h = pm.market("bitcoin-above-48k-on-december-24-2026", 4, now=NOW)["history"]
    assert h["daily_pct"] == [["2026-12-19", 38.0], ["2026-12-20", 30.0], ["2026-12-21", 9.0],
                              ["2026-12-22", 50.5], ["2026-12-23", 19.5]]
    assert h["biggest_moves"] == [{"date": "2026-12-22", "change_pp": 41.5},
                                  {"date": "2026-12-23", "change_pp": -31.0},
                                  {"date": "2026-12-21", "change_pp": -21.0}]
    assert h["net_change_pp"] == -18.5 and h["high_pct"] == 50.5 and h["low_pct"] == 9.0


def test_history_view_reads_each_point_as_the_close_of_the_second_before():
    stamps = [(TODAY0 - 2 * DAY, 0.30), (TODAY0 - DAY, 0.09), (TODAY0 - 60, 0.505)]
    h = pm._history_view(stamps, 2, NOW, None)
    assert h["daily_pct"] == [["2026-12-21", 9.0], ["2026-12-22", 50.5]]
    assert "live" not in h["basis"], "no live price: the last entry is a close"
    # A history that runs into today (the 30-day path) keeps its live point as today.
    h = pm._history_view(stamps + [(int(NOW), 0.2)], 2, NOW, None)
    assert h["daily_pct"][-1] == ["2026-12-23", 20.0]


def test_a_month_of_history_asks_for_the_relative_window_and_yesterdays_close(gamma):
    gamma.markets[("id", "559651")] = [RECESSION[0]["markets"][0]]
    opens = [0.40 - 0.002 * i for i in range(29)]  # 11-24 .. 12-22 opens
    gamma.history["111"] = _daily_rows(opens, 0.29, 0.31, 29)
    h = pm.market("559651", 30, now=NOW)["history"]
    hist = [c for c in gamma.calls if "prices-history" in c]
    assert len(hist) == 2 and "interval=1m" in hist[0] and "end=" not in hist[0]
    assert f"start={TODAY0 - DAY}" in hist[1] and f"end={TODAY0}" in hist[1]
    assert h["daily_pct"][-2] == ["2026-12-22", 29.0], "yesterday's close, from the tail request"
    assert h["daily_pct"][-1] == ["2026-12-23", 30.5], "today is the market's live price"
    assert h["daily_pct"][0] == ["2026-11-23", 40.0]
    assert len(h["daily_pct"]) == 31


def test_history_cached_before_midnight_is_not_reused_after_it(gamma):
    gamma.markets[("slug", "us-recession-by-end-of-2027")] = [RECESSION[0]["markets"][0]]
    gamma.history["111"] = _recession_history()
    pm.market("us-recession-by-end-of-2027", 7, now=TODAY0 + DAY - 300)  # 23:55
    pm.market("us-recession-by-end-of-2027", 7, now=TODAY0 + DAY + 300)  # 00:05
    hist = [c for c in gamma.calls if "prices-history" in c]
    assert len(hist) == 2 and f"end={TODAY0 + DAY}" in hist[1]


def test_history_failure_still_returns_the_market(gamma):
    gamma.markets[("slug", "us-recession-by-end-of-2027")] = [RECESSION[0]["markets"][0]]
    gamma.fail["prices-history"] = _http_error(500)
    out = pm.market("us-recession-by-end-of-2027", now=NOW)
    assert out["market"]["outcomes"]["Yes"] == 30.5 and out["history"] is None
    assert out["unavailable_sources"] == ["polymarket_price_history"]


def test_an_event_link_lists_its_markets(gamma):
    gamma.events["fed-decision-in-january-2027"] = [FED[1]]
    out = pm.market("https://polymarket.com/event/fed-decision-in-january-2027", now=NOW)
    assert out["event"]["title"] == "Fed Decision in January?"
    assert [r["outcome"] for r in out["markets"]] == ["25 bps increase", "No change"]
    assert "highest: 25 bps increase 87.5%" in out["read"]
    assert not any("/markets" in c for c in gamma.calls), "an event link skips the market lookup"


def test_a_single_market_event_resolves_to_the_market(gamma):
    gamma.events["clarity-act-signed-into-law-in-2026"] = [REGULATION[0]]
    out = pm.market("clarity-act-signed-into-law-in-2026", now=NOW)
    assert out["market"]["slug"] == "clarity-act-signed-into-law-in-2026"


def test_unknown_market_and_bad_arguments(gamma):
    assert pm.market("nope-nope", now=NOW)["error"]["code"] == "NO_DATA"
    assert pm.market("", now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert pm.market("x", 0, now=NOW)["error"]["code"] == "INVALID_PARAMETER"
    assert pm.market("x", 31, now=NOW)["error"]["code"] == "INVALID_PARAMETER"


def test_thin_market_is_called_thin_in_the_read(gamma):
    gamma.markets[("slug", "japan-recession-in-2026")] = [RECESSION[1]["markets"][0]]
    out = pm.market("japan-recession-in-2026", 3, now=NOW)
    assert "THIN market" in out["read"]


# ── The wire ──────────────────────────────────────────────────────────────────

class _Resp(io.BytesIO):
    """A urlopen() response carrying a gzip body."""
    headers = {"Content-Encoding": "gzip"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _DroppedResp(_Resp):
    """The connection drops mid-body."""

    def read(self, *a):
        raise http.client.IncompleteRead(b'{"events": [', 4000)


_GOOD_SEARCH = gzip.compress(json.dumps(
    {"events": RECESSION, "pagination": {"hasMore": False}}).encode())
# What a body cut off or garbled on the way looks like to the reader.
_BAD_BODIES = {
    "truncated gzip": lambda: _Resp(_GOOD_SEARCH[:30]),                     # EOFError
    "corrupt gzip": lambda: _Resp(_GOOD_SEARCH[:10] + bytes(
        b ^ 0xFF for b in _GOOD_SEARCH[10:20]) + _GOOD_SEARCH[20:]),         # zlib.error
    "connection dropped mid-body": lambda: _DroppedResp(b""),              # IncompleteRead
}


def test_requests_carry_a_generic_user_agent_and_accept_gzip(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        seen["enc"] = req.get_header("Accept-encoding")
        seen["timeout"] = timeout
        return _Resp(gzip.compress(b'{"ok": 1}'))

    monkeypatch.setattr(pm.urllib.request, "urlopen", fake_urlopen)
    assert pm._open("https://gamma-api.polymarket.com/markets?slug=x") == {"ok": 1}
    assert seen["ua"].startswith("tradingview-mcp/1.0") and "@" not in seen["ua"]
    assert seen["enc"] == "gzip" and seen["timeout"] <= 15


@pytest.mark.parametrize("kind", sorted(_BAD_BODIES))
def test_a_broken_body_is_a_retryable_outage_not_an_internal_error(monkeypatch, kind):
    from tradingview_mcp import server

    pm._reset()
    monkeypatch.setattr(pm.urllib.request, "urlopen", lambda req, timeout: _BAD_BODIES[kind]())
    try:
        for call in (server.polymarket_search("x"), server.polymarket_market("some-market")):
            err = asyncio.run(call)["error"]
            assert err["code"] == "UPSTREAM_ERROR" and err["retryable"] is True, err
        assert pm._fails["gamma-api.polymarket.com"] == 2, "each counted as a failure"
        assert "gamma-api.polymarket.com" in pm._retry_at, "two in a row pause the host"
    finally:
        pm._reset()


@pytest.mark.parametrize("kind", sorted(_BAD_BODIES))
def test_a_broken_body_serves_the_last_good_copy(monkeypatch, kind):
    pm._reset()
    monkeypatch.setattr(pm.urllib.request, "urlopen", lambda req, timeout: _Resp(_GOOD_SEARCH))
    try:
        assert pm.search("recession", now=NOW)["markets"]
        monkeypatch.setattr(pm.urllib.request, "urlopen",
                            lambda req, timeout: _BAD_BODIES[kind]())
        out = pm.search("recession", now=NOW + 400)  # past the 5-minute freshness window
        assert out["markets"] and out["sources"]["polymarket_search"].startswith("stale")
        assert pm._fails["gamma-api.polymarket.com"] == 1
    finally:
        pm._reset()


# ── The MCP surface ───────────────────────────────────────────────────────────

def test_tools_are_registered_read_only_and_kept_in_the_crypto_set():
    from tradingview_mcp import sdk, server

    tools = {t.name: t for t in server.mcp._tool_manager.list_tools()}
    names = ("polymarket_search", "polymarket_crypto_odds", "polymarket_market")
    for name in names:
        ann = tools[name].annotations
        assert sdk.field(ann, "readOnlyHint") is True
        assert sdk.field(ann, "openWorldHint") is True
    hidden = server.hidden_tools("crypto", False, list(tools))
    assert not set(names) & hidden


def test_tool_wrappers_reach_the_service(monkeypatch):
    from tradingview_mcp import server

    monkeypatch.setattr(pm, "search", lambda q, a, n: {"q": q, "a": a, "n": n})
    monkeypatch.setattr(pm, "crypto_odds", lambda: {"odds": 1})
    monkeypatch.setattr(pm, "market", lambda s, d: {"s": s, "d": d})
    assert asyncio.run(server.polymarket_search("fed", False, 3)) == {
        "q": "fed", "a": False, "n": 3}
    assert asyncio.run(server.polymarket_crypto_odds()) == {"odds": 1}
    assert asyncio.run(server.polymarket_market("abc", 5)) == {"s": "abc", "d": 5}
