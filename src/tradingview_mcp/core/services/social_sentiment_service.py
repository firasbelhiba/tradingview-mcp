"""
Social Sentiment Service — keyless crowd mood for a coin, scored locally.

Two tools, no API key and no sentiment API:

  * ``social_sentiment(symbol)`` combines what the crowd posts and what the
    press writes about one coin:
      - **StockTwits** public symbol stream (``BTC.X``). Authors can tag a
        message Bullish or Bearish; the share of those tags is MEASURED.
      - **Reddit** public ``.json`` listings (the coin's own subreddit where
        there is one, plus r/CryptoCurrency): titles, upvotes, comments.
      - **News RSS** from CoinDesk, Cointelegraph, Decrypt and The Block, and
        a **Google News** RSS search for the coin.
    Text is scored with the small crypto-tuned lexicon below. That score is
    an ESTIMATE of tone, nothing more.
  * ``crypto_headlines(symbol, hours, limit)`` lists recent headlines from the
    same feeds, de-duplicated across them, each with its lexicon score.

Not here on purpose: X/Twitter. Its terms forbid scraping, so it is not read
at all, by any route.

Sources fail. Reddit refuses anonymous clients from some networks, Google
News rate-limits after a couple of calls, a feed changes shape. Every source
reports its own status, a failed one is listed in ``unavailable_sources``
with the reason, and nothing failed is ever turned into a zero. Requests are
few: each answer is cached per URL (5-30 min), callers wanting the same URL at
once share one request, a failure serves the last good copy for up to three
hours (marked stale), and a host that errors or answers 429 is left alone for
a while before the next try.
"""
from __future__ import annotations

import html
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from statistics import median
from threading import Lock
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from tradingview_mcp.core.errors import ErrorCode, make_error

_UA = "tradingview-mcp/1.0 (+https://github.com/firasbelhiba/tradingview-mcp)"
_TIMEOUT = 8
_MAX_BODY = 3_000_000

# ── Sources ───────────────────────────────────────────────────────────────────

_STOCKTWITS = "https://api.stocktwits.com/api/2/streams/symbol/{sym}.X.json"
_REDDIT = "https://www.reddit.com/r/{sub}/{listing}.json?limit={limit}&raw_json=1"
_GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
_NEWS_FEEDS: Tuple[Tuple[str, str], ...] = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("The Block", "https://www.theblock.co/rss.xml"),
)

# Seconds a fresh answer is reused. Google News is the touchiest (it answered
# 429 to the second request in five minutes when this was built).
_TTL = {"stocktwits": 300.0, "reddit": 600.0, "rss": 900.0, "google": 1800.0}
_STALE_MAX_S = 3 * 3600.0
_CACHE_MAX = 64

# Coins people name, with the words that mean them in a headline. Tickers are
# matched in capitals only ("SOL", "$sol"), so "sol" in Spanish or "op" in a
# sentence is not a mention; the words here are matched in any case.
_COINS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "BTC": ("Bitcoin", ("bitcoin", "btc")),
    "ETH": ("Ethereum", ("ethereum", "eth", "ether")),
    "SOL": ("Solana", ("solana",)),
    "XRP": ("XRP", ("xrp", "ripple")),
    "DOGE": ("Dogecoin", ("dogecoin", "doge")),
    "ADA": ("Cardano", ("cardano",)),
    "BNB": ("BNB", ("bnb",)),
    "AVAX": ("Avalanche", ("avalanche", "avax")),
    "LINK": ("Chainlink", ("chainlink",)),
    "DOT": ("Polkadot", ("polkadot",)),
    "LTC": ("Litecoin", ("litecoin", "ltc")),
    "BCH": ("Bitcoin Cash", ("bitcoin cash",)),
    "TRX": ("Tron", ("tron", "trx")),
    "TON": ("Toncoin", ("toncoin",)),
    "SUI": ("Sui", ()),
    "SHIB": ("Shiba Inu", ("shiba inu", "shib")),
    "PEPE": ("Pepe", ("pepe",)),
    "ZEC": ("Zcash", ("zcash", "zec")),
    "XMR": ("Monero", ("monero", "xmr")),
    "XLM": ("Stellar", ("stellar", "xlm")),
    "HYPE": ("Hyperliquid", ("hyperliquid",)),
    "NEAR": ("NEAR Protocol", ("near protocol",)),
    "APT": ("Aptos", ("aptos",)),
    "ARB": ("Arbitrum", ("arbitrum",)),
    "OP": ("Optimism", ()),
    "UNI": ("Uniswap", ("uniswap",)),
    "AAVE": ("Aave", ("aave",)),
    "ATOM": ("Cosmos", ()),
    "TAO": ("Bittensor", ("bittensor",)),
    "ENA": ("Ethena", ("ethena",)),
}
# Only these coin subreddits are read; every other coin is looked for in
# r/CryptoMarkets. r/CryptoCurrency is read for every coin.
_COIN_SUBS = {"BTC": "Bitcoin", "ETH": "ethereum", "SOL": "solana"}
_QUOTES = ("FDUSD", "USDT", "USDC", "BUSD", "TUSD", "PERP", "USD")

# ── Lexicon (an ESTIMATE of tone) ─────────────────────────────────────────────
#
# Weights are 0.5 (faint) to 3 (unambiguous). Positive = bullish. Phrases are
# matched before words, so "sell-off" is one bearish phrase and not "sell"
# plus "off", and "pares early gains" is bearish though "gains" is not. A
# negator up to three words before a term flips it at 0.75 strength ("no
# rally" is mildly bearish; "No. 1" is a rank, not a negator), an
# intensifier right before scales it, words after "but" count 1.5x and
# before it 0.5x, and a headline ending in "?" counts 0.6x. The sum s
# becomes s / sqrt(s^2 + 15), in -1..+1.
# It cannot read sarcasm, context or who is speaking.

_BULL_WORDS = {
    "bullish": 2.5, "bull": 1.5, "bulls": 1.5, "moon": 2, "mooning": 2.5,
    "pump": 1.5, "pumping": 2, "pumped": 1.5, "rally": 2, "rallies": 2,
    "rallied": 2, "rallying": 2, "surge": 2, "surges": 2, "surged": 2,
    "surging": 2.5, "soar": 2.5, "soars": 2.5, "soared": 2.5, "soaring": 2.5,
    "skyrocket": 3, "skyrockets": 3, "skyrocketed": 3, "jump": 1.5,
    "jumps": 1.5, "jumped": 1.5, "gain": 1, "gains": 1.2, "gained": 1,
    "climb": 1.2, "climbs": 1.2, "climbed": 1.2, "rise": 1, "rises": 1,
    "rising": 1, "rose": 1, "higher": 0.6, "breakout": 2, "rebound": 1.5,
    "rebounds": 1.5, "rebounded": 1.5, "rebounding": 1.5, "recover": 1,
    "recovers": 1.2, "recovery": 1.2, "recovered": 1.2, "bounce": 1.2,
    "bounces": 1.2, "bounced": 1.2, "uptrend": 2, "upside": 1.2, "buy": 1,
    "buys": 1, "buying": 1, "accumulate": 1.5, "accumulating": 1.5,
    "accumulation": 1.5, "hodl": 1, "adoption": 1.5, "approve": 1.5,
    "approves": 1.5, "approval": 1.5, "approved": 1.5, "inflow": 1.5,
    "inflows": 1.5, "outperform": 1.5, "outperforms": 1.5, "strong": 1,
    "stronger": 1.2, "strength": 1, "green": 1, "undervalued": 1.5,
    "upgrade": 1, "upgraded": 1.2, "boost": 1.5, "boosts": 1.5,
    "boosted": 1.5, "optimism": 1.5, "optimistic": 1.5, "win": 1, "wins": 1,
    "profit": 1, "profits": 1, "explodes": 1.5, "parabolic": 2.5,
    "ath": 2.5, "lfg": 2, "wagmi": 1.5, "fomo": 0.5, "reclaim": 1.5,
    "reclaims": 1.5, "reclaimed": 1.5, "resilient": 1.5, "spike": 1.2,
    "spikes": 1.2, "spiked": 1.2, "upbeat": 1.5, "tops": 1, "beats": 1,
}
_BEAR_WORDS = {
    "bearish": 2.5, "bear": 1.5, "bears": 1.5, "dump": 2, "dumps": 2,
    "dumped": 2, "dumping": 2, "crash": 2.5, "crashes": 2.5, "crashed": 2.5,
    "crashing": 3, "plunge": 2.5, "plunges": 2.5, "plunged": 2.5,
    "plunging": 2.5, "plummet": 3, "plummets": 3, "plummeted": 3,
    "tumble": 2, "tumbles": 2, "tumbled": 2, "slump": 2, "slumps": 2,
    "slumped": 2, "drop": 1.5, "drops": 1.5, "dropped": 1.5, "dropping": 1.5,
    "fall": 1.5, "falls": 1.5, "fell": 1.5, "falling": 1.5, "decline": 1.5,
    "declines": 1.5, "declined": 1.5, "declining": 1.5, "sink": 2, "sinks": 2,
    "sank": 2, "slide": 1.5, "slides": 1.5, "slid": 1.5, "slip": 1,
    "slips": 1, "slipped": 1, "dip": 0.5, "dips": 0.5, "tank": 2, "tanks": 2,
    "tanked": 2, "sell": 1, "sells": 1, "selling": 1.5, "selloff": 2,
    "sellers": 0.8, "liquidation": 1, "liquidations": 1.2, "liquidated": 1.2,
    "rekt": 2.5, "scam": 2.5, "scams": 2.5, "hack": 2.5, "hacks": 2.5,
    "hacked": 3, "hacker": 2, "hackers": 2, "exploit": 2.5, "exploited": 2.5,
    "rug": 2.5, "fraud": 2.5, "ponzi": 3, "lawsuit": 1.5, "sue": 1.5,
    "sues": 1.5, "sued": 1.5, "ban": 2, "bans": 2, "banned": 2,
    "crackdown": 2, "probe": 1.2, "probes": 1.2, "investigation": 1.2,
    "outflow": 1.5, "outflows": 1.5, "weak": 1, "weaker": 1.2,
    "weakness": 1.2, "red": 0.8, "fear": 1.5, "fears": 1.5, "panic": 2,
    "capitulation": 2.5, "bleed": 2, "bleeding": 2, "downtrend": 2,
    "downside": 1.2, "breakdown": 2, "overvalued": 1.5, "bubble": 1.5,
    "collapse": 3, "collapses": 3, "collapsed": 3, "bankrupt": 3,
    "bankruptcy": 3, "insolvent": 3, "delist": 2.5, "delisted": 2.5,
    "delisting": 2.5, "theft": 2.5, "stolen": 2.5, "warning": 1, "warns": 1.2,
    "losses": 1.5, "loss": 1, "loses": 1.2, "lost": 1, "lower": 0.6,
    "pressure": 1, "risky": 1, "uncertainty": 1, "concern": 1,
    "concerns": 1, "worries": 1.5, "worried": 1.5, "ngmi": 1.5, "fud": 0.5,
    "recession": 2, "halt": 1.5, "halts": 1.5, "halted": 1.5, "suspend": 1.5,
    "suspends": 1.5, "suspended": 1.5, "frozen": 1.5, "outage": 1.5,
    "manipulation": 1.5, "wiped": 2, "wipeout": 2.5, "struggles": 1.2,
    "sluggish": 1.2, "stalls": 1, "stalled": 1, "retreat": 1.2,
    "retreats": 1.2, "correction": 1.2, "downgrade": 1.5, "downgraded": 1.5,
    "hike": 1, "hikes": 1, "tariffs": 1,
}
_PHRASES = {
    "all time high": 2.5, "all time highs": 2.5, "record high": 2.5,
    "new high": 2, "new highs": 2, "higher highs": 1.5, "higher low": 1,
    "higher lows": 1, "golden cross": 2, "short squeeze": 2,
    "shorts liquidated": 1.5, "to the moon": 2.5, "buy the dip": 1.5,
    "bull run": 2.5, "bull market": 2, "risk on": 1, "rate cut": 1.5,
    "rate cuts": 1.5, "breaks out": 2, "back above": 1.2,
    "breaks above": 2, "rises above": 1.5, "climbs above": 1.5,
    "jumps above": 1.5, "slips below": -1.5, "dips below": -1.2,
    "sinks below": -1.8, "breaks below": -2,
    "all time low": -2.5, "record low": -2, "new low": -2, "new lows": -2,
    "lower lows": -1.5, "lower high": -1, "lower highs": -1,
    "death cross": -2, "long squeeze": -2, "longs liquidated": -2,
    "rug pull": -3, "sell off": -2, "bear market": -2, "risk off": -1.2,
    "rate hike": -1.5, "rate hikes": -1.5, "under pressure": -1.5,
    "falls below": -1.5, "drops below": -1.5, "breaks down": -2,
    "dead cat bounce": -2, "exit scam": -3, "pulls back": -0.8,
    "sell the rally": -1.5, "sell the rallies": -1.5, "selling the rally": -1.5,
    "sell rallies": -1.5, "crypto winter": -2,
    # Leaving fear is a mild lift, though "fear" alone is bearish. Only with a
    # verb of movement: "out of fear" alone is usually a cause ("sold out of
    # fear"), which is bearish.
    "climbs out of fear": 0.8, "climbs out of extreme fear": 1.2,
    "moves out of fear": 0.8, "moves out of extreme fear": 1.2,
    "out of extreme fear territory": 1.2, "exits extreme fear": 1.2,
    "leaves extreme fear": 1.2, "emerges from extreme fear": 1.2,
}
# Giving gains back is bearish though "gains" alone is bullish. A few filler
# words may sit between ("pares early gains", "erased all of its gains").
# Paring or trimming gives back part (-1.2); erasing or giving up, all (-1.8).
_GIVEBACK_FILL = (r"(?:\s+(?:early|earlier|initial|some|all|most|much|of|its|their|the|"
                  r"recent|weekly|daily|monthly|overnight|intraday|\d[\d.,]*%?))")
_GIVEBACK_RE = re.compile(
    r"\b(?:(pare[sd]?|paring|trim(?:s|med|ming)?)"
    r"|(erase[sd]?|erasing|give[sn]?\s+up|gave\s+up|giving\s+up))"
    + _GIVEBACK_FILL + r"{0,4}\s+gains\b",
    re.IGNORECASE,
)
_GIVEBACK = {"gains_pared": -1.2, "gains_erased": -1.8}
_EMOJI = {
    "\U0001F680": 2.0, "\U0001F319": 1.5, "\U0001F4C8": 1.5, "\U0001F48E": 1.0,
    "\U0001F7E2": 1.0, "\U0001F402": 1.5, "\U0001F525": 1.0, "\U0001F911": 1.0,
    "\u2705": 0.5, "\U0001F4B0": 0.5,
    "\U0001F4C9": -1.5, "\U0001F43B": -1.5, "\U0001F534": -1.0,
    "\U0001F480": -1.5, "\U0001FA78": -1.5, "\U0001F631": -1.0,
    "\U0001F62D": -1.0, "\u26A0": -1.0, "\U0001F921": -1.0, "\U0001F4A9": -1.5,
}
_NEGATORS = frozenset({
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "without", "hardly", "barely", "cannot", "cant", "dont", "doesnt",
    "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt",
    "shouldnt", "couldnt", "aint", "fails", "failed", "unable",
})
_BOOST = {
    "very": 1.3, "extremely": 1.5, "massive": 1.5, "huge": 1.4, "big": 1.2,
    "really": 1.2, "super": 1.3, "mega": 1.4, "insane": 1.4, "sharp": 1.3,
    "sharply": 1.3, "slightly": 0.6, "somewhat": 0.7, "minor": 0.7,
    "modest": 0.7, "modestly": 0.7, "marginally": 0.6, "small": 0.8,
}
_ACRONYMS = frozenset({"ath", "lfg", "wagmi", "ngmi", "hodl", "fomo", "fud", "rekt"})

_LEX: Dict[str, float] = {**_BULL_WORDS, **{k: -v for k, v in _BEAR_WORDS.items()},
                          **_GIVEBACK}
for _p, _w in _PHRASES.items():
    _LEX[_p.replace(" ", "_")] = _w
_PHRASE_RE = re.compile(
    r"\b(" + "|".join(re.escape(p).replace(r"\ ", r"\s+")
                      for p in sorted(_PHRASES, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_$']+")
_BULL_T = 0.2  # a text scoring at or above this counts as bullish (below -0.2 bearish)


def _negates(tokens: Sequence[str], j: int) -> bool:
    """Whether ``tokens[j]`` negates what follows. "no" before a number is a
    rank ("the No. 1 cryptocurrency"), not a negation."""
    if tokens[j] not in _NEGATORS:
        return False
    return not (tokens[j] == "no" and j + 1 < len(tokens) and tokens[j + 1][:1].isdigit())


def score_text(text: str) -> float:
    """Lexicon tone of ``text`` in -1 (bearish) .. +1 (bullish). An ESTIMATE."""
    if not text:
        return 0.0
    raw = text.replace("\u2019", "'")
    total = sum(w * raw.count(e) for e, w in _EMOJI.items())
    flat = re.sub(r"[-\u2013\u2014/]", " ", raw)
    flat = _GIVEBACK_RE.sub(
        lambda m: " gains_pared " if m.group(1) else " gains_erased ", flat)
    joined = _PHRASE_RE.sub(lambda m: "_".join(m.group(1).split()), flat)
    # Case is kept until here so an emphasised word ("CRASH") can count more.
    cased = _TOKEN_RE.findall(joined)
    tokens = [t.lower().replace("'", "") for t in cased]
    all_caps = flat.upper() == flat
    but_at = tokens.index("but") if "but" in tokens else -1
    for i, tok in enumerate(tokens):
        weight = _LEX.get(tok)
        if weight is None:
            continue
        if i and tokens[i - 1] in _BOOST:
            weight *= _BOOST[tokens[i - 1]]
        if any(_negates(tokens, j) for j in range(max(0, i - 3), i)):
            weight *= -0.75
        if (not all_caps and tok not in _ACRONYMS and "_" not in tok
                and len(cased[i]) >= 4 and cased[i].isupper()):
            weight *= 1.25
        if but_at >= 0:
            weight *= 1.5 if i > but_at else 0.5 if i < but_at else 1.0
        total += weight
    if raw.rstrip().endswith("?"):
        total *= 0.6
    return round(total / math.sqrt(total * total + 15.0), 3)


def _label(score: float) -> str:
    return "bullish" if score >= _BULL_T else "bearish" if score <= -_BULL_T else "neutral"


def _tone_stats(scores: Sequence[float]) -> Dict[str, Any]:
    n = len(scores)
    if not n:
        return {"items": 0}
    bull = sum(1 for s in scores if s >= _BULL_T)
    bear = sum(1 for s in scores if s <= -_BULL_T)
    return {
        "items": n,
        "mean_score": round(sum(scores) / n, 3),
        "bullish_share": round(bull / n, 2),
        "bearish_share": round(bear / n, 2),
    }


# ── Symbols and mentions ──────────────────────────────────────────────────────

def base_asset(symbol: Optional[str]) -> Optional[str]:
    """``btc``, ``BTCUSDT``, ``BINANCE:BTCUSDT.P`` and ``BTC-USD`` all give BTC."""
    if symbol is None:
        return None
    raw = str(symbol).strip().upper()
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    if raw.endswith(".P"):
        raw = raw[:-2]
    code = re.sub(r"[/\-_ ]", "", raw)
    for quote in _QUOTES:
        if code.endswith(quote) and len(code) > len(quote) + 1:
            code = code[: -len(quote)]
            break
    return code


def _mention_re(sym: str) -> "re.Pattern[str]":
    name, words = _COINS.get(sym, (sym, ()))
    parts = [r"(?-i:\b" + re.escape(sym) + r"\b)", r"\$" + re.escape(sym) + r"\b"]
    parts += [r"\b" + re.escape(w) + r"\b" for w in words]
    if name != sym and name.lower() not in words:
        # The coin's own name, capitalised as written: Google is asked for
        # "Sui crypto", and its headlines say "Sui", not "SUI". Case-sensitive
        # so "optimism" or "cosmos" in passing does not count.
        parts.append(r"(?-i:\b" + re.escape(name) + r"\b)")
    return re.compile("|".join(parts), re.IGNORECASE)


def _google_query(sym: str) -> str:
    name = _COINS.get(sym, (sym, ()))[0]
    term = {"BTC": "bitcoin", "ETH": "ethereum"}.get(sym, f"{name} crypto")
    return f"{term} when:2d"


# ── Fetching: cache, stale fallback, per-host backoff ─────────────────────────

class _Refused(Exception):
    """A source said no or answered in a shape we cannot read."""

    def __init__(self, reason: str, backoff_s: float, per_host: bool = True):
        super().__init__(reason)
        self.reason = reason
        self.backoff_s = backoff_s
        self.per_host = per_host


@dataclass
class _Got:
    status: str  # "ok", "stale" or "unavailable"
    data: Any = None
    age_s: float = 0.0
    reason: Optional[str] = None


_cache: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
_absent: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()
_cache_lock = Lock()
# One request per URL at a time. Two calls for the same coin at once would
# otherwise both ask Google News, which answers the second with 429, and the
# backoff that follows costs every coin its Google News. A caller that finds
# a fetch of its URL under way waits for it, then takes its answer, or its
# failure and backoff, from the cache. url -> [lock, callers holding or
# waiting]; guarded by _cache_lock. An entry goes when its last caller
# leaves, so the map never holds more URLs than there are callers.
_inflight: Dict[str, List[Any]] = {}
_backoff: Dict[str, Dict[str, Any]] = {}
_backoff_lock = Lock()
# StockTwits messages-per-hour readings, per coin, so a later call has a
# baseline to compare against. In memory only: it restarts with the server.
_history: "OrderedDict[str, deque]" = OrderedDict()
_history_lock = Lock()
_HISTORY_COINS = 64


def _http_get(url: str) -> bytes:
    """One GET with the generic User-Agent. Tests replace this."""
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA,
        "Accept": "application/json, application/rss+xml, application/xml;q=0.9, */*;q=0.5",
    })
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - fixed https hosts
        return resp.read(_MAX_BODY)


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def _retry_after(exc: urllib.error.HTTPError) -> Optional[float]:
    try:
        return float((exc.headers or {}).get("Retry-After"))
    except (TypeError, ValueError):
        return None


def _classify_failure(exc: BaseException, fails: int) -> _Refused:
    if isinstance(exc, _Refused):
        return exc
    growing = min(60.0 * (2 ** max(0, fails - 1)), 1800.0)
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 429:
            return _Refused("rate limited (HTTP 429)", max(_retry_after(exc) or 0.0, 900.0))
        if exc.code in (401, 403):
            return _Refused(f"refused anonymous access (HTTP {exc.code})", 3600.0)
        if exc.code == 404:
            return _Refused("not found (HTTP 404)", 0.0, per_host=False)
        return _Refused(f"HTTP {exc.code}", growing)
    if isinstance(exc, (TimeoutError,)) or "timed out" in str(exc).lower():
        return _Refused("timed out", growing)
    if isinstance(exc, urllib.error.URLError):
        return _Refused(f"network error: {str(exc.reason)[:60]}", growing)
    if isinstance(exc, (ValueError, ET.ParseError, KeyError, TypeError, AttributeError)):
        return _Refused("unexpected response format", 600.0)
    return _Refused(f"{type(exc).__name__}: {str(exc)[:60]}", growing)


@contextmanager
def _one_request_at_a_time(url: str) -> Iterator[None]:
    with _cache_lock:
        entry = _inflight.get(url)
        if entry is None:
            entry = _inflight[url] = [Lock(), 0]
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _cache_lock:
            entry[1] -= 1
            if not entry[1]:
                del _inflight[url]


def _fresh(url: str, kind: str, now: float) -> Tuple[Optional[Tuple[float, Any]], Optional[_Got]]:
    """The cached copy of ``url``, and an answer from it if it is fresh."""
    with _cache_lock:
        hit = _cache.get(url)
        if hit is not None:
            _cache.move_to_end(url)
    if hit is not None and now - hit[0] <= _TTL[kind]:
        return hit, _Got("ok", hit[1], now - hit[0])
    return hit, None


def _fetch(url: str, kind: str, parse: Callable[[bytes], Any],
           now: Optional[float] = None) -> _Got:
    """Cached GET + parse. Never raises: a failure comes back as a status."""
    now = time.time() if now is None else now
    _hit, got = _fresh(url, kind, now)
    if got is not None:
        return got
    with _one_request_at_a_time(url):
        # Look again: a caller ahead of us may have fetched this URL, or
        # failed and set a backoff, while we waited.
        return _fetch_unshared(url, kind, parse, now)


def _fetch_unshared(url: str, kind: str, parse: Callable[[bytes], Any], now: float) -> _Got:
    hit, got = _fresh(url, kind, now)
    if got is not None:
        return got
    with _cache_lock:
        absent = _absent.get(url)
    if absent is not None and now < absent[0]:
        return _Got("unavailable", None, 0.0, absent[1])
    host = _host(url)
    with _backoff_lock:
        state = dict(_backoff.get(host) or {})
    if now < state.get("until", 0.0):
        wait_min = max(1, int((state["until"] - now) / 60))
        reason = f"{state.get('reason')}; next try in {wait_min} min"
        return _stale_or_unavailable(hit, now, reason)
    try:
        data = parse(_http_get(url))
    except Exception as exc:  # noqa: BLE001 - every failure becomes a status
        refused = _classify_failure(exc, state.get("fails", 0) + 1)
        if not refused.per_host:
            # A 404 is about this URL (a coin StockTwits does not list), not
            # the host: remember it for a TTL instead of asking every call.
            with _cache_lock:
                _absent[url] = (now + _TTL[kind], refused.reason)
                while len(_absent) > _CACHE_MAX:
                    _absent.popitem(last=False)
        elif refused.backoff_s > 0:
            with _backoff_lock:
                prev = _backoff.get(host) or {}
                _backoff[host] = {"until": now + refused.backoff_s,
                                  "fails": prev.get("fails", 0) + 1,
                                  "reason": refused.reason}
        return _stale_or_unavailable(hit, now, refused.reason)
    with _backoff_lock:
        _backoff.pop(host, None)
    with _cache_lock:
        _cache[url] = (now, data)
        _cache.move_to_end(url)
        for key in [k for k, (at, _d) in _cache.items() if now - at > _STALE_MAX_S]:
            del _cache[key]
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return _Got("ok", data, 0.0)


def _stale_or_unavailable(hit, now: float, reason: str) -> _Got:
    if hit is not None and now - hit[0] <= _STALE_MAX_S:
        return _Got("stale", hit[1], now - hit[0], reason)
    return _Got("unavailable", None, 0.0, reason)


# ── Parsers ───────────────────────────────────────────────────────────────────

_ATOM = "{http://www.w3.org/2005/Atom}"


def _clean(text: Optional[str]) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def _ts_rfc822(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return _ts_iso(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _ts_iso(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def parse_feed(raw: bytes) -> List[Dict[str, Any]]:
    """RSS 2.0 or Atom to ``[{title, ts, cats, publisher}]``."""
    head = raw[:4096].decode("utf-8", "replace")
    if "<!ENTITY" in head:
        raise ValueError("feed declares entities")
    root = ET.fromstring(raw)
    out: List[Dict[str, Any]] = []
    items = root.findall(".//item")
    if items:
        for it in items:
            title = _clean(it.findtext("title"))
            publisher = _clean(it.findtext("source")) or None
            if publisher and title.endswith(" - " + publisher):
                title = title[: -len(publisher) - 3].rstrip()
            out.append({
                "title": title,
                "ts": _ts_rfc822(it.findtext("pubDate")),
                "cats": [_clean(c.text) for c in it.findall("category") if c.text][:8],
                "publisher": publisher,
            })
    else:
        for it in root.findall(f"{_ATOM}entry"):
            out.append({
                "title": _clean(it.findtext(f"{_ATOM}title")),
                "ts": _ts_iso(it.findtext(f"{_ATOM}published")
                              or it.findtext(f"{_ATOM}updated")),
                "cats": [c.get("term") for c in it.findall(f"{_ATOM}category")
                         if c.get("term")][:8],
                "publisher": None,
            })
    if root.tag not in ("rss", f"{_ATOM}feed") and not out:
        raise ValueError("not an RSS or Atom document")
    return [i for i in out if i["title"]]


def parse_stocktwits(raw: bytes) -> List[Dict[str, Any]]:
    """Messages to ``[{ts, label, text}]``; the label is the author's own tag."""
    payload = json.loads(raw.decode("utf-8"))
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("no messages list")
    out = []
    for m in messages:
        sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic")
        out.append({
            "ts": _ts_iso(m.get("created_at")),
            "label": sent if sent in ("Bullish", "Bearish") else None,
            # Kept only to score; a message body is never returned.
            "text": str(m.get("body") or "")[:400],
        })
    return out


def parse_reddit(raw: bytes) -> List[Dict[str, Any]]:
    """A listing to ``[{title, ts, ups, comments, sub, pinned}]``. No authors."""
    payload = json.loads(raw.decode("utf-8"))
    children = (payload.get("data") or {}).get("children")
    if not isinstance(children, list):
        raise ValueError("no listing")
    out = []
    for child in children:
        d = child.get("data") or {}
        if d.get("over_18"):
            continue
        out.append({
            "title": _clean(d.get("title")),
            "ts": float(d.get("created_utc") or 0.0) or None,
            "ups": int(d.get("score") or 0),
            "comments": int(d.get("num_comments") or 0),
            "sub": d.get("subreddit"),
            "pinned": bool(d.get("stickied")),
        })
    return out


# ── Shared helpers ────────────────────────────────────────────────────────────

_USER_RE = re.compile(r"(?:\bu/|@)[A-Za-z0-9_\-]{2,}")


def _title(text: str, width: int) -> str:
    text = _USER_RE.sub("[user]", text)
    return text if len(text) <= width else text[: width - 1].rstrip() + "\u2026"


def _age_h(ts: Optional[float], now: float) -> Optional[float]:
    return None if ts is None else round(max(0.0, now - ts) / 3600.0, 1)


_STOP = frozenset("a an the of to in on for and or as at by is are be with from "
                  "its it this that after over into new says report".split())


def _norm_tokens(title: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOP)


def _dedupe(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Same story across feeds merges into its first copy, which lists the
    other sources in ``also``. Returns (kept, merged_count)."""
    kept: List[Tuple[frozenset, Dict[str, Any]]] = []
    merged = 0
    for item in items:
        toks = _norm_tokens(item["title"])
        for k_toks, k_item in kept:
            union = len(toks | k_toks)
            if union and (toks == k_toks or (
                    min(len(toks), len(k_toks)) >= 4
                    and len(toks & k_toks) / union >= 0.75)):
                if item["source"] != k_item["source"] and item["source"] not in k_item["also"]:
                    k_item["also"].append(item["source"])
                merged += 1
                break
        else:
            item = {**item, "also": []}
            kept.append((toks, item))
    return [k for _t, k in kept], merged


def _unavailable(name: str, got: _Got) -> Dict[str, str]:
    return {"source": name, "reason": got.reason or "unavailable"}


def _status(got: _Got) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": got.status}
    if got.status == "stale":
        out["stale_min"] = int(got.age_s / 60)
        out["reason"] = got.reason
    return out


# ── News feeds ────────────────────────────────────────────────────────────────

def _news_items(sym: Optional[str], now: float, include_google: bool
                ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, str]], List[Dict[str, Any]]]:
    """Fetch the curated feeds (and Google News for a coin) in parallel.

    Returns (items, per-feed status, unavailable, all curated items) where
    items carry title, ts, source and whether they came from Google News.
    """
    jobs: List[Tuple[str, str, str]] = [(name, url, "rss") for name, url in _NEWS_FEEDS]
    if include_google and sym:
        q = urllib.parse.quote_plus(_google_query(sym))
        jobs.append(("Google News", _GOOGLE_NEWS.format(q=q), "google"))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(lambda j: (j, _fetch(j[1], j[2], parse_feed, now)), jobs))
    status: Dict[str, Any] = {}
    unavailable: List[Dict[str, str]] = []
    items: List[Dict[str, Any]] = []
    curated: List[Dict[str, Any]] = []
    for (name, _url, kind), got in results:
        status[name] = got.status if got.status != "stale" else f"stale {int(got.age_s / 60)} min"
        if got.data is None:
            unavailable.append(_unavailable(name, got))
            continue
        for it in got.data:
            row = {"title": it["title"], "ts": it["ts"], "cats": it.get("cats") or [],
                   "source": (it.get("publisher") or "Google News") if kind == "google" else name,
                   "google": kind == "google"}
            items.append(row)
            if kind == "rss":
                curated.append(row)
    return items, status, unavailable, curated


def _mentions(item: Dict[str, Any], pattern: "re.Pattern[str]") -> bool:
    return bool(pattern.search(item["title"])) or any(pattern.search(c) for c in item["cats"])


# ── crypto_headlines ──────────────────────────────────────────────────────────

def crypto_headlines(symbol: Optional[str] = None, hours: float = 24, limit: int = 10,
                     now: Optional[float] = None) -> dict:
    """Recent crypto headlines from public RSS feeds, each with a lexicon score.

    Titles only, no links or article text: links are long and an agent paying
    per token rarely needs them.

    Args:
        symbol: Keep only headlines naming this coin (BTC, sol, ETHUSDT). None
            for all crypto headlines; a coin also adds a Google News search.
        hours:  Look-back window, 1-168.
        limit:  Headlines to return, 1-30 (the tally covers every match).
    """
    if not 1 <= float(hours) <= 168:
        return make_error(ErrorCode.INVALID_PARAMETER, f"hours must be 1-168, got {hours}")
    if not 1 <= int(limit) <= 30:
        return make_error(ErrorCode.INVALID_PARAMETER, f"limit must be 1-30, got {limit}")
    sym = base_asset(symbol) if symbol not in (None, "") else None
    if sym is not None and not (sym.isalnum() and 1 <= len(sym) <= 15):
        return make_error(ErrorCode.INVALID_PARAMETER, f"not a coin symbol: {symbol!r}")
    now = time.time() if now is None else now
    items, status, unavailable, _curated = _news_items(sym, now, include_google=sym is not None)
    if not items and len(unavailable) == len(status):
        return make_error(ErrorCode.UPSTREAM_ERROR, "No news feed answered",
                          unavailable_sources=unavailable, retryable=True)
    cutoff = now - float(hours) * 3600.0
    pattern = _mention_re(sym) if sym else None
    # A Google News search hit must name the coin too: the search also
    # returns stories that only match in the body or a related term.
    picked = [i for i in items if i["ts"] is not None and i["ts"] >= cutoff
              and (pattern is None or _mentions(i, pattern))]
    # Curated feeds first, so a story they carry keeps their name over a
    # Google News republication of it.
    picked.sort(key=lambda i: (i["google"], -(i["ts"] or 0)))
    unique, merged = _dedupe(picked)
    unique.sort(key=lambda i: -(i["ts"] or 0))
    rows = []
    scores = []
    for it in unique:
        s = score_text(it["title"])
        scores.append(s)
        row = {"title": _title(it["title"], 120), "source": it["source"],
               "age_h": _age_h(it["ts"], now), "score": s}
        if it["also"]:
            row["also_in"] = it["also"][:4]
        rows.append(row)
    tone = _tone_stats(scores)
    tilt = (tone.get("bullish_share", 0) - tone.get("bearish_share", 0)) if scores else 0.0
    tally = {
        "headlines": len(rows),
        "bullish": sum(1 for s in scores if s >= _BULL_T),
        "bearish": sum(1 for s in scores if s <= -_BULL_T),
        "neutral": sum(1 for s in scores if -_BULL_T < s < _BULL_T),
        "mean_score": tone.get("mean_score"),
        "lean": ("no headlines" if not scores else "leans bullish" if tilt >= 0.15
                 else "leans bearish" if tilt <= -0.15 else "balanced"),
    }
    out: Dict[str, Any] = {
        "symbol": sym,
        "hours": hours,
        "tally": tally,
        "headlines": rows[: int(limit)],
        "duplicates_merged": merged,
        "sources": status,
        "unavailable_sources": unavailable,
        "as_of": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
        "note": ("Scores are lexicon estimates of headline tone (-1..+1), not "
                 "forecasts. Titles only. No X/Twitter (its terms forbid scraping)."),
    }
    oldest = [min((i["ts"] for i in items if i["source"] == name and i["ts"]), default=None)
              for name, _u in _NEWS_FEEDS]
    reach = [now - o for o in oldest if o is not None]
    if reach and float(hours) * 3600.0 > max(reach):
        out["coverage_note"] = (f"The feeds only reach back about "
                                f"{int(max(reach) / 3600)} h, less than the window asked.")
    return out


# ── social_sentiment ──────────────────────────────────────────────────────────

def _stocktwits(sym: str, now: float) -> Tuple[_Got, Optional[Dict[str, Any]]]:
    got = _fetch(_STOCKTWITS.format(sym=urllib.parse.quote(sym)), "stocktwits",
                 parse_stocktwits, now)
    if got.data is None:
        return got, None
    msgs = [m for m in got.data if m["ts"] is not None]
    if not msgs:
        return _Got("unavailable", None, reason="no messages in the stream"), None
    bull = sum(1 for m in msgs if m["label"] == "Bullish")
    bear = sum(1 for m in msgs if m["label"] == "Bearish")
    newest = max(m["ts"] for m in msgs)
    oldest = min(m["ts"] for m in msgs)
    span_h = (newest - oldest) / 3600.0
    # Messages stamped in the same second give no span to divide by.
    per_hour = round((len(msgs) - 1) / span_h, 1) if len(msgs) > 1 and span_h > 0 else None
    labelled = bull + bear
    out: Dict[str, Any] = {
        **_status(got),
        "messages": len(msgs),
        "span_h": round(span_h, 2),
        "labelled": labelled,
        "bull_share_labelled": round(bull / labelled, 2) if labelled else None,
        "lexicon": {k: v for k, v in _tone_stats([score_text(m["text"]) for m in msgs]).items()
                    if k != "items"},
        "per_hour": per_hour,
    }
    fetched_at = now - got.age_s
    baseline = _baseline(sym, fetched_at, per_hour)
    out["baseline_per_hour"] = baseline
    out["attention_ratio"] = (round(per_hour / baseline, 2)
                              if baseline and per_hour is not None else None)
    tilt = (bull - bear) / labelled if labelled >= 5 else None
    if tilt is None and len(msgs) >= 5:
        tilt = out["lexicon"]["bullish_share"] - out["lexicon"]["bearish_share"]
    out["_tilt"] = tilt
    out["_bull"], out["_bear"] = bull, bear
    return got, out


def _baseline(sym: str, fetched_at: float, per_hour: Optional[float]) -> Optional[float]:
    """Median messages/hour of this coin's earlier readings (30 min to 7 days
    old, at least three), then record this one."""
    with _history_lock:
        hist = _history.get(sym)
        if hist is None:
            hist = _history[sym] = deque(maxlen=200)
            while len(_history) > _HISTORY_COINS:
                _history.popitem(last=False)
        _history.move_to_end(sym)
        earlier = [r for at, r in hist if 1800.0 <= fetched_at - at <= 7 * 86400.0]
        if per_hour is not None and not any(at == fetched_at for at, _r in hist):
            hist.append((fetched_at, per_hour))
    return round(median(earlier), 1) if len(earlier) >= 3 else None


def _reddit(sym: str, now: float, pattern: "re.Pattern[str]"
            ) -> Tuple[List[Tuple[str, _Got]], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """The coin's subreddit (hot) and r/CryptoCurrency (new), one after the
    other so the host sees two spaced requests, not a burst."""
    own = _COIN_SUBS.get(sym)
    plan = [(own, "hot", 50, False)] if own else [("CryptoMarkets", "new", 100, True)]
    plan.append(("CryptoCurrency", "new", 100, True))
    gots: List[Tuple[str, _Got]] = []
    posts: List[Dict[str, Any]] = []
    new_listing: List[Dict[str, Any]] = []
    for sub, listing, limit, must_mention in plan:
        got = _fetch(_REDDIT.format(sub=sub, listing=listing, limit=limit), "reddit",
                     parse_reddit, now)
        gots.append((f"r/{sub}", got))
        if got.data is None:
            if (got.reason or "").startswith(("refused", "rate limited")):
                break  # the host said no; do not knock again in this call
            continue
        for p in got.data:
            if p["pinned"] or p["ts"] is None:
                continue
            if sub == "CryptoCurrency":
                new_listing.append(p)
            if must_mention and not pattern.search(p["title"]):
                continue
            if now - p["ts"] <= 48 * 3600.0:
                posts.append({**p, "source": f"r/{sub}"})
    if not any(g.data is not None for _n, g in gots):
        return gots, None, []
    scores = [score_text(p["title"]) for p in posts]
    tone = _tone_stats(scores)
    out: Dict[str, Any] = {
        "status": "stale" if any(g.status == "stale" for _n, g in gots) else "ok",
        "subreddits": [n for n, g in gots if g.data is not None],
        **tone,
    }
    out.update(_share_attention(new_listing, pattern, now, recent_h=6.0, min_before=20))
    out["_tilt"] = (tone["bullish_share"] - tone["bearish_share"]) if tone["items"] >= 5 else None
    return gots, out, posts


def _share_attention(rows: List[Dict[str, Any]], pattern: "re.Pattern[str]", now: float,
                     recent_h: float, min_before: int) -> Dict[str, Any]:
    """Share of all items that name the coin, recent window vs older items.
    A share is independent of how fast a feed publishes."""
    recent = [r for r in rows if r["ts"] and now - r["ts"] <= recent_h * 3600.0]
    before = [r for r in rows if r["ts"] and now - r["ts"] > recent_h * 3600.0]
    hit_recent = sum(1 for r in recent if _mentions({"cats": r.get("cats") or [], **r}, pattern))
    hit_before = sum(1 for r in before if _mentions({"cats": r.get("cats") or [], **r}, pattern))
    share_now = round(hit_recent / len(recent), 3) if recent else None
    share_before = round(hit_before / len(before), 3) if len(before) >= min_before else None
    return {
        f"mentions_{int(recent_h)}h": hit_recent,
        "per_hour": round(hit_recent / recent_h, 2),
        "share_now": share_now,
        "share_before": share_before,
        "attention_ratio": (round(share_now / share_before, 2)
                            if share_now is not None and share_before else None),
    }


def _fear_greed_reading() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        from tradingview_mcp.core.services.sentiment_index_service import get_fear_greed
        res = get_fear_greed(1)
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}"
    cur = res.get("current") if isinstance(res, dict) else None
    if not cur:
        return None, ((res.get("error") or {}).get("message") if isinstance(res, dict) else None) \
            or "no reading"
    return {"value": cur.get("value"), "label": cur.get("classification")}, None


def _tone_word(tilt: Optional[float]) -> str:
    if tilt is None:
        return "too few to read"
    return "positive" if tilt >= 0.15 else "negative" if tilt <= -0.15 else "neutral"


def social_sentiment(symbol: str = "BTC", now: Optional[float] = None) -> dict:
    """Crowd and press tone for one coin from keyless public sources.

    Args:
        symbol: The coin (BTC, eth, SOLUSDT).
    """
    sym = base_asset(symbol)
    if not sym or not sym.isalnum() or len(sym) > 15:
        return make_error(ErrorCode.INVALID_PARAMETER, f"not a coin symbol: {symbol!r}")
    now = time.time() if now is None else now
    pattern = _mention_re(sym)

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_st = pool.submit(_stocktwits, sym, now)
        f_rd = pool.submit(_reddit, sym, now, pattern)
        f_news = pool.submit(_news_items, sym, now, True)
        f_fg = pool.submit(_fear_greed_reading)
        st_got, st = f_st.result()
        rd_gots, rd, rd_posts = f_rd.result()
        items, feed_status, feed_unavailable, curated = f_news.result()
        fear_greed, fg_err = f_fg.result()

    unavailable: List[Dict[str, str]] = []
    sources: Dict[str, Any] = {}

    if st is None:
        unavailable.append(_unavailable("stocktwits", st_got))
        sources["stocktwits"] = {"status": "unavailable"}
    else:
        sources["stocktwits"] = st
    if rd is None:
        reason = "; ".join(f"{n}: {g.reason}" for n, g in rd_gots if g.reason)
        unavailable.append({"source": "reddit", "reason": reason or "unavailable"})
        sources["reddit"] = {"status": "unavailable"}
    else:
        sources["reddit"] = rd
        for n, g in rd_gots:
            if g.data is None:
                unavailable.append(_unavailable(n, g))

    # News: curated feeds and Google News scored separately; the curated
    # set also gives the attention share.
    day = 24 * 3600.0
    # One story in two feeds is one headline, not two votes.
    cur_hits, _merged = _dedupe(
        [i for i in curated if i["ts"] and now - i["ts"] <= day and _mentions(i, pattern)])
    google_all = [i for i in items if i["google"] and i["ts"]]
    # Google's search also returns stories that never name the coin; they
    # are counted as off_topic, not scored or counted as attention.
    google = [i for i in google_all if _mentions(i, pattern)]
    feeds_up = [n for n, s in feed_status.items() if n != "Google News" and s != "unavailable"]
    for u in feed_unavailable:
        unavailable.append({"source": u["source"], "reason": u["reason"]})
    if feeds_up:
        tone = _tone_stats([score_text(i["title"]) for i in cur_hits])
        fresh = any(feed_status[n] == "ok" for n in feeds_up)
        news = {"status": "ok" if fresh else "stale", "feeds": len(feeds_up), **tone}
        news.update({k: v for k, v in _share_attention(
            curated, pattern, now, recent_h=24.0, min_before=10).items()
            if k != "per_hour"})
        news["_tilt"] = ((tone["bullish_share"] - tone["bearish_share"])
                         if tone["items"] >= 3 else None)
        sources["news"] = news
    else:
        sources["news"] = {"status": "unavailable"}
    if feed_status.get("Google News", "unavailable") != "unavailable":
        g24 = [i for i in google if now - i["ts"] <= day]
        g_prev = [i for i in google if day < now - i["ts"] <= 2 * day]
        tone = _tone_stats([score_text(i["title"]) for i in g24])
        # The feed stops near 100 items: past that, counts are a floor.
        capped = len(google_all) >= 95
        sources["google_news"] = {
            "status": "ok" if not str(feed_status["Google News"]).startswith("stale") else "stale",
            **tone,
            "previous_24h": len(g_prev),
            "off_topic": sum(1 for i in google_all
                             if now - i["ts"] <= 2 * day and not _mentions(i, pattern)),
            "attention_ratio": (round(len(g24) / len(g_prev), 2)
                                if len(g_prev) >= 3 and not capped else None),
            **({"capped": True} if capped else {}),
            "_tilt": (tone["bullish_share"] - tone["bearish_share"]) if tone["items"] >= 3 else None,
        }
    else:
        sources["google_news"] = {"status": "unavailable"}

    crowd_up = [k for k in ("stocktwits", "reddit", "news", "google_news")
                if sources[k]["status"] != "unavailable"]
    if not crowd_up:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          f"No sentiment source answered for {sym}",
                          unavailable_sources=unavailable, retryable=True)

    weights = {"stocktwits": 1.0, "reddit": 1.0, "news": 0.7, "google_news": 0.5}
    tilts = {k: sources[k].get("_tilt") for k in crowd_up if sources[k].get("_tilt") is not None}
    if tilts:
        overall = sum(weights[k] * t for k, t in tilts.items()) / sum(weights[k] for k in tilts)
        overall = round(overall, 2)
    else:
        overall = None
    if overall is None:
        read = "quiet"
    elif tilts and max(tilts.values()) >= 0.25 and min(tilts.values()) <= -0.25:
        read = "mixed"
    elif overall >= 0.15:
        read = "bullish"
    elif overall <= -0.15:
        read = "bearish"
    else:
        read = "mixed"

    parts = []
    if st is not None:
        span = (f"{int(round(st['span_h'] * 60))} min" if st["span_h"] < 2
                else f"{st['span_h']:.0f} h")
        parts.append(f"StockTwits {st['_bull']} bull / {st['_bear']} bear tags in {span}")
    if rd is not None:
        parts.append(f"Reddit {rd['items']} posts, {_tone_word(rd.get('_tilt'))}")
    if "items" in sources["news"]:
        parts.append(f"news {sources['news']['items']} headlines, "
                     f"{_tone_word(sources['news'].get('_tilt'))}")
    gn = sources["google_news"]
    if "items" in gn:
        count = (f"{gn['items']}+ (capped)" if gn.get("capped") and gn["items"]
                 else f"{gn['items']}")
        parts.append(f"Google News {count}, {_tone_word(gn.get('_tilt'))}")
    missing = [u["source"] for u in unavailable if u["source"] in ("stocktwits", "reddit")]
    summary = f"{read}: " + "; ".join(parts) + (
        f"; {', '.join(missing)} unavailable" if missing else "")

    contrarian = _contrarian(st, overall, len(tilts), fear_greed, read)
    if fg_err:
        unavailable.append({"source": "fear_greed", "reason": fg_err[:80]})

    top = _top_items(rd_posts, items, pattern, now)
    for src in sources.values():
        for key in [k for k in src if k.startswith("_")]:
            del src[key]

    out: Dict[str, Any] = {
        "symbol": sym,
        "read": read,
        "tilt": overall,
        "summary": summary,
    }
    if contrarian:
        out["contrarian_note"] = contrarian
    out.update({
        "fear_greed": fear_greed,
        "sources": sources,
        "top_items": top,
        "unavailable_sources": unavailable,
        "method": {
            "measured": "StockTwits author tags (bull_share_labelled), counts, "
                        "upvotes, comments, timestamps",
            "estimated": "lexicon scores of titles and messages (-1..+1), "
                         "tilt (bullish minus bearish share, -1..+1) and read",
        },
        "as_of": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
        "note": ("No X/Twitter (its terms forbid scraping). Crowd sentiment is "
                 "often contrarian: a one-sided crowd is a warning, not a signal."),
    })
    return out


_CONTRARIAN_TAIL = {
    "bullish": "a crowded long often precedes a pullback; treat it as a risk "
               "flag, not a buy signal",
    "bearish": "crowd capitulation often comes near local lows; treat it as "
               "squeeze risk, not a sell signal",
}


def _contrarian(st: Optional[Dict[str, Any]], overall: Optional[float], n_sources: int,
                fear_greed: Optional[Dict[str, Any]], read: str) -> Optional[str]:
    """A note when the crowd here, or Fear & Greed, is extremely one-sided."""
    side = None
    why = []
    if st and st.get("labelled", 0) >= 10 and st.get("bull_share_labelled") is not None:
        share = st["bull_share_labelled"]
        if share >= 0.8:
            side = "bullish"
            why.append(f"{int(round(share * 100))}% of tagged StockTwits posts bullish")
        elif share <= 0.2:
            side = "bearish"
            why.append(f"{int(round((1 - share) * 100))}% of tagged StockTwits posts bearish")
    if overall is not None and n_sources >= 2 and abs(overall) >= 0.5:
        tilt_side = "bullish" if overall > 0 else "bearish"
        if side in (None, tilt_side):
            side = tilt_side
            why.append(f"tilt {overall:+.2f} across {n_sources} sources")
    fg = (fear_greed or {}).get("value")
    fg_side = None
    if isinstance(fg, (int, float)) and (fg <= 24 or fg >= 76):
        fg_side = "bullish" if fg >= 76 else "bearish"
    fg_text = f"Fear & Greed {int(fg)} ({fear_greed.get('label')})" if fg_side else ""
    if side is not None:
        agree = f", and {fg_text} agrees" if fg_side == side else ""
        return f"Crowd one-sided {side} ({'; '.join(why)}{agree}): {_CONTRARIAN_TAIL[side]}."
    if fg_side is None:
        return None
    split = (f" The social read here is {read}, so the crowd is split."
             if read in ("bullish", "bearish") and read != fg_side else "")
    return f"{fg_text}: {_CONTRARIAN_TAIL[fg_side]}.{split}"


def _top_items(posts: List[Dict[str, Any]], items: List[Dict[str, Any]],
               pattern: "re.Pattern[str]", now: float) -> List[Dict[str, Any]]:
    """Up to three Reddit posts by upvotes + 2x comments, then coin headlines
    from the last day by how many outlets carried them, to five in all."""
    out: List[Dict[str, Any]] = []
    for p in sorted(posts, key=lambda p: p["ups"] + 2 * p["comments"], reverse=True)[:3]:
        out.append({"title": _title(p["title"], 100), "source": p["source"],
                    "age_h": _age_h(p["ts"], now), "score": score_text(p["title"]),
                    "upvotes": p["ups"], "comments": p["comments"]})
    news = [i for i in items if i["ts"] and now - i["ts"] <= 86400.0
            and _mentions(i, pattern)]
    news.sort(key=lambda i: (i["google"], -(i["ts"] or 0)))
    unique, _merged = _dedupe(news)
    unique.sort(key=lambda i: (-len(i["also"]), -(i["ts"] or 0)))
    for it in unique[: 5 - len(out)]:
        out.append({"title": _title(it["title"], 100), "source": it["source"],
                    "age_h": _age_h(it["ts"], now), "score": score_text(it["title"]),
                    "outlets": 1 + len(it["also"])})
    return out
