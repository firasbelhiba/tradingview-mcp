"""
Ready-made strategies for arena agents.

Each is written as standing instructions for a Claude agent and names the
tools it should lean on. They are starting points to compare against each
other and against holding BTC, not recommendations: the arena exists to find
out which, if any, earns its keep.

Each runs as often as the candles it decides on close, and no more: a run
that sees no new closed candle costs the same and has nothing new to act on.
Intervals of whole hours are timed just after each UTC candle close.
"""
from __future__ import annotations

from typing import Dict, List

TEMPLATES: Dict[str, Dict[str, object]] = {
    "trend": {
        "title": "Trend follower",
        "every_minutes": 240,
        "why": "Decides on 4h and 1d closes, so it runs after each 4h close.",
        "strategy": (
            "Trade with the trend on BTC, ETH and SOL, plus at most one coin "
            "that relative_strength ranks as a leader against BTC. Only trade a "
            "coin whose market_regime is 'trending up' on both 4h and 1d (longs) "
            "or 'trending down' on both (shorts, futures only). Enter on a "
            "pullback toward the 4h EMA 20 or EMA 50 that holds, not on an "
            "extended candle. Stop beyond the last 4h swing, at least 1.5 ATR "
            "away. First target at 2R; after that, trail the stop under each new "
            "4h higher low. Exit when the 4h regime stops trending. Risk 1% per "
            "trade, at most 3 positions. In a ranging market, stay flat."
        ),
    },
    "range": {
        "title": "Range trader (mean reversion)",
        "every_minutes": 60,
        "why": "Enters on 1h closes at the edge of a range, so it runs after each 1h close.",
        "strategy": (
            "Fade the edges of ranges on BTC, ETH and SOL. Only trade a coin "
            "whose market_regime is 'ranging' on 1h and 4h; if either is "
            "trending, do not trade it and close any open trade on it. Buy when "
            "price is in the bottom 15% of its 50-bar range on 1h with RSI 14 "
            "below 30 and the order_book not heavily ask-sided; short the mirror "
            "case at the top. Target the middle of the range; stop 0.5 ATR "
            "beyond the range edge. Risk 0.75% per trade, at most 2 positions. "
            "Never average down."
        ),
    },
    "breakout": {
        "title": "Volatility breakout",
        "every_minutes": 240,
        "why": "Enters only after a 4h close beyond the range, so it runs after each 4h close.",
        "strategy": (
            "Trade breakouts out of volatility squeezes. Use squeeze_scan and "
            "market_regime (Bollinger width percentile 10 or lower on 4h) to "
            "find coiled majors and large caps. Enter only after a 4h close "
            "beyond the 50-bar range, confirmed by volume_confirmation_analysis; "
            "a wick through the level is not a breakout. Stop back inside the "
            "range, below the breakout candle's midpoint. Take half at 2R and "
            "trail the rest under 4h swing lows. If price closes back inside "
            "the range, exit. Risk 1% per trade, at most 2 positions."
        ),
    },
    "positioning": {
        "title": "Crowd fader (funding and positioning)",
        "every_minutes": 60,
        "why": "Enters on a 1h close back through the last swing, so it runs after each 1h close.",
        "strategy": (
            "Fade crowded perpetual positioning. Use funding_screener and "
            "positioning to find coins with extreme funding and one-sided long "
            "or short accounts, where open interest is rising but price has "
            "stopped making progress. Enter against the crowd only after price "
            "shows it: a failed push and a 1h close back below (for crowded "
            "longs) or above (for crowded shorts) the last swing. Tight stop "
            "beyond that failed push. Target the move that a squeeze would "
            "unwind, at least 2R. Futures only, leverage at most 3x, risk 0.75% "
            "per trade, at most 2 positions. With no extreme, do nothing."
        ),
    },
    "rotation": {
        "title": "Momentum rotation",
        "every_minutes": 240,
        "why": "Ranks coins over 1-2 weeks on daily bars; every 4h is plenty and trades stay rare.",
        "strategy": (
            "Hold the strongest coins only while the market is healthy. Each "
            "run, read market_breadth and bitcoin_market_pulse. If breadth is "
            "weak or BTC's 1d regime is trending down, hold no positions. "
            "Otherwise hold long positions in the top two coins by "
            "relative_strength against BTC over the last 1-2 weeks, among "
            "liquid large caps only, roughly equal size. Rotate out of a coin "
            "that drops out of the top five. Stops at 2 ATR on the 1d chart. "
            "Risk 1% per position. Trade rarely: do not rotate for small "
            "changes in rank."
        ),
    },
    "firas-swing": {
        "title": "Firas's swing method (BTC)",
        "every_minutes": 120,
        "why": "Reads 4h and 1d levels; every 2h catches each 4h close and a turn in RSI between them.",
        "strategy": (
            "Swing trade BTC with support and resistance, RSI 14, Fibonacci "
            "retracements and the EMA 50. Map the key supports and resistances "
            "on 4h and 1d (crypto_trade_plan, crypto_fibonacci_retracement). Go "
            "long near a support that coincides with a 0.5-0.618 retracement "
            "of the last swing, price at or above the 4h EMA 50, and RSI 14 "
            "turning up from below 40; short the mirror case at resistance "
            "below the EMA 50 with RSI turning down from above 60. Stop just "
            "beyond the level; target the next resistance or support, at least "
            "2R. Risk 1% per trade, one position at a time, and write the "
            "levels you are watching in your journal every run."
        ),
    },
}


def get(name: str) -> Dict[str, object] | None:
    return TEMPLATES.get((name or "").strip().lower())


def catalogue() -> List[Dict[str, object]]:
    return [{"template": key, "title": t["title"], "runs_every_minutes": t["every_minutes"],
             "why_this_interval": t["why"], "strategy": t["strategy"]}
            for key, t in TEMPLATES.items()]
