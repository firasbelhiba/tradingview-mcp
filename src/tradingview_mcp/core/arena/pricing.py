"""
What an agent run costs, estimated from its token counts.

Anthropic list prices in USD per million tokens, first-party API, as of
December 2026. An estimate, not an invoice: the bill is the Console's. It
exists so an agent's trading result can be read net of what it cost to run
the agent — a strategy that earns less than its API bill loses money.

Each model call is priced on its own, at the model that answered it (a
server-side fallback can hand a turn to another model). Cache writes cost
1.25x input for the 5-minute cache and 2x for the 1-hour cache. Claude Haiku
5.5 costs more on a call whose prompt (input plus cache reads and writes) is
over 100K tokens. Prices change: override any model with
TRADINGVIEW_MCP_PRICE_<MODEL> = "in,out,cache_read",
e.g. TRADINGVIEW_MCP_PRICE_CLAUDE_OPUS_5_6="4,20,0.2" (one price for every
prompt size).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

# model: (input, output, cache read). Cache reads for models without a
# published figure here use the usual 10% of input.
_PRICES = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.00),
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-opus-4-7": (5.0, 25.0, 0.50),
    "claude-opus-4-6": (5.0, 25.0, 0.50),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}

# Models whose price rises on long prompts: (prompt tokens above which the
# higher price applies, (input, output, cache read) above it). The cache read
# above the threshold is the usual 10% of that input price.
_LONG_PROMPT = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
}

_WRITE_5M = 1.25
_WRITE_1H = 2.0


def _override(model: str) -> Optional[Tuple[float, float, float]]:
    env = "TRADINGVIEW_MCP_PRICE_" + model.upper().replace("-", "_").replace(".", "_")
    raw = os.environ.get(env, "").strip()
    if raw:
        try:
            parts = [float(x) for x in raw.split(",")]
            if len(parts) == 3:
                return parts[0], parts[1], parts[2]
        except ValueError:
            pass
    return None


def prices(model: str) -> Optional[Tuple[float, float, float]]:
    return _override(model) or _PRICES.get(model)


# A model missing from the table is priced at the highest list price here, so
# the daily budget still counts it (over-counting is the safe side).
_UNKNOWN = max(_PRICES.values(), key=lambda p: p[1])


def is_known(model: str) -> bool:
    return prices(model) is not None


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             cache_read_tokens: int = 0, cache_write_tokens: int = 0,
             cache_write_1h_tokens: int = 0) -> float:
    """One call's cost. ``input_tokens`` is the uncached input only, as the
    API reports it; ``cache_write_tokens`` the 5-minute cache writes and
    ``cache_write_1h_tokens`` the 1-hour ones."""
    inp, out, read = prices(model) or _UNKNOWN
    long = None if _override(model) else _LONG_PROMPT.get(model)
    prompt = input_tokens + cache_read_tokens + cache_write_tokens + cache_write_1h_tokens
    if long and prompt > long[0]:
        inp, out, read = long[1]
    return round((input_tokens * inp + output_tokens * out + cache_read_tokens * read
                  + cache_write_tokens * inp * _WRITE_5M
                  + cache_write_1h_tokens * inp * _WRITE_1H) / 1e6, 6)
