"""
What an agent run costs, estimated from its token counts.

Anthropic list prices in USD per million tokens, first-party API, as of
December 2026. An estimate, not an invoice: the bill is the Console's. It
exists so an agent's trading result can be read net of what it cost to run
the agent — a strategy that earns less than its API bill loses money.

Cache writes are priced at 1.25x input (5-minute cache). Prices change:
override any model with TRADINGVIEW_MCP_PRICE_<MODEL> = "in,out,cache_read",
e.g. TRADINGVIEW_MCP_PRICE_CLAUDE_OPUS_5_6="4,20,0.2".
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

# model: (input, output, cache read). Cache reads for models without a
# published figure here use the usual 10% of input.
_PRICES = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 1.00),
    "claude-fable-5": (10.0, 50.0, 1.00),
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}


def prices(model: str) -> Optional[Tuple[float, float, float]]:
    env = "TRADINGVIEW_MCP_PRICE_" + model.upper().replace("-", "_").replace(".", "_")
    raw = os.environ.get(env, "").strip()
    if raw:
        try:
            parts = [float(x) for x in raw.split(",")]
            if len(parts) == 3:
                return parts[0], parts[1], parts[2]
        except ValueError:
            pass
    return _PRICES.get(model)


# A model missing from the table is priced at the highest list price here, so
# the daily budget still counts it (over-counting is the safe side).
_UNKNOWN = max(_PRICES.values(), key=lambda p: p[1])


def is_known(model: str) -> bool:
    return prices(model) is not None


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    """``input_tokens`` is the uncached input only, as the API reports it."""
    inp, out, read = prices(model) or _UNKNOWN
    return round((input_tokens * inp + output_tokens * out
                  + cache_read_tokens * read + cache_write_tokens * inp * 1.25) / 1e6, 6)
