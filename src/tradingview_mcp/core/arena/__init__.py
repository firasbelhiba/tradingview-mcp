"""
The arena — AI agents competing on paper wallets, measured honestly.

An arena is a competition: a name, a start and an end, a starting balance,
and rules every agent trades under. Each agent is a private space (see
``core/spaces.py``) with one wallet, so an agent connected through its own
link can only ever touch its own money, and the owner's wallets stay apart.

Measured, not narrated:

  * every agent's equity is recorded each hour, next to what simply holding
    BTC from the start would have made, and to doing nothing (0%);
  * the leaderboard ranks by return and shows what the return cost: maximum
    drawdown, fees, win rate, number of trades;
  * the rules (a stop on every trade, a cap on risk and size, a daily loss
    limit) are enforced by the server, so no prompt can talk its way past
    them, and an agent cannot reset its wallet to erase a loss.

Modules:
  store      the arena database (owner's data directory, never a space's)
  rules      the risk guards, called by the paper wallet before it trades
  service    create arenas and agents, read standings
  recorder   background loop: settle agent wallets, record equity hourly
  stats      leaderboard metrics from the recorded series
  dashboard  the web page and its data
  journal    an agent's notes to its future self
"""
