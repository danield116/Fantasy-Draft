# Draft strategy

The engine is a **copilot**, not an ESPN auto-drafter. Rankings run locally. ESPN is used as a read-only board when the unofficial API exposes it.

## Why VOR (and why it is feasible)

Raw projections answer "who scores the most." Drafts are about **who is scarcest relative to the seat you still have to fill**.

Value Over Replacement (VOR / VBD) is:

```
VOR(player) = value(player) − replacement(primary position)
```

Replacement is the last player who would still start at that position if every team filled its starting lineup. In a 12-team NBA league with one dedicated center, that is roughly C12, not C1 and not "the worst center in the NBA."

This is feasible without ESPN:

1. Take any projection source (ESPN, Basketball Monster, FantasyPros, your own sheet).
2. Convert it into **league value** (fantasy points, or z-score sum for categories).
3. Fill every starting slot in the league greedily / with an LP. The last starter at each position is replacement.

ESPN is only required later, to know *your* scoring and roster slots. The math does not depend on an official draft API.

### Points vs categories

| League | `value` |
| --- | --- |
| Points | projected fantasy points in *your* scoring |
| 9-cat / roto | sum of z-scores over the draftable pool; turnovers inverted |

Category VOR is the same formula after the z-score transform. Punts are "drop a category from the sum," not a different engine.

Football is the same idea with sharper positional cliffs (QB12, RB24, WR36, streaming K/DST).

## Why Monte Carlo on top of VOR

VOR is a **static** ranking. It does not know you pick again in three selections, or that the room reaches for point guards.

For each remaining player the simulator asks:

> If I pass, what is P(this player is gone before my next pick)?

Opponents are modeled as **noisy ADP** (how ESPN rooms actually behave), not as VOR maximizers. Each trial:

1. `noisy_adp = ADP + N(0, σ)`
2. The next `gap` picks take the lowest noisy ADP
3. Average over hundreds of trials

Then:

```
expected_loss(player) = VOR(player) × (1 − P(available next))
```

That is the reach-vs-wait rule:

- High VOR, low availability → take him now (you cannot wait).
- High VOR, still 80%+ to be there → do not reach; someone else is the scarce one.

σ (`adp_noise`) is the only personality knob. Tighter rooms (everyone follows ESPN ranks) use a smaller σ.

## Why linear programming

Expected loss still treats players as independent. It will hand you a third center because C has a pretty VOR while your PG slot is empty.

The LP fills **your remaining roster slots** with the players who are still likely to be available:

```
max  Σ value_i x_{i,slot}
s.t. each player in at most one slot
     each empty slot gets at most one eligible player
     x binary
```

`roster_fit` is the lift in that objective if we draft player *i* now versus not. Dual-eligible NBA players (PG/SG, PF/C) are why this is not a hand-wavy "need" multiplier — eligibility is a constraint.

## Combined score

```
score = expected_loss + λ × roster_fit
```

Default `λ = 0.35`. Raise it in category leagues where a hole in a scarce slot is fatal; lower it in deep points leagues.

On the clock the engine:

1. Values the pool
2. Computes VOR
3. Runs Monte Carlo availability
4. LPs only the top scarcity candidates (the slow step)
5. Prints a board you still have to click

## Backtesting

Valid only if the draft never sees realized weekly stats. Projections + ADP pick the roster; injuries, byes, and busts score the season. Metrics are championship rate and playoff rate after optimal weekly lineups, not raw projected points. Details: [BACKTEST_AND_RL.md](BACKTEST_AND_RL.md).

## Reinforcement learning

VOR + Monte Carlo + LP is one-pick lookahead (milliseconds, correct on the clock). **Masked PPO** and **MCTS** extend the horizon across the whole draft: corner-turn leverage, opponent roster locks, and a terminal reward that is `1` for winning the league (`0` otherwise). MCTS uses the LP/greedy roster fill as its leaf heuristic. Neither belongs in the inner loop of a 15-second pick until you have calibrated `n_sims` / a trained weight file; both belong in the offline loop that tunes the copilot.

## What we are not doing (yet)

| Approach | Verdict |
| --- | --- |
| Full stochastic DP over the rest of the draft | Correct in theory, too slow on a 60s clock — MCTS approximates it |
| Assuming opponents also maximize VOR | Overfits; ADP + noise matches public rooms better |
| Auction drafts | Same VOR, different clock (dollar values). Not in v0.1 |
| Auto-submitting the pick to ESPN | Separate live-room transport, ToS risk. Copilot only |

## Feasibility vs ESPN

```
Projections + ADP + league settings  →  engine   (works today, no ESPN)
mSettings / player pool              →  unofficial REST   (works for most leagues)
Live picks on the clock              →  mDraftDetail poll OR manual/mock board
Clicking the pick                    →  you
```

The unofficial `lm-api-reads.fantasy.espn.com` API is good enough for settings, the player pool, and *post-draft* picks. The live draft room has historically used a different channel; `watch` will tell you quickly whether `mDraftDetail.inProgress` actually moves. If it does not, run `fantasy-draft mock` until you have a board dump, or type picks into the engine. The ranking quality does not depend on winning that reverse-engineering fight.
