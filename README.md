# Fantasy Draft

Local **copilot** for ESPN fantasy drafts. Basketball first, football wired the same way.

It does **not** depend on an official ESPN API (there isn't one). Rankings are computed on your machine from projections + ADP + league roster/scoring. ESPN is an optional, read-only board.

## Recommended strategy (the hybrid)

Pure VOR is the right backbone and is fully feasible without ESPN. It is not enough by itself: it ignores "will he be there in three picks?" and "do I already have two centers?"

```
value        →  fantasy points, or z-score sum for 9-cat
VOR          →  value − replacement at that position (last starter in a 12-team fill)
Monte Carlo  →  P(still there at my next pick) from noisy ADP
LP           →  remaining roster slots × eligibility (PG/G/UTIL, FLEX, …)
score        →  VOR × (1 − P_available)  +  λ × roster_fit
```

That is reach-vs-wait plus need. Details and the math are in [docs/STRATEGY.md](docs/STRATEGY.md). ESPN caveats are in [docs/ESPN.md](docs/ESPN.md).

```text
projections / ADP / settings ──► value ──► VOR ──► Monte Carlo
                                                      │
                                                      ▼
                         remaining slots ──► LP fit ──► ranked board
                                                      │
                                                      ▼
                                           you click the pick on ESPN
```

**Not in v0.1:** auto-submitting picks. The live draft room is a different, undocumented channel, and clicking the wrong name on a 15-second clock is worse than a 2-second delay from a human.

## Quick start

Python 3.11+.

```powershell
cd Fantasy_Draft
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
fantasy-draft mock --sport basketball --slot 3
```

Category-league mock:

```powershell
fantasy-draft mock --sport basketball --scoring categories --slot 5
```

Football (same engine, different slots):

```powershell
fantasy-draft mock --sport football --slot 4
```

`--interactive` pauses on your pick so you can choose among the printed recommendations.

## Real NBA data (archive zip + Hashtag ADP)

A CSV **does** help — two of them, with a hard wall between them:

1. **Hashtag ADP (preseason)** — who the room will take, and in what order
2. **Box scores (historical)** — who actually scored, by week, used only to *grade* a draft

The thing you are maximizing is **starting-lineup fantasy points**, not “being pick 1.” Pick 1 still helps because Jokic is gone by pick 12; that is an availability constraint, not the objective.

```powershell
fantasy-draft ingest --zip "archive (3).zip" --adp-pdf "Fantasy Basketball ADP Data _ Hashtag Basketball.pdf"
fantasy-draft calibrate --season 2025 --n 12 --slot 5
fantasy-draft backtest --season 2026 --policy hybrid --compare adp,vor --n 40 --slot 3
fantasy-draft board --season 2026 --slot 3
```

## Backtest (no look-ahead)

Drafts use projections + ADP only. After the draft, weekly realized points fill lineups, then H2H + playoffs. The scoreboard is championship rate and playoff rate.

```powershell
fantasy-draft backtest --policy hybrid --compare adp,vor --n 40 --teams 8 --slot 3
```

Historical CSV schema and opponent mixes: [docs/BACKTEST_AND_RL.md](docs/BACKTEST_AND_RL.md).

## RL (masked PPO + MCTS)

The hybrid engine is one-pick lookahead. Masked PPO learns a policy over the top-12 VOR candidates with a terminal **championship** reward. MCTS rolls out noisy-ADP opponents and scores leaves with the LP/greedy roster fill.

```powershell
fantasy-draft train-rl --episodes 80 --out artifacts/ppo.npz
fantasy-draft backtest --policy ppo --compare hybrid,adp --n 40
fantasy-draft backtest --policy mcts --n 20
```

## ESPN (optional)

Copy `.env.example` to `.env` and add league id, season, and for private leagues the `SWID` / `espn_s2` cookies from a logged-in browser.

```powershell
fantasy-draft espn-status --slot 3
fantasy-draft watch --slot 3
```

`watch` only **reads**. If `mDraftDetail` does not move during a live room, the engine is still usable from the mock / a manual board — that is an ESPN-transport problem, not a VOR problem.

## Layout

| Path | Role |
| --- | --- |
| `src/fantasy_draft/value.py` | Points vs category z-scores |
| `src/fantasy_draft/vor.py` | Replacement from a full-league starter fill |
| `src/fantasy_draft/monte_carlo.py` | Noisy-ADP availability |
| `src/fantasy_draft/optimizer.py` | PuLP assignment onto remaining slots |
| `src/fantasy_draft/engine.py` | Combined score |
| `src/fantasy_draft/espn.py` | Unofficial REST, read-only |
| `src/fantasy_draft/sample_data.py` | Synthetic board so the engine runs today |
| `src/fantasy_draft/backtest.py` | Championship / playoff backtest |
| `src/fantasy_draft/rl/` | Masked PPO env + MCTS |

Sample NBA/NFL names in the head of the board are labels on a **synthetic** talent curve, not a projection model. Swap in Basketball Monster / Hashtag / FantasyPros later by mapping onto `Player.projected_points` / `Player.stats` / `Player.adp`.

## Roadmap

- [ ] Plug in a real projection + weekly-scoring CSV for a historical season
- [ ] Verify `mDraftDetail` on an ESPN mock draft before season
- [ ] Auction dollar values (same VOR, different clock)
- [ ] Optional browser observer if live REST stays stale — still no auto-pick
