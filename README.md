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

Sample NBA/NFL names in the head of the board are labels on a **synthetic** talent curve, not a projection model. Swap in Basketball Monster / Hashtag / FantasyPros later by mapping onto `Player.projected_points` / `Player.stats` / `Player.adp`.

## Roadmap

- [ ] Plug in a real projection CSV (Hashtag / Basketball Monster / FantasyPros)
- [ ] Verify `mDraftDetail` on an ESPN mock draft before season
- [ ] Auction dollar values (same VOR, different clock)
- [ ] Opponent-need model (rooms that stack PG early)
- [ ] Optional browser observer if live REST stays stale — still no auto-pick
