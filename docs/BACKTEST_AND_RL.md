# Backtesting and RL

This is the implementation of section 3 of [`fantasy_draft_architecture.md`](../fantasy_draft_architecture.md).

## Can you backtest this?

Yes. The rule that makes it valid is **no look-ahead**:

| When | What the agent may see |
| --- | --- |
| Draft | Pre-season projections, ADP, roster slots, scoring, who is already taken |
| After the draft | Realized weekly fantasy points (injuries, byes, busts/breaks) |

If a policy reads `Player.weekly_realized` while picking, the backtest is cheating. The hybrid / ADP / VOR / MCTS / PPO observation paths do not.

A trial is:

1. Snake-draft a league (your policy vs archetype bots)
2. Each week, fill the optimal starting lineup from **that week's** realized points
3. H2H round-robin → wins
4. Top `playoff_teams` seeds, single-elim, later weeks
5. Record championship and playoff flags

Repeat 40–1000 times. Report **championship rate** and **playoff rate**, not sum of projected points. A team that drafts median VOR but dies to injuries should lose; a high-variance late-round dart that hits should win leagues. That is the point of the architecture's tail-risk objective.

### Synthetic vs historical

```powershell
fantasy-draft backtest --policy hybrid --compare adp,vor --n 40 --teams 8 --slot 3
```

Synthetic seasons resample weekly noise + injuries from the pre-season curve (`resample_realized=True`). That answers “does this policy win *this kind of* league?” not “would it have won 2023?”

For a real year, freeze projections+ADP as of draft week and attach actual weekly scoring:

```text
id,name,positions,primary,adp,projected,week1,week2,...
nba-1,Nikola Jokic,C,C,1.2,62.1,5.8,6.1,...
```

```powershell
fantasy-draft backtest --csv path\to\season.csv --policy hybrid --compare adp --n 200
```

`--n` on a frozen CSV is draft-noise only (opponent ADP jitter), which is the right historical experiment.

### Your two files (NBA archive + Hashtag ADP)

This is the right split:

| File | Role | When the engine may see it |
| --- | --- | --- |
| `archive (3).zip` (`PlayerStatistics.csv`) | Realized weekly fantasy points | **After** the draft only |
| Hashtag ADP PDF | ESPN/Yahoo ADP for the current board | At draft time |
| Prior NBA season totals | Pre-season projection | At draft time |

Draft slot is **not** the objective. The objective is realized starting-lineup fantasy points. Slot only matters because ADP decides who is gone before your pick (the Monte Carlo term). A small VOR/fit term stops you from stacking four centers.

```powershell
pip install -e .
fantasy-draft ingest --zip "archive (3).zip" --adp-pdf "Fantasy Basketball ADP Data _ Hashtag Basketball.pdf"
fantasy-draft calibrate --season 2025 --n 12 --teams 10 --slot 5
fantasy-draft backtest --season 2026 --policy hybrid --compare adp,vor --n 40 --teams 12 --slot 3
fantasy-draft train-rl --season 2025 --episodes 80 --out artifacts/ppo.npz
```

`--season 2026` means 2026-27: projection = 2025-26 totals, realized = 2026-27 weeks in the zip, ADP = Hashtag ESPN ranks. That is no look-ahead.

### Opponent mix (`--mix`)

| Mix | Bots |
| --- | --- |
| `room` | Noisy ADP plus a few positional hoarders (public ESPN) |
| `adp` | Everyone noisy ADP |
| `ranks` | Strict ESPN rank / ADP |

Tune `adp_noise` (σ) and `fit_weight` (λ) on this loop. That is step 1 of the architecture's pre-draft workflow.

## Does RL belong here?

The VOR + Monte Carlo + LP stack is a **one-pick lookahead**. It is the right thing to run on a 60-second clock. It does not plan “I have the 3/4 turn, the two managers in between already have point guards, I can wait.”

RL is the extra horizon:

| Method | What it adds | When to use it |
| --- | --- | --- |
| **Masked PPO** | Policy over a 12-player candidate set, terminal reward = championship (optionally + playoff/wins) | Train offline on many seasons; load weights on draft day |
| **MCTS** | Same action set; opponents roll out as noisy ADP; **leaf = greedy/LP projected roster fill** | No training; heavier on the clock (keep `n_sims` small) |

Neither method sees realized weeks in the observation. PPO *may* use them as the **reward** after the draft, which is the historical-training analogue of “this process won leagues,” not look-ahead.

```powershell
fantasy-draft train-rl --episodes 80 --teams 8 --slot 3 --out artifacts/ppo.npz
fantasy-draft backtest --policy ppo --compare hybrid,adp --n 40
fantasy-draft backtest --policy mcts --n 20 --teams 8
```

PPO is a numpy MLP (no PyTorch required). Masking zeros illegal candidate slots so the softmax cannot pick a drafted player. MCTS is usable without a training run.

Live draft: still a copilot. Rank with hybrid or a trained PPO / a cheap MCTS, click on ESPN. Auto-submit is out of scope for the same ToS / live-room reasons as before.
