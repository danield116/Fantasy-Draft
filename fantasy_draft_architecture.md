# Algorithmic Fantasy Draft Engine & Backtester (`fantasy-draft`)

## 1. System Philosophy & Scope
This system operates as a **real-time draft copilot**, separating local quantitative optimization from ESPN's unofficial read-only REST endpoints.

* **Read-Only ESPN Integration:** Queries `https://lm-api-reads.fantasy.espn.com/apis/v3/games/{fba|ffl}/seasons/{year}/segments/0/leagues/{id}` using `SWID` and `espn_s2` cookies for league settings (`mSettings`), player pools/ADP (`kona_player_info`), and post-draft validation (`mDraftDetail`).
* **Human-in-the-Loop Execution:** Because ESPN's live draft room uses a separate transport (where `mDraftDetail` polling may lag or stall) and automated `POST` pick submission carries ToS/breakage risk, the engine outputs ranked recommendations for manual clicking—with a local CLI fallback (`watch` / JSON board dump) if live polling stalls.

---

## 2. Core Valuation & Decision Engine
Rather than relying on static pre-draft rankings, the engine recomputes player value on every pick using three sequential layers:

### A. League-Specific Value Over Replacement (VOR)
1. **Normalization:** Convert raw projections into league-specific `value`—projected fantasy points for **Points** leagues, or inverted-turnover z-score sums across the draftable pool for **Category/Roto** leagues (supporting punt strategies by dropping categories from the sum).
2. **Replacement Baseline:** Fill every team's starting roster slots across the league via greedy/LP assignment. The last starter drafted at each primary position sets the replacement level:
   $$\text{VOR}(i) = \text{value}(i) - \text{replacement}(\text{pos}_i)$$

### B. Monte Carlo Survival & Expected Loss
To capture multi-turn positional runs and reach-vs-wait dynamics over the `gap` picks before your next turn:
1. Run $N$ Monte Carlo trials where opponents draft based on noisy ADP:
   $$\text{noisy\_adp}_i = \text{ADP}_i + \mathcal{N}(0, \sigma^2)$$
2. Estimate survival probability $P(\text{available next}_i)$ by taking the lowest `gap` noisy ADPs per trial.
3. Compute the expected VOR lost if you pass on player $i$:
   $$\text{expected\_loss}(i) = \text{VOR}(i) \times \bigl(1 - P(\text{available next}_i)\bigr)$$

### C. Roster-Fit Linear Program (LP)
To handle multi-position eligibility (e.g., `PG/SG`, `PF/C`) and avoid drafting redundant bench depth while leaving starting slots empty, solve a binary integer LP over your remaining open slots for top scarcity candidates:
$$
\begin{aligned}
\max_{x} \quad & \sum_{i, s} \text{value}_i \, x_{i,s} \\
\text{s.t.} \quad & \sum_{s} x_{i,s} \le 1 \quad \forall i \\
& \sum_{i \in \text{eligible}(s)} x_{i,s} \le 1 \quad \forall s \\
& x_{i,s} \in \{0, 1\}
\end{aligned}
$$
Define `roster_fit(i)` as the marginal lift in the LP objective when forcing player $i$ onto your roster versus excluding them.

### D. Combined Pick Score
$$\text{score}(i) = \text{expected\_loss}(i) + \lambda \cdot \text{roster\_fit}(i)$$
*(Default $\lambda = 0.35$; increase in category leagues where empty scarce slots are punitive, decrease in deep points leagues).*

---

## 3. Backtesting & RL Extension Architecture

### Backtest Simulator (`fantasy-draft mock`)
* **Inputs:** Historical pre-season projections, historical ADP, and realized weekly player stats (preventing look-ahead bias).
* **Opponent Policies:** Parameterized noisy-ADP agents ($\sigma$ tuned to room tightness) alongside archetype bots (e.g., ESPN default-rank drafters, positional hoarders).
* **Evaluation:** Simulate 1,000+ full drafts per historical season, solve optimal weekly starting lineups accounting for injuries/byes, and evaluate **Championship Win Rate** and **Playoff Rate** rather than raw projected points.

### Where Reinforcement Learning (RL) Adds Value
While the **VOR + Monte Carlo + LP** pipeline solves single-turn lookahead in milliseconds on a 60-second clock, an RL layer (e.g., **Masked PPO** or **MCTS rollouts** using the LP value as a leaf heuristic) extends the horizon across the entire draft:
* **Multi-Turn Turn Exploitation:** Learns draft-slot leverage (e.g., corner turns) and reacts to opponent roster locks (skipping a position when opponents picking between your turns have already filled those slots).
* **Tail-Risk Optimization:** Training directly on binary league-win rewards (`1` for 1st place, `0` otherwise) teaches the policy to favor high-variance ceiling outcomes late in the draft over safe median floors.

---

## 4. Pre-Draft & Live Execution Workflow
1. **Calibrate Offline:** Run `fantasy-draft mock` across historical seasons to tune `adp_noise` ($\sigma$) and `roster_fit` weight ($\lambda$).
2. **Verify Read Access:** Run `fantasy-draft espn-status` with fresh `.env` cookies (`SWID`, `espn_s2`) to verify `mSettings` and player pool ingestion.
3. **Live Draft Copilot:** Launch `watch` alongside the ESPN draft room; if `mDraftDetail.inProgress` lags, input picks manually into the local board state to maintain instant LP/Monte Carlo recommendations.

---

## 5. Implementation map

| Architecture piece | Code |
| --- | --- |
| VOR + expected loss + LP score | `src/fantasy_draft/engine.py` |
| Noisy-ADP / ESPN-rank / hoarder bots | `src/fantasy_draft/agents.py` |
| Weekly realized stats, H2H, playoffs | `src/fantasy_draft/season.py` |
| Championship / playoff backtest | `src/fantasy_draft/backtest.py` · `fantasy-draft backtest` |
| Masked PPO env + trainer | `src/fantasy_draft/rl/env.py`, `rl/ppo.py` · `fantasy-draft train-rl` |
| MCTS with LP/greedy leaf | `src/fantasy_draft/rl/mcts.py` |
| Look-ahead rule and CLI | `docs/BACKTEST_AND_RL.md` |
