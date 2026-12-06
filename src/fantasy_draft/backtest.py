from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fantasy_draft.agents import Policy, default_opponents, make_policy
from fantasy_draft.draft import run_draft
from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.season import SeasonResult, attach_realized, evaluate_season, generate_season
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor


@dataclass
class TrialResult:
    champion: bool
    playoff: bool
    wins: int
    losses: int
    points_for: float
    place: int


@dataclass
class BacktestReport:
    policy: str
    n: int
    championship_rate: float
    playoff_rate: float
    mean_wins: float
    mean_points: float
    trials: list[TrialResult] = field(default_factory=list)


def run_trial(
    players: list[Player],
    settings: LeagueSettings,
    user_slot: int,
    user_policy: Policy,
    mix: str,
    rng: np.random.Generator,
) -> TrialResult:
    opponents = default_opponents(settings, user_slot, mix=mix)
    state = run_draft(players, settings, user_slot, user_policy, opponents, rng)
    season = evaluate_season(state.rosters, players, settings)
    user = season.teams[user_slot]
    ranked = sorted(
        season.teams.values(),
        key=lambda t: (t.wins, t.points_for),
        reverse=True,
    )
    place = next(i for i, t in enumerate(ranked, start=1) if t.slot == user_slot)
    return TrialResult(
        champion=user.champion,
        playoff=user.playoff,
        wins=user.wins,
        losses=user.losses,
        points_for=user.points_for,
        place=place,
    )


def backtest(
    policy_name: str = "hybrid",
    n: int = 100,
    sport: str = "basketball",
    scoring: str = "points",
    n_teams: int = 12,
    slot: int = 3,
    mix: str = "room",
    seed: int = 0,
    resample_realized: bool = True,
    players: list[Player] | None = None,
    settings: LeagueSettings | None = None,
    fast: bool = True,
) -> BacktestReport:
    """Draft with `policy_name`, score with realized weekly lineups.

    Projections + ADP are frozen (no look-ahead). Realized weeks are either
    resampled each trial (synthetic) or held fixed (historical CSV).
    """
    rng = np.random.default_rng(seed)
    if players is None or settings is None:
        players, settings = generate_season(sport=sport, scoring=scoring, n_teams=n_teams, seed=seed)
    settings = settings
    settings.fast_fit = fast
    if fast:
        settings.n_sims = min(settings.n_sims, 64)

    assign_values(players, settings)
    assign_vor(players, settings)
    user_policy = make_policy(policy_name, players, settings)

    trials: list[TrialResult] = []
    base_weekly = {p.id: list(p.weekly_realized) for p in players}

    for i in range(n):
        if resample_realized:
            attach_realized(players, settings, np.random.default_rng(seed + 10_000 + i))
        else:
            for p in players:
                p.weekly_realized = list(base_weekly[p.id])
        trial_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        trials.append(run_trial(players, settings, slot, user_policy, mix, trial_rng))

    champ = sum(t.champion for t in trials) / n
    playoff = sum(t.playoff for t in trials) / n
    return BacktestReport(
        policy=policy_name,
        n=n,
        championship_rate=champ,
        playoff_rate=playoff,
        mean_wins=float(np.mean([t.wins for t in trials])),
        mean_points=float(np.mean([t.points_for for t in trials])),
        trials=trials,
    )


def compare_policies(
    names: list[str],
    n: int = 50,
    **kwargs: object,
) -> list[BacktestReport]:
    return [backtest(policy_name=name, n=n, **kwargs) for name in names]  # type: ignore[arg-type]
