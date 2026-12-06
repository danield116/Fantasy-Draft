from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

from fantasy_draft.backtest import BacktestReport, backtest
from fantasy_draft.models import LeagueSettings, Player


@dataclass
class CalibRow:
    fp_weight: float
    vor_weight: float
    fit_weight: float
    mean_points: float
    championship_rate: float
    playoff_rate: float
    mean_wins: float


def calibrate(
    players: list[Player],
    settings: LeagueSettings,
    n: int = 20,
    slot: int = 3,
    seed: int = 0,
    mix: str = "room",
) -> list[CalibRow]:
    """Grid-search weights to maximize realized starting-lineup fantasy points.

    Draft slot is not the objective; it only shows up as ADP availability.
    """
    fp_grid = (0.5, 1.0, 1.5)
    vor_grid = (0.0, 0.25, 0.5)
    fit_grid = (0.0, 0.25)
    rows: list[CalibRow] = []
    for fp_w, vor_w, fit_w in product(fp_grid, vor_grid, fit_grid):
        tuned = replace(settings, fp_weight=fp_w, vor_weight=vor_w, fit_weight=fit_w, fast_fit=True)
        report: BacktestReport = backtest(
            policy_name="hybrid",
            n=n,
            slot=slot,
            mix=mix,
            seed=seed,
            resample_realized=False,
            players=players,
            settings=tuned,
            fast=True,
        )
        rows.append(
            CalibRow(
                fp_weight=fp_w,
                vor_weight=vor_w,
                fit_weight=fit_w,
                mean_points=report.mean_points,
                championship_rate=report.championship_rate,
                playoff_rate=report.playoff_rate,
                mean_wins=report.mean_wins,
            )
        )
    rows.sort(key=lambda r: (r.mean_points, r.championship_rate), reverse=True)
    return rows
