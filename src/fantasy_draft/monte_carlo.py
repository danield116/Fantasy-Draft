from __future__ import annotations

import numpy as np

from fantasy_draft.board import picks_until_next, remaining_players
from fantasy_draft.models import DraftState, LeagueSettings, Player


def availability_by_next_pick(
    players: list[Player],
    state: DraftState,
    settings: LeagueSettings,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """P(player still on the board at the user's *next* pick if they pass now).

    Opponents are modeled as noisy-ADP drafters: each sim ranks remaining players
    by ADP + Gaussian noise and takes the next `gap` players off the board.
    That is conservative (ADP is how most ESPN rooms actually behave) and cheap.
    """
    rng = rng or np.random.default_rng()
    remaining = remaining_players(players, state)
    gap = picks_until_next(state, settings)
    if not remaining:
        return {}
    if gap <= 0:
        return {p.id: 1.0 for p in remaining}

    ids = [p.id for p in remaining]
    adp = np.array([p.adp for p in remaining], dtype=float)
    n_sims = max(1, settings.n_sims)
    survived = np.zeros(len(remaining), dtype=float)

    noise = settings.adp_noise
    for _ in range(n_sims):
        noisy = adp + rng.normal(0.0, noise, size=len(remaining))
        order = np.argsort(noisy)
        taken = order[: min(gap, len(order))]
        mask = np.ones(len(remaining), dtype=bool)
        mask[taken] = False
        survived += mask

    probs = survived / n_sims
    return {pid: float(prob) for pid, prob in zip(ids, probs)}


def expected_loss(player: Player) -> float:
    """VOR you give up in expectation by passing: VOR * P(gone before your next pick)."""
    return player.vor * (1.0 - player.p_available_next)
