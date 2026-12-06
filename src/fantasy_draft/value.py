from __future__ import annotations

import numpy as np

from fantasy_draft.models import LeagueSettings, Player


def assign_values(players: list[Player], settings: LeagueSettings) -> None:
    """Fill `player.value` from league scoring.

    Points leagues use projected fantasy points. Category leagues use the sum of
    z-scores over the draftable pool (top n_teams * roster_size by ADP).
    """
    if settings.scoring == "points":
        for player in players:
            player.value = float(player.projected_points)
        return

    draftable_n = settings.n_teams * settings.roster_size()
    ranked = sorted(players, key=lambda p: p.adp)
    pool = ranked[:draftable_n] if len(ranked) > draftable_n else ranked
    punt = set(settings.punt_categories)
    cats = tuple(c for c in settings.categories if c not in punt)
    invert = set(settings.invert_categories)

    z: dict[str, dict[str, float]] = {p.id: {} for p in players}
    for cat in cats:
        xs = np.array([float(p.stats.get(cat, 0.0)) for p in pool], dtype=float)
        mean = float(xs.mean()) if len(xs) else 0.0
        std = float(xs.std()) if len(xs) else 0.0
        if std < 1e-9:
            std = 1.0
        for player in players:
            raw = float(player.stats.get(cat, 0.0))
            score = (raw - mean) / std
            if cat in invert:
                score = -score
            z[player.id][cat] = score

    for player in players:
        player.value = float(sum(z[player.id].values())) if cats else float(player.projected_points)
