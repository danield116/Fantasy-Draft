from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fantasy_draft.board import remaining_players, upcoming_picks, user_roster
from fantasy_draft.models import DraftState, LeagueSettings, Player
from fantasy_draft.monte_carlo import availability_by_next_pick, expected_loss
from fantasy_draft.optimizer import roster_fit
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor


@dataclass
class Recommendation:
    player: Player
    vor: float
    p_available_next: float
    expected_loss: float
    roster_fit: float
    score: float
    reason: str


class DraftEngine:
    def __init__(self, players: list[Player], settings: LeagueSettings):
        self.players = players
        self.settings = settings
        assign_values(self.players, self.settings)
        self.replacement = assign_vor(self.players, self.settings)

    def recommend(
        self,
        state: DraftState,
        n: int = 8,
        rng: np.random.Generator | None = None,
    ) -> list[Recommendation]:
        remaining = remaining_players(self.players, state)
        if not remaining:
            return []

        avail = availability_by_next_pick(remaining, state, self.settings, rng=rng)
        for player in remaining:
            player.p_available_next = avail.get(player.id, 1.0)
            player.expected_loss = expected_loss(player)

        ranked = sorted(remaining, key=lambda p: p.expected_loss, reverse=True)
        roster = user_roster(self.players, state)
        remaining_user_picks = max(len(upcoming_picks(state, self.settings, n=99)), 1)

        # LP is the expensive step — only score the scarcity leaders.
        fit_pool = ranked[: max(n * 2, 12)]
        likely = [p for p in remaining if p.p_available_next >= 0.25] or remaining
        for player in fit_pool:
            player.roster_fit = roster_fit(
                player, roster, likely, self.settings, remaining_user_picks
            )

        for player in remaining:
            fp_loss = player.projected_points * (1.0 - player.p_available_next)
            player.score = (
                self.settings.fp_weight * fp_loss
                + self.settings.vor_weight * player.expected_loss
                + self.settings.fit_weight * player.roster_fit
            )

        top = sorted(remaining, key=lambda p: p.score, reverse=True)[:n]
        recs: list[Recommendation] = []
        for player in top:
            recs.append(
                Recommendation(
                    player=player,
                    vor=player.vor,
                    p_available_next=player.p_available_next,
                    expected_loss=player.expected_loss,
                    roster_fit=player.roster_fit,
                    score=player.score,
                    reason=_reason(player),
                )
            )
        return recs

    def pick(self, state: DraftState, rng: np.random.Generator | None = None) -> Player | None:
        recs = self.recommend(state, n=1, rng=rng)
        return recs[0].player if recs else None


def recommend(
    players: list[Player],
    state: DraftState,
    settings: LeagueSettings,
    n: int = 8,
    rng: np.random.Generator | None = None,
) -> list[Recommendation]:
    return DraftEngine(players, settings).recommend(state, n=n, rng=rng)


def _reason(player: Player) -> str:
    gone = 1.0 - player.p_available_next
    if gone >= 0.7 and player.projected_points > 0:
        return f"High projected FP and likely gone next ({gone:.0%}); take now."
    if player.p_available_next >= 0.75:
        return f"Likely available next pick ({player.p_available_next:.0%}); weaker reach."
    if player.roster_fit > 0.5:
        return "Best remaining lineup-FP fit."
    return "Best expected fantasy-point loss, with a scarcity/fit tie-break."
