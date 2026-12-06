from __future__ import annotations

import numpy as np

from fantasy_draft.agents import Policy
from fantasy_draft.board import pick_owner
from fantasy_draft.models import DraftState, LeagueSettings, Player


def apply_pick(state: DraftState, player: Player, owner: int) -> None:
    state.drafted_ids.add(player.id)
    state.rosters.setdefault(owner, []).append(player.id)
    if owner == state.user_slot:
        state.user_roster_ids.append(player.id)
    state.pick_number += 1


def run_draft(
    players: list[Player],
    settings: LeagueSettings,
    user_slot: int,
    user_policy: Policy,
    opponents: dict[int, Policy],
    rng: np.random.Generator,
) -> DraftState:
    state = DraftState(
        pick_number=1,
        user_slot=user_slot,
        drafted_ids=set(),
        user_roster_ids=[],
        rosters={},
    )
    total = settings.n_teams * settings.roster_size()
    while state.pick_number <= total:
        owner = pick_owner(state.pick_number, settings.n_teams, settings.snake)
        policy = user_policy if owner == user_slot else opponents[owner]
        choice = policy.choose(players, state, settings, rng)
        if choice.id in state.drafted_ids:
            remaining = [p for p in players if p.id not in state.drafted_ids]
            if not remaining:
                break
            choice = remaining[0]
        apply_pick(state, choice, owner)
    return state
