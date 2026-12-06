from __future__ import annotations

from typing import Protocol

import numpy as np

from fantasy_draft.board import remaining_players
from fantasy_draft.engine import DraftEngine
from fantasy_draft.models import DraftState, LeagueSettings, Player
from fantasy_draft.optimizer import empty_slots
from fantasy_draft.sports import eligible
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor


class Policy(Protocol):
    name: str

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player: ...


def _remaining(players: list[Player], state: DraftState) -> list[Player]:
    left = remaining_players(players, state)
    if not left:
        raise RuntimeError("No remaining players")
    return left


class NoisyADP:
    """Default ESPN-room opponent: lowest noisy ADP."""

    name = "noisy-adp"

    def __init__(self, sigma: float | None = None):
        self.sigma = sigma

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        left = _remaining(players, state)
        sigma = settings.adp_noise if self.sigma is None else self.sigma
        if sigma <= 0:
            return min(left, key=lambda p: p.adp)
        noisy = [(p.adp + float(rng.normal(0.0, sigma)), p) for p in left]
        return min(noisy, key=lambda t: t[0])[1]


class EspnRank:
    """Strict ADP, no noise — the ESPN default-rank drafter."""

    name = "espn-rank"

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        return min(_remaining(players, state), key=lambda p: p.adp)


class VorGreedy:
    name = "vor"

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        return max(_remaining(players, state), key=lambda p: p.vor)


class PositionalHoarder:
    """Takes the target position until `need` copies are on the roster, then ADP."""

    name = "hoarder"

    def __init__(self, position: str, need: int = 3):
        self.position = position
        self.need = need
        self.name = f"hoard-{position}"

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        left = _remaining(players, state)
        owner = _current_owner(state, settings)
        roster_ids = state.rosters.get(owner, [])
        have = sum(
            1
            for pid in roster_ids
            for p in players
            if p.id == pid and self.position in p.positions
        )
        if have < self.need:
            targeted = [p for p in left if self.position in p.positions]
            if targeted:
                return min(targeted, key=lambda p: p.adp)
        return min(left, key=lambda p: p.adp)


class HybridPolicy:
    """VOR + Monte Carlo expected loss + roster-fit LP (the copilot)."""

    name = "hybrid"

    def __init__(self, engine: DraftEngine | None = None):
        self.engine = engine

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        engine = self.engine or DraftEngine(players, settings)
        picked = engine.pick(state, rng=rng)
        return picked or min(_remaining(players, state), key=lambda p: p.adp)


class FitGreedy:
    """Cheap leaf policy: fill the most specific empty slot with best remaining VOR."""

    name = "fit-greedy"

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        left = _remaining(players, state)
        owner = _current_owner(state, settings)
        roster = [p for p in players if p.id in set(state.rosters.get(owner, []))]
        slots = empty_slots(roster, settings)
        if not slots:
            return max(left, key=lambda p: p.vor)
        slot = slots[0]
        eligible_left = [p for p in left if eligible(p, slot, settings.sport)]
        pool = eligible_left or left
        return max(pool, key=lambda p: p.vor)


def _current_owner(state: DraftState, settings: LeagueSettings) -> int:
    from fantasy_draft.board import pick_owner

    return pick_owner(state.pick_number, settings.n_teams, settings.snake)


def make_policy(name: str, players: list[Player], settings: LeagueSettings) -> Policy:
    key = name.lower()
    if key in {"hybrid", "vor-mc-lp"}:
        assign_values(players, settings)
        assign_vor(players, settings)
        return HybridPolicy(DraftEngine(players, settings))
    if key in {"adp", "noisy-adp", "noisy"}:
        return NoisyADP()
    if key in {"espn", "espn-rank", "rank"}:
        return EspnRank()
    if key == "vor":
        assign_values(players, settings)
        assign_vor(players, settings)
        return VorGreedy()
    if key.startswith("hoard-"):
        return PositionalHoarder(position=key.split("-", 1)[1].upper())
    if key in {"mcts", "ppo"}:
        # Built in rl package; imported lazily to keep the core light.
        if key == "mcts":
            from fantasy_draft.rl.mcts import MCTSPolicy

            assign_values(players, settings)
            assign_vor(players, settings)
            return MCTSPolicy()
        from fantasy_draft.rl.ppo import PPOPolicy

        return PPOPolicy.load_default()
    raise ValueError(f"Unknown policy: {name}")


def default_opponents(
    settings: LeagueSettings,
    user_slot: int,
    mix: str = "room",
) -> dict[int, Policy]:
    """Archetype bots for the other chairs.

    `room`: mostly noisy ADP, a couple of positional hoarders (typical public ESPN).
    `adp`: everyone noisy ADP.
    `ranks`: everyone strict ESPN rank.
    """
    policies: dict[int, Policy] = {}
    hoard_cycle = ["PG", "C", "SG", "PF"] if settings.sport == "basketball" else ["RB", "WR", "RB", "TE"]
    h = 0
    for slot in range(1, settings.n_teams + 1):
        if slot == user_slot:
            continue
        if mix == "ranks":
            policies[slot] = EspnRank()
        elif mix == "adp":
            policies[slot] = NoisyADP()
        else:
            if slot % 4 == 0:
                policies[slot] = PositionalHoarder(hoard_cycle[h % len(hoard_cycle)], need=3)
                h += 1
            else:
                policies[slot] = NoisyADP()
    return policies
