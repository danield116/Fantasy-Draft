from __future__ import annotations

import math

import numpy as np

from fantasy_draft.agents import NoisyADP
from fantasy_draft.board import pick_owner, remaining_players, user_roster
from fantasy_draft.draft import apply_pick
from fantasy_draft.models import DraftState, LeagueSettings, Player
from fantasy_draft.optimizer import greedy_fill
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor

CANDIDATES = 8


class _Node:
    __slots__ = ("state", "player_id", "n", "w", "children", "untried")

    def __init__(self, state: DraftState, player_id: str | None, untried: list[str]):
        self.state = state
        self.player_id = player_id
        self.n = 0
        self.w = 0.0
        self.children: list[_Node] = []
        self.untried = untried


class MCTSPolicy:
    """MCTS over the user's remaining picks; opponents roll out as noisy ADP.

    Leaf value is the greedy/LP remaining-roster heuristic on *projected* value,
    never realized weekly stats (those are backtest-only).
    """

    name = "mcts"

    def __init__(self, n_sims: int = 32, c_puct: float = 1.25, candidates: int = CANDIDATES):
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.candidates = candidates
        self._opp = NoisyADP()

    def choose(
        self,
        players: list[Player],
        state: DraftState,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> Player:
        left = remaining_players(players, state)
        if not left:
            raise RuntimeError("empty board")
        if len(left) == 1:
            return left[0]
        assign_values(players, settings)
        assign_vor(players, settings)
        by_id = {p.id: p for p in players}
        ranked = sorted(left, key=lambda p: p.vor, reverse=True)[: self.candidates]
        root = _Node(state.copy(), None, [p.id for p in ranked])

        for _ in range(self.n_sims):
            node = root
            path = [node]
            sim_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

            while node.untried == [] and node.children:
                node = self._ucb(node)
                path.append(node)

            if node.untried:
                idx = int(sim_rng.integers(0, len(node.untried)))
                pid = node.untried.pop(idx)
                child_state = node.state.copy()
                owner = pick_owner(child_state.pick_number, settings.n_teams, settings.snake)
                apply_pick(child_state, by_id[pid], owner)
                self._roll_opponents(child_state, players, settings, sim_rng)
                total_picks = settings.n_teams * settings.roster_size()
                if child_state.pick_number > total_picks:
                    child = _Node(child_state, pid, [])
                else:
                    child_left = remaining_players(players, child_state)
                    child_ranked = sorted(child_left, key=lambda p: p.vor, reverse=True)[: self.candidates]
                    child = _Node(child_state, pid, [p.id for p in child_ranked])
                node.children.append(child)
                node = child
                path.append(node)

            value = self._leaf(node.state, players, settings, sim_rng)
            for item in path:
                item.n += 1
                item.w += value

        if not root.children:
            return ranked[0]
        best = max(root.children, key=lambda c: c.n)
        return by_id.get(best.player_id or "", ranked[0])

    def _ucb(self, node: _Node) -> _Node:
        log_n = math.log(node.n + 1)
        def score(child: _Node) -> float:
            q = child.w / child.n if child.n else 0.0
            u = self.c_puct * math.sqrt(log_n / (child.n + 1e-9))
            return q + u
        return max(node.children, key=score)

    def _roll_opponents(
        self,
        state: DraftState,
        players: list[Player],
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> None:
        total = settings.n_teams * settings.roster_size()
        while state.pick_number <= total:
            owner = pick_owner(state.pick_number, settings.n_teams, settings.snake)
            if owner == state.user_slot:
                return
            choice = self._opp.choose(players, state, settings, rng)
            if choice.id in state.drafted_ids:
                left = remaining_players(players, state)
                if not left:
                    return
                choice = left[0]
            apply_pick(state, choice, owner)

    def _leaf(
        self,
        state: DraftState,
        players: list[Player],
        settings: LeagueSettings,
        rng: np.random.Generator,
    ) -> float:
        """Projected roster fill (greedy LP analogue). Higher is better; scaled to ~[0, 1]."""
        total = settings.n_teams * settings.roster_size()
        sim = state.copy()
        self._roll_opponents(sim, players, settings, rng)
        # If still the user's pick(s) remaining, fill with greedy VOR so the leaf is complete.
        while sim.pick_number <= total:
            owner = pick_owner(sim.pick_number, settings.n_teams, settings.snake)
            left = remaining_players(players, sim)
            if not left:
                break
            if owner == sim.user_slot:
                choice = max(left, key=lambda p: p.vor)
            else:
                choice = self._opp.choose(players, sim, settings, rng)
                if choice.id in sim.drafted_ids:
                    choice = left[0]
            apply_pick(sim, choice, owner)
        roster = user_roster(players, sim)
        pool = remaining_players(players, sim)
        value = greedy_fill(roster, pool, settings, 0)
        # greedy_fill with 0 picks = sum of roster projected value
        denom = 80.0 * max(len(roster), 1)
        return float(value / denom)
