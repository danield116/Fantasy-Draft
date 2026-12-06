from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fantasy_draft.agents import Policy, default_opponents
from fantasy_draft.board import pick_owner, remaining_players, user_roster
from fantasy_draft.draft import apply_pick
from fantasy_draft.models import DraftState, LeagueSettings, Player
from fantasy_draft.season import evaluate_season
from fantasy_draft.sports import eligible
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor

CANDIDATES = 12
POS_KEYS = ("PG", "SG", "SF", "PF", "C", "QB", "RB", "WR", "TE", "K", "DST")


def obs_dim() -> int:
    return 8 + len(POS_KEYS) + CANDIDATES * 6


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict
    mask: np.ndarray


class DraftEnv:
    """Our-turn environment. One step = one user pick (opponents fire in between).

    Observation is projection/ADP/roster only. Terminal reward is championship
    (1) or not (0), optionally shaped with playoff/wins — realized stats are
    used only in `evaluate_season` at the end of the draft.
    """

    def __init__(
        self,
        players: list[Player],
        settings: LeagueSettings,
        user_slot: int,
        mix: str = "room",
        shaping: bool = False,
        rng: np.random.Generator | None = None,
    ):
        self.base_players = players
        self.settings = settings
        self.user_slot = user_slot
        self.mix = mix
        self.shaping = shaping
        self.rng = rng or np.random.default_rng()
        assign_values(self.base_players, settings)
        assign_vor(self.base_players, settings)
        self.players = self.base_players
        self.state = DraftState(pick_number=1, user_slot=user_slot)
        self.opponents: dict[int, Policy] = {}
        self._candidates: list[Player] = []

    @property
    def action_n(self) -> int:
        return CANDIDATES

    def reset(self, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
        if rng is not None:
            self.rng = rng
        self.players = self.base_players
        self.state = DraftState(
            pick_number=1,
            user_slot=self.user_slot,
            drafted_ids=set(),
            user_roster_ids=[],
            rosters={},
        )
        self.opponents = default_opponents(self.settings, self.user_slot, mix=self.mix)
        self._advance_opponents()
        obs, mask = self._observe()
        return obs, mask

    def step(self, action: int) -> StepResult:
        mask = self.action_mask()
        if action < 0 or action >= CANDIDATES or not mask[action]:
            legal = np.flatnonzero(mask)
            action = int(legal[0]) if len(legal) else 0
        if self._candidates:
            choice = self._candidates[min(action, len(self._candidates) - 1)]
            apply_pick(self.state, choice, self.user_slot)
        self._advance_opponents()
        done = self.state.pick_number > self.settings.n_teams * self.settings.roster_size()
        reward = 0.0
        info: dict = {}
        if done:
            season = evaluate_season(self.state.rosters, self.players, self.settings)
            user = season.teams[self.user_slot]
            # Primary objective: realized starting-lineup fantasy points.
            reward = user.points_for / 500.0
            if self.shaping:
                reward += 0.15 * float(user.playoff) + 0.35 * float(user.champion)
            info = {
                "champion": user.champion,
                "playoff": user.playoff,
                "wins": user.wins,
                "points_for": user.points_for,
            }
        obs, mask = self._observe()
        return StepResult(obs=obs, reward=reward, done=done, info=info, mask=mask)

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(CANDIDATES, dtype=np.float64)
        n = min(len(self._candidates), CANDIDATES)
        mask[:n] = 1.0
        if n == 0:
            mask[0] = 1.0
        return mask

    def _advance_opponents(self) -> None:
        total = self.settings.n_teams * self.settings.roster_size()
        while self.state.pick_number <= total:
            owner = pick_owner(
                self.state.pick_number, self.settings.n_teams, self.settings.snake
            )
            if owner == self.user_slot:
                return
            policy = self.opponents[owner]
            choice = policy.choose(self.players, self.state, self.settings, self.rng)
            if choice.id in self.state.drafted_ids:
                left = remaining_players(self.players, self.state)
                if not left:
                    return
                choice = left[0]
            apply_pick(self.state, choice, owner)

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        left = remaining_players(self.players, self.state)
        ranked = sorted(left, key=lambda p: p.vor, reverse=True)
        self._candidates = ranked[:CANDIDATES]
        global_feat = self._global_features()
        roster_feat = self._roster_features()
        cand_feat = self._candidate_features()
        obs = np.concatenate([global_feat, roster_feat, cand_feat]).astype(np.float64)
        return obs, self.action_mask()

    def _global_features(self) -> np.ndarray:
        total = self.settings.n_teams * self.settings.roster_size()
        pick = min(self.state.pick_number, total)
        rnd, _ = divmod(pick - 1, self.settings.n_teams)
        from fantasy_draft.board import picks_until_next, upcoming_picks

        gap = picks_until_next(self.state, self.settings)
        remaining_user = len(upcoming_picks(self.state, self.settings, n=99))
        return np.array(
            [
                pick / total,
                self.user_slot / self.settings.n_teams,
                rnd / max(self.settings.roster_size(), 1),
                gap / max(self.settings.n_teams, 1),
                remaining_user / max(self.settings.roster_size(), 1),
                len(self.state.drafted_ids) / total,
                float(rnd % 2),
                float(self.settings.fit_weight),
            ],
            dtype=np.float64,
        )

    def _roster_features(self) -> np.ndarray:
        roster = user_roster(self.players, self.state)
        counts = np.zeros(len(POS_KEYS), dtype=np.float64)
        for player in roster:
            for i, key in enumerate(POS_KEYS):
                if key in player.positions or player.primary_position == key:
                    counts[i] += 1.0
        return counts / 4.0

    def _candidate_features(self) -> np.ndarray:
        roster = user_roster(self.players, self.state)
        need_slots = empty_need(roster, self.settings)
        feats = np.zeros(CANDIDATES * 6, dtype=np.float64)
        vors = np.array([p.vor for p in self.base_players], dtype=np.float64)
        scale = float(np.std(vors)) or 1.0
        mean = float(np.mean(vors))
        max_adp = max((p.adp for p in self.base_players), default=1.0) or 1.0
        for i, player in enumerate(self._candidates):
            need = 1.0 if any(eligible(player, slot, self.settings.sport) for slot in need_slots[:3]) else 0.0
            feats[i * 6 : (i + 1) * 6] = [
                (player.vor - mean) / scale,
                player.adp / max_adp,
                player.value / (abs(mean) + 30.0),
                POS_KEYS.index(player.primary_position) / len(POS_KEYS)
                if player.primary_position in POS_KEYS
                else 1.0,
                need,
                1.0 - min(i / max(CANDIDATES - 1, 1), 1.0),
            ]
        return feats


def empty_need(roster: list[Player], settings: LeagueSettings) -> list[str]:
    from fantasy_draft.optimizer import empty_slots

    return [s for s in empty_slots(roster, settings) if s != "BE"]
