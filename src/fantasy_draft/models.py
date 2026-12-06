from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Sport = Literal["basketball", "football"]
Scoring = Literal["points", "categories"]


@dataclass
class Player:
    id: str
    name: str
    positions: list[str]
    primary_position: str
    adp: float
    team: str = ""
    stats: dict[str, float] = field(default_factory=dict)
    projected_points: float = 0.0
    value: float = 0.0
    vor: float = 0.0
    p_available_next: float = 1.0
    expected_loss: float = 0.0
    roster_fit: float = 0.0
    score: float = 0.0
    # Evaluation-only. Draft policies must not read this (look-ahead).
    weekly_realized: list[float] = field(default_factory=list)

    def copy_scores(self) -> Player:
        return Player(
            id=self.id,
            name=self.name,
            positions=list(self.positions),
            primary_position=self.primary_position,
            adp=self.adp,
            team=self.team,
            stats=dict(self.stats),
            projected_points=self.projected_points,
            value=self.value,
            vor=self.vor,
            p_available_next=self.p_available_next,
            expected_loss=self.expected_loss,
            roster_fit=self.roster_fit,
            score=self.score,
            weekly_realized=list(self.weekly_realized),
        )


@dataclass
class LeagueSettings:
    sport: Sport = "basketball"
    n_teams: int = 12
    scoring: Scoring = "points"
    roster_slots: dict[str, int] = field(default_factory=dict)
    categories: tuple[str, ...] = ()
    invert_categories: tuple[str, ...] = ()
    punt_categories: tuple[str, ...] = ()
    snake: bool = True
    fit_weight: float = 0.25
    fp_weight: float = 1.0
    vor_weight: float = 0.0
    adp_noise: float = 4.0
    n_sims: int = 800
    fast_fit: bool = False
    n_regular_weeks: int = 16
    n_playoff_weeks: int = 3
    playoff_teams: int = 6

    def starting_slots(self) -> list[str]:
        slots: list[str] = []
        for slot, count in self.roster_slots.items():
            if slot == "BE":
                continue
            slots.extend([slot] * count)
        return slots

    def bench_slots(self) -> int:
        return int(self.roster_slots.get("BE", 0))

    def roster_size(self) -> int:
        return sum(self.roster_slots.values())


@dataclass
class DraftState:
    """Live or simulated draft board.

    `pick_number` is the next overall pick to be made (1-indexed).
    `user_slot` is the 1-indexed draft position (1 = first pick in round 1).
    """

    pick_number: int
    user_slot: int
    drafted_ids: set[str] = field(default_factory=set)
    user_roster_ids: list[str] = field(default_factory=list)
    rosters: dict[int, list[str]] = field(default_factory=dict)

    def copy(self) -> "DraftState":
        return DraftState(
            pick_number=self.pick_number,
            user_slot=self.user_slot,
            drafted_ids=set(self.drafted_ids),
            user_roster_ids=list(self.user_roster_ids),
            rosters={slot: list(ids) for slot, ids in self.rosters.items()},
        )
