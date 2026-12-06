from __future__ import annotations

from fantasy_draft.models import LeagueSettings, Player, Scoring

DEFAULT_SLOTS = {
    "QB": 1,
    "RB": 2,
    "WR": 2,
    "TE": 1,
    "FLEX": 1,
    "K": 1,
    "DST": 1,
    "BE": 6,
}

SLOT_ACCEPTS: dict[str, set[str]] = {
    "QB": {"QB"},
    "RB": {"RB"},
    "WR": {"WR"},
    "TE": {"TE"},
    "FLEX": {"RB", "WR", "TE"},
    "K": {"K"},
    "DST": {"DST"},
    "BE": {"QB", "RB", "WR", "TE", "K", "DST"},
}


def FOOTBALL_SETTINGS(n_teams: int = 12, scoring: Scoring = "points") -> LeagueSettings:
    return LeagueSettings(
        sport="football",
        n_teams=n_teams,
        scoring="points" if scoring == "points" else "points",
        roster_slots=dict(DEFAULT_SLOTS),
        categories=(),
        invert_categories=(),
        n_regular_weeks=14,
        n_playoff_weeks=3,
        playoff_teams=6,
    )


def football_eligible(player: Player, slot: str) -> bool:
    accepted = SLOT_ACCEPTS.get(slot)
    if not accepted:
        return False
    return bool(accepted.intersection(player.positions))
