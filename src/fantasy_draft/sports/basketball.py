from __future__ import annotations

from fantasy_draft.models import LeagueSettings, Player, Scoring

# ESPN-style 10-slot starting lineup + bench. UTIL is the FLEX analogue.
DEFAULT_SLOTS = {
    "PG": 1,
    "SG": 1,
    "SF": 1,
    "PF": 1,
    "C": 1,
    "G": 1,
    "F": 1,
    "UTIL": 2,
    "BE": 4,
}

SLOT_ACCEPTS: dict[str, set[str]] = {
    "PG": {"PG"},
    "SG": {"SG"},
    "SF": {"SF"},
    "PF": {"PF"},
    "C": {"C"},
    "G": {"PG", "SG"},
    "F": {"SF", "PF"},
    "UTIL": {"PG", "SG", "SF", "PF", "C"},
    "BE": {"PG", "SG", "SF", "PF", "C"},
}

NINE_CAT = ("pts", "reb", "ast", "stl", "blk", "fg_pct", "ft_pct", "tpm", "tov")


def BASKETBALL_SETTINGS(n_teams: int = 12, scoring: Scoring = "points") -> LeagueSettings:
    return LeagueSettings(
        sport="basketball",
        n_teams=n_teams,
        scoring=scoring,
        roster_slots=dict(DEFAULT_SLOTS),
        categories=NINE_CAT,
        invert_categories=("tov",),
        n_regular_weeks=16,
        n_playoff_weeks=3,
        playoff_teams=6,
    )


def basketball_eligible(player: Player, slot: str) -> bool:
    accepted = SLOT_ACCEPTS.get(slot)
    if not accepted:
        return False
    return bool(accepted.intersection(player.positions))
