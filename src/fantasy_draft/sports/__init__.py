from fantasy_draft.sports.basketball import BASKETBALL_SETTINGS, basketball_eligible
from fantasy_draft.sports.football import FOOTBALL_SETTINGS, football_eligible
from fantasy_draft.models import LeagueSettings, Player


def default_settings(sport: str, scoring: str = "points", n_teams: int = 12) -> LeagueSettings:
    if sport == "football":
        settings = FOOTBALL_SETTINGS(n_teams=n_teams, scoring=scoring)  # type: ignore[arg-type]
    elif sport == "basketball":
        settings = BASKETBALL_SETTINGS(n_teams=n_teams, scoring=scoring)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported sport: {sport}")
    return settings


def eligible(player: Player, slot: str, sport: str) -> bool:
    if sport == "football":
        return football_eligible(player, slot)
    return basketball_eligible(player, slot)


def slot_priority(sport: str) -> tuple[str, ...]:
    if sport == "football":
        return ("QB", "RB", "WR", "TE", "FLEX", "K", "DST", "BE")
    return ("PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "BE")
