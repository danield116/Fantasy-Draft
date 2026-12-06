from __future__ import annotations

from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.sports import eligible, slot_priority


def _best_slot(player: Player, remaining_counts: dict[str, int], settings: LeagueSettings) -> str | None:
    for slot in slot_priority(settings.sport):
        if slot == "BE":
            continue
        if remaining_counts.get(slot, 0) > 0 and eligible(player, slot, settings.sport):
            return slot
    return None


def replacement_values(players: list[Player], settings: LeagueSettings) -> dict[str, float]:
    """Replacement = value of the last player to fill a starting slot at each primary position.

    All league starting lineups are filled greedily by value, dedicated slots first
    (PG before G before UTIL). That last starter at a position is the replacement player.
    """
    ranked = sorted(players, key=lambda p: p.value, reverse=True)
    remaining: dict[str, int] = {}
    for slot, count in settings.roster_slots.items():
        if slot == "BE":
            continue
        remaining[slot] = count * settings.n_teams

    last_by_pos: dict[str, float] = {}
    last_overall = 0.0
    for player in ranked:
        if sum(remaining.values()) <= 0:
            break
        slot = _best_slot(player, remaining, settings)
        if slot is None:
            continue
        remaining[slot] -= 1
        last_by_pos[player.primary_position] = player.value
        last_overall = player.value

    if not last_overall and ranked:
        last_overall = ranked[-1].value
    positions = {p.primary_position for p in players}
    return {pos: last_by_pos.get(pos, last_overall) for pos in positions}


def assign_vor(players: list[Player], settings: LeagueSettings) -> dict[str, float]:
    repl = replacement_values(players, settings)
    for player in players:
        player.vor = player.value - repl.get(player.primary_position, 0.0)
    return repl
