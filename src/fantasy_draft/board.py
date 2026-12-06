from __future__ import annotations

from fantasy_draft.models import DraftState, LeagueSettings, Player


def pick_owner(pick_number: int, n_teams: int, snake: bool = True) -> int:
    """Return 1-indexed team slot that owns a 1-indexed overall pick."""
    if pick_number < 1 or n_teams < 2:
        raise ValueError("pick_number must be >= 1 and n_teams >= 2")
    rnd, pos = divmod(pick_number - 1, n_teams)
    if snake and rnd % 2 == 1:
        pos = n_teams - 1 - pos
    return pos + 1


def upcoming_picks(state: DraftState, settings: LeagueSettings, n: int = 8) -> list[int]:
    """Next overall pick numbers belonging to the user, including the current pick if it is theirs."""
    found: list[int] = []
    pick = state.pick_number
    roster_picks = settings.n_teams * settings.roster_size()
    while pick <= roster_picks and len(found) < n:
        if pick_owner(pick, settings.n_teams, settings.snake) == state.user_slot:
            found.append(pick)
        pick += 1
    return found


def picks_until_next(state: DraftState, settings: LeagueSettings) -> int:
    """Picks made by others before the user's next pick.

    If it is currently the user's pick, this is the gap until their *following* pick
    (used for 'will this player survive if I pass').
    """
    mine = upcoming_picks(state, settings, n=3)
    if not mine:
        return 0
    if mine[0] == state.pick_number:
        if len(mine) < 2:
            return 0
        return mine[1] - state.pick_number - 1
    return mine[0] - state.pick_number


def remaining_players(players: list[Player], state: DraftState) -> list[Player]:
    return [p for p in players if p.id not in state.drafted_ids]


def user_roster(players: list[Player], state: DraftState) -> list[Player]:
    by_id = {p.id: p for p in players}
    return [by_id[pid] for pid in state.user_roster_ids if pid in by_id]
