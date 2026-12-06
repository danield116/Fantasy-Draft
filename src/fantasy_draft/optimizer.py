from __future__ import annotations

from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.sports import eligible, slot_priority

try:
    import pulp
except ImportError:  # pragma: no cover
    pulp = None


def empty_slots(roster: list[Player], settings: LeagueSettings) -> list[str]:
    """Unfilled slots, dedicated positions first, then flex, then bench."""
    remaining = dict(settings.roster_slots)
    for player in roster:
        assigned = None
        for slot in slot_priority(settings.sport):
            if remaining.get(slot, 0) > 0 and eligible(player, slot, settings.sport):
                assigned = slot
                break
        if assigned:
            remaining[assigned] -= 1
    slots: list[str] = []
    for slot in slot_priority(settings.sport):
        slots.extend([slot] * remaining.get(slot, 0))
    return slots


def greedy_fill(
    roster: list[Player],
    pool: list[Player],
    settings: LeagueSettings,
    picks: int,
) -> float:
    slots = empty_slots(roster, settings)[: max(picks, 0)]
    unused = sorted(pool, key=lambda p: p.value, reverse=True)
    total = sum(p.value for p in roster)
    used: set[str] = set()
    for slot in slots:
        choice = next(
            (p for p in unused if p.id not in used and eligible(p, slot, settings.sport)),
            None,
        )
        if choice is None:
            continue
        used.add(choice.id)
        total += choice.value
    return total


def optimal_roster_value(
    roster: list[Player],
    pool: list[Player],
    settings: LeagueSettings,
    picks: int,
) -> float:
    """Max remaining-season value after filling empty slots with `picks` more players.

    Integer assignment of players to slots. Falls back to greedy if PuLP is missing
    or the solver fails.
    """
    if picks <= 0:
        return float(sum(p.value for p in roster))
    slots = empty_slots(roster, settings)
    if not slots:
        return float(sum(p.value for p in roster))
    slots = slots[:picks]
    if pulp is None or not pool:
        return greedy_fill(roster, pool, settings, picks)
    try:
        return _pulp_fill(roster, pool, settings, slots)
    except Exception:
        return greedy_fill(roster, pool, settings, picks)


def _binary_var(prob, name: str):
    """PuLP 2.x uses LpVariable(..., cat=); 4.x attaches vars via add_variable."""
    factory = getattr(prob, "add_variable", None)
    if callable(factory):
        return factory(name, cat="Binary")
    return pulp.LpVariable(name, cat="Binary")


def _pulp_fill(
    roster: list[Player],
    pool: list[Player],
    settings: LeagueSettings,
    slots: list[str],
) -> float:
    if pulp is None:
        raise RuntimeError("pulp missing")
    prob = pulp.LpProblem("roster_fill", pulp.LpMaximize)
    variables: dict[tuple[str, int], object] = {}
    for player in pool:
        for i, slot in enumerate(slots):
            if eligible(player, slot, settings.sport):
                safe_id = "".join(ch if ch.isalnum() else "_" for ch in player.id)
                variables[(player.id, i)] = _binary_var(prob, f"x_{safe_id}_{i}")
    if not variables:
        return greedy_fill(roster, pool, settings, len(slots))

    value_by_id = {p.id: p.value for p in pool}
    prob += pulp.lpSum(value_by_id[pid] * var for (pid, _), var in variables.items())

    for player in pool:
        related = [variables[(player.id, i)] for i, _ in enumerate(slots) if (player.id, i) in variables]
        if related:
            prob += pulp.lpSum(related) <= 1

    for i, _slot in enumerate(slots):
        related = [variables[(pid, i)] for (pid, j) in variables if j == i]
        if related:
            prob += pulp.lpSum(related) <= 1

    solver = getattr(pulp, "PULP_CBC_CMD", None)
    status = prob.solve(solver(msg=False)) if solver else prob.solve()
    status_name = pulp.LpStatus[status] if isinstance(status, int) else str(status)
    if "Optimal" not in status_name:
        raise RuntimeError(status_name)
    return float(sum(p.value for p in roster) + pulp.value(prob.objective))


def roster_fit(
    player: Player,
    roster: list[Player],
    pool: list[Player],
    settings: LeagueSettings,
    remaining_picks: int,
) -> float:
    """How much terminal roster value rises if we draft `player` now vs. not."""
    others = [p for p in pool if p.id != player.id]
    fill = greedy_fill if settings.fast_fit else optimal_roster_value
    with_player = fill(roster + [player], others, settings, max(remaining_picks - 1, 0))
    without = fill(roster, pool, settings, remaining_picks)
    return with_player - without
