from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.sample_data import generate_league
from fantasy_draft.sports import eligible, slot_priority


def attach_realized(
    players: list[Player],
    settings: LeagueSettings,
    rng: np.random.Generator,
    injury_rate: float = 0.08,
) -> None:
    """Sample weekly *realized* points from pre-season projections.

    Draft agents never see this array. Each trial should call this with a new rng
    (synthetic seasons) or load a frozen CSV (historical seasons).
    """
    n_weeks = settings.n_regular_weeks + settings.n_playoff_weeks
    n_weeks = max(n_weeks, 1)
    for player in players:
        base = float(player.projected_points) / max(settings.n_regular_weeks, 1)
        bye_week = int(rng.integers(0, max(settings.n_regular_weeks, 1))) if settings.sport == "football" else -1
        weekly: list[float] = []
        for week in range(n_weeks):
            if week == bye_week or rng.random() < injury_rate:
                weekly.append(0.0)
            else:
                weekly.append(float(max(0.0, base * (1.0 + rng.normal(0.0, 0.22)))))
        player.weekly_realized = weekly


def generate_season(
    sport: str = "basketball",
    scoring: str = "points",
    n_teams: int = 12,
    seed: int = 7,
    realized_seed: int | None = None,
) -> tuple[list[Player], LeagueSettings]:
    players, settings = generate_league(sport=sport, scoring=scoring, n_teams=n_teams, seed=seed)
    rng = np.random.default_rng(seed if realized_seed is None else realized_seed)
    attach_realized(players, settings, rng)
    return players, settings


def load_season_csv(path: str | Path, settings: LeagueSettings) -> list[Player]:
    """CSV columns: id,name,positions,primary,adp,projected,week1,week2,...

    `positions` is pipe-separated (PG|SG). Weekly columns are realized fantasy points.
    """
    players: list[Player] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {path}")
        week_cols = [c for c in reader.fieldnames if c.lower().startswith("week")]
        for row in reader:
            positions = [p.strip() for p in row.get("positions", "").split("|") if p.strip()]
            primary = row.get("primary") or (positions[0] if positions else "UTIL")
            weekly = [float(row[c] or 0.0) for c in week_cols]
            players.append(
                Player(
                    id=str(row["id"]),
                    name=row.get("name") or row["id"],
                    positions=positions or [primary],
                    primary_position=primary,
                    adp=float(row.get("adp") or 999.0),
                    team=row.get("team") or "",
                    projected_points=float(row.get("projected") or 0.0),
                    weekly_realized=weekly,
                )
            )
    if players and players[0].weekly_realized:
        n = len(players[0].weekly_realized)
        settings.n_regular_weeks = min(settings.n_regular_weeks, max(n - settings.n_playoff_weeks, 1))
    return players


def week_points(player: Player, week: int) -> float:
    if week < 0 or week >= len(player.weekly_realized):
        return 0.0
    return float(player.weekly_realized[week])


def lineup_score(roster: list[Player], settings: LeagueSettings, week: int) -> float:
    """Optimal starting lineup this week from realized points (injuries/byes = 0)."""
    remaining = {slot: count for slot, count in settings.roster_slots.items() if slot != "BE"}
    unused = sorted(roster, key=lambda p: week_points(p, week), reverse=True)
    total = 0.0
    used: set[str] = set()
    for slot in slot_priority(settings.sport):
        if slot == "BE":
            continue
        for _ in range(remaining.get(slot, 0)):
            choice = next(
                (p for p in unused if p.id not in used and eligible(p, slot, settings.sport)),
                None,
            )
            if choice is None:
                continue
            used.add(choice.id)
            total += week_points(choice, week)
    return total


def round_robin_pairs(n_teams: int, week: int) -> list[tuple[int, int]]:
    """Circle method. Team ids are 1-indexed. Bye if odd n (not used in even leagues)."""
    teams = list(range(1, n_teams + 1))
    if n_teams % 2 == 1:
        teams.append(0)
    n = len(teams)
    rotation = teams[1:]
    k = week % (n - 1)
    rotated = [teams[0]] + rotation[k:] + rotation[:k]
    pairs: list[tuple[int, int]] = []
    for i in range(n // 2):
        a, b = rotated[i], rotated[-(i + 1)]
        if a == 0 or b == 0:
            continue
        pairs.append((a, b))
    return pairs


@dataclass
class TeamSeason:
    slot: int
    wins: int = 0
    losses: int = 0
    points_for: float = 0.0
    weekly: list[float] = field(default_factory=list)
    playoff: bool = False
    champion: bool = False
    runner_up: bool = False


@dataclass
class SeasonResult:
    teams: dict[int, TeamSeason]
    champion_slot: int
    playoff_slots: list[int]


def evaluate_season(
    rosters: dict[int, list[str]],
    players: list[Player],
    settings: LeagueSettings,
) -> SeasonResult:
    by_id = {p.id: p for p in players}
    slots = sorted(rosters)
    teams = {slot: TeamSeason(slot=slot) for slot in slots}
    n_teams = settings.n_teams
    n_reg = settings.n_regular_weeks

    for week in range(n_reg):
        scores = {}
        for slot in slots:
            roster = [by_id[pid] for pid in rosters.get(slot, []) if pid in by_id]
            scores[slot] = lineup_score(roster, settings, week)
            teams[slot].weekly.append(scores[slot])
            teams[slot].points_for += scores[slot]
        for a, b in round_robin_pairs(n_teams, week):
            if a not in scores or b not in scores:
                continue
            if scores[a] > scores[b]:
                teams[a].wins += 1
                teams[b].losses += 1
            elif scores[b] > scores[a]:
                teams[b].wins += 1
                teams[a].losses += 1
            elif a < b:
                teams[a].wins += 1
                teams[b].losses += 1
            else:
                teams[b].wins += 1
                teams[a].losses += 1

    ranked = sorted(slots, key=lambda s: (teams[s].wins, teams[s].points_for), reverse=True)
    n_playoff = min(settings.playoff_teams, len(ranked))
    if n_teams <= 6:
        n_playoff = min(n_playoff, max(2, n_teams // 2))
    if n_playoff < 2:
        n_playoff = min(2, len(ranked))
    playoff = ranked[:n_playoff]
    for slot in playoff:
        teams[slot].playoff = True

    champion = _run_playoffs(playoff, teams, by_id, rosters, settings, start_week=n_reg)
    teams[champion].champion = True
    return SeasonResult(teams=teams, champion_slot=champion, playoff_slots=playoff)


def _run_playoffs(
    seeds: list[int],
    teams: dict[int, TeamSeason],
    by_id: dict[str, Player],
    rosters: dict[int, list[str]],
    settings: LeagueSettings,
    start_week: int,
) -> int:
    """Single elimination. Odd fields give a bye to the highest remaining seed."""
    if not seeds:
        return 1
    if len(seeds) == 1:
        return seeds[0]

    remaining = list(seeds)
    week = start_week
    last_loser: int | None = None
    max_week = start_week + max(settings.n_playoff_weeks, 1)

    def score(slot: int, at_week: int) -> float:
        roster = [by_id[pid] for pid in rosters.get(slot, []) if pid in by_id]
        return lineup_score(roster, settings, at_week)

    while len(remaining) > 1:
        remaining = sorted(remaining, key=seeds.index)
        advance: list[int] = []
        playing = list(remaining)
        if len(playing) % 2 == 1:
            advance.append(playing[0])
            playing = playing[1:]
        for i in range(len(playing) // 2):
            high, low = playing[i], playing[-(i + 1)]
            if score(high, week) >= score(low, week):
                advance.append(high)
                last_loser = low
            else:
                advance.append(low)
                last_loser = high
        remaining = advance
        week += 1
        if week >= max_week and len(remaining) > 1:
            remaining = [sorted(remaining, key=seeds.index)[0]]
            break

    if last_loser is not None:
        teams[last_loser].runner_up = True
    return remaining[0]
