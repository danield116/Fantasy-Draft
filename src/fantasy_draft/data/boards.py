from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from fantasy_draft.data.names import normalize_name
from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.sports import default_settings


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_season_totals(path: Path) -> list[dict]:
    rows = []
    for row in _read_csv(path):
        rows.append(
            {
                "person_id": row["person_id"],
                "name": row["name"],
                "season": int(row["season"]),
                "fp": float(row["fp"]),
                "gp": int(float(row["gp"] or 0)),
                "minutes": float(row["minutes"] or 0),
                "primary": row.get("primary") or "SF",
                "positions": [p for p in (row.get("positions") or "").split("|") if p],
            }
        )
    return rows


def load_weekly(path: Path) -> dict[tuple[str, int], list[float]]:
    buckets: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    max_week = 0
    for row in _read_csv(path):
        pid, season, week = row["person_id"], int(row["season"]), int(row["week"])
        buckets[(pid, season)][week] = float(row["fp"])
        if week > max_week:
            max_week = week
    n_weeks = max(max_week + 1, 1)
    out: dict[tuple[str, int], list[float]] = {}
    for key, by_week in buckets.items():
        series = [0.0] * n_weeks
        for week, fp in by_week.items():
            if 0 <= week < n_weeks:
                series[week] = fp
        out[key] = series
    return out


def load_adp(path: Path) -> list[dict]:
    rows = []
    for row in _read_csv(path):
        rows.append(
            {
                "name": row["name"],
                "team": row.get("team") or "",
                "positions": [p for p in (row.get("positions") or "").split("|") if p],
                "primary": row.get("primary") or "SF",
                "espn_adp": float(row.get("espn_adp") or row.get("adp") or 999),
            }
        )
    return rows


def build_board(
    totals_path: str | Path,
    weekly_path: str | Path,
    season: int,
    adp_path: str | Path | None = None,
    n_teams: int = 12,
) -> tuple[list[Player], LeagueSettings]:
    """Prior-season totals = projection. This season's weeks = realized. No look-ahead.

    ADP: Hashtag ESPN file when provided (typically the current preseason list);
    otherwise last year's fantasy-point rank (how public rooms often behave).
    """
    totals_path, weekly_path = Path(totals_path), Path(weekly_path)
    totals = load_season_totals(totals_path)
    weekly = load_weekly(weekly_path)
    prior = [r for r in totals if r["season"] == season - 1]
    current = {r["person_id"]: r for r in totals if r["season"] == season}
    prior.sort(key=lambda r: r["fp"], reverse=True)

    adp_by_name: dict[str, dict] = {}
    if adp_path:
        for row in load_adp(Path(adp_path)):
            adp_by_name[normalize_name(row["name"])] = row

    players: list[Player] = []
    used_ids: set[str] = set()
    for rank, row in enumerate(prior, start=1):
        pid = row["person_id"]
        realized = weekly.get((pid, season), [])
        if not realized and pid not in current:
            # Played last year, not this year — still draftable as a bust/zero.
            realized = [0.0]
        adp_row = adp_by_name.get(normalize_name(row["name"]))
        adp = float(adp_row["espn_adp"]) if adp_row else float(rank)
        positions = row["positions"] or [row["primary"]]
        if adp_row and adp_row["positions"]:
            positions = adp_row["positions"]
        primary = (adp_row["primary"] if adp_row else row["primary"]) or positions[0]
        players.append(
            Player(
                id=pid,
                name=row["name"],
                positions=positions,
                primary_position=primary,
                adp=adp,
                team=adp_row["team"] if adp_row else "",
                projected_points=row["fp"],
                weekly_realized=realized,
            )
        )
        used_ids.add(pid)

    # Rookies / incoming names on the ADP list with no prior-season row.
    if adp_by_name:
        fp_by_rank = [p.projected_points for p in sorted(players, key=lambda p: p.adp)]
        for row in sorted(adp_by_name.values(), key=lambda r: r["espn_adp"]):
            key = normalize_name(row["name"])
            if any(normalize_name(p.name) == key for p in players):
                continue
            idx = min(int(row["espn_adp"]) - 1, len(fp_by_rank) - 1)
            implied = fp_by_rank[max(idx, 0)] if fp_by_rank else 400.0
            pid = f"adp-{key}"
            players.append(
                Player(
                    id=pid,
                    name=row["name"],
                    positions=row["positions"] or [row["primary"]],
                    primary_position=row["primary"],
                    adp=row["espn_adp"],
                    team=row["team"],
                    projected_points=implied,
                    weekly_realized=[0.0],
                )
            )

    players.sort(key=lambda p: p.adp)
    settings = default_settings("basketball", scoring="points", n_teams=n_teams)
    if players:
        n_weeks = max(len(p.weekly_realized) for p in players)
        settings.n_regular_weeks = max(min(n_weeks - 3, 18), 4)
        settings.n_playoff_weeks = min(3, max(n_weeks - settings.n_regular_weeks, 1))
        for player in players:
            if len(player.weekly_realized) < n_weeks:
                player.weekly_realized = player.weekly_realized + [0.0] * (
                    n_weeks - len(player.weekly_realized)
                )
    return players, settings
