from __future__ import annotations

from datetime import date, datetime

# ESPN-style H2H points (counting stats). Tune later if your league differs.
DEFAULT_WEIGHTS = {
    "points": 1.0,
    "reboundsTotal": 1.0,
    "assists": 1.0,
    "steals": 1.0,
    "blocks": 1.0,
    "turnovers": -1.0,
    "threePointersMade": 1.0,
}


def _f(row: dict, key: str) -> float:
    raw = row.get(key, "") or 0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def game_fantasy_points(row: dict, weights: dict[str, float] | None = None) -> float:
    w = weights or DEFAULT_WEIGHTS
    return sum(w.get(key, 0.0) * _f(row, key) for key in w)


def parse_game_date(row: dict) -> date | None:
    raw = (row.get("gameDate") or row.get("gameDateTimeEst") or "").strip()
    if not raw:
        return None
    raw = raw.replace("T", " ")[:10]
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        return None


def nba_season_start_year(game: date) -> int:
    """2026-10-22 and 2027-04-10 both belong to the 2026-27 season → 2026."""
    return game.year if game.month >= 8 else game.year - 1


def season_week(game: date, season: int) -> int:
    start = date(season, 10, 1)
    return max(0, min((game - start).days // 7, 30))
