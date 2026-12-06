from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from fantasy_draft.data.scoring import (
    game_fantasy_points,
    nba_season_start_year,
    parse_game_date,
    season_week,
)

REGULAR = {"regular season"}
MIN_SEASON = 2017


def _pos_from_flags(row: dict) -> tuple[str, list[str]]:
    guard = str(row.get("guard", "0")) in {"1", "true", "True"}
    forward = str(row.get("forward", "0")) in {"1", "true", "True"}
    center = str(row.get("center", "0")) in {"1", "true", "True"}
    positions: list[str] = []
    if guard:
        positions.extend(["PG", "SG"])
    if forward:
        positions.extend(["SF", "PF"])
    if center:
        positions.append("C")
    if not positions:
        positions = ["SF"]
    primary = "C" if center else "PG" if guard and not forward else "PF" if forward else positions[0]
    return primary, positions


def load_player_meta(zip_path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("Players.csv") as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
            for row in csv.DictReader(text):
                pid = str(row.get("personId") or "")
                if not pid:
                    continue
                primary, positions = _pos_from_flags(row)
                name = f"{row.get('firstName', '')} {row.get('lastName', '')}".strip()
                meta[pid] = {"name": name, "primary": primary, "positions": positions}
    return meta


def ingest_weekly(
    zip_path: str | Path,
    out_dir: str | Path,
    min_season: int = MIN_SEASON,
) -> tuple[Path, Path]:
    """Stream PlayerStatistics.csv from the archive into compact season/week tables."""
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weekly_path = out_dir / "weekly_fp.csv"
    totals_path = out_dir / "season_totals.csv"
    meta = load_player_meta(zip_path)

    weekly: dict[tuple[str, int, int], dict] = {}
    names: dict[str, str] = {}
    pos_votes: dict[str, Counter] = defaultdict(Counter)

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("PlayerStatistics.csv") as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
            for row in csv.DictReader(text):
                gtype = (row.get("gameType") or "").strip().lower()
                if gtype not in REGULAR:
                    continue
                game = parse_game_date(row)
                if game is None:
                    continue
                season = nba_season_start_year(game)
                if season < min_season:
                    continue
                pid = str(row.get("personId") or "")
                if not pid:
                    continue
                week = season_week(game, season)
                fp = game_fantasy_points(row)
                key = (pid, season, week)
                bucket = weekly.get(key)
                if bucket is None:
                    bucket = {
                        "person_id": pid,
                        "season": season,
                        "week": week,
                        "fp": 0.0,
                        "gp": 0,
                        "minutes": 0.0,
                    }
                    weekly[key] = bucket
                bucket["fp"] += fp
                bucket["gp"] += 1
                bucket["minutes"] += _minutes(row)
                names[pid] = f"{row.get('firstName', '')} {row.get('lastName', '')}".strip() or names.get(pid, pid)
                start = (row.get("startingPosition") or "").strip().upper()
                if start in {"PG", "SG", "SF", "PF", "C"}:
                    pos_votes[pid][start] += 1

    with weekly_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["person_id", "name", "season", "week", "fp", "gp", "minutes"])
        writer.writeheader()
        for key in sorted(weekly, key=lambda k: (k[1], k[0], k[2])):
            row = weekly[key]
            writer.writerow(
                {
                    "person_id": row["person_id"],
                    "name": names.get(row["person_id"], row["person_id"]),
                    "season": row["season"],
                    "week": row["week"],
                    "fp": round(row["fp"], 3),
                    "gp": row["gp"],
                    "minutes": round(row["minutes"], 2),
                }
            )

    totals: dict[tuple[str, int], dict] = {}
    for (pid, season, _week), row in weekly.items():
        acc = totals.setdefault(
            (pid, season),
            {"person_id": pid, "season": season, "fp": 0.0, "gp": 0, "minutes": 0.0},
        )
        acc["fp"] += row["fp"]
        acc["gp"] += row["gp"]
        acc["minutes"] += row["minutes"]

    with totals_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["person_id", "name", "season", "fp", "gp", "minutes", "primary", "positions"],
        )
        writer.writeheader()
        for pid, season in sorted(totals, key=lambda k: (k[1], -totals[k]["fp"])):
            acc = totals[(pid, season)]
            info = meta.get(pid, {})
            voted = pos_votes.get(pid)
            primary = voted.most_common(1)[0][0] if voted else info.get("primary", "SF")
            positions = info.get("positions") or [primary]
            if primary not in positions:
                positions = [primary, *positions]
            writer.writerow(
                {
                    "person_id": pid,
                    "name": names.get(pid, info.get("name", pid)),
                    "season": season,
                    "fp": round(acc["fp"], 3),
                    "gp": acc["gp"],
                    "minutes": round(acc["minutes"], 2),
                    "primary": primary,
                    "positions": "|".join(positions),
                }
            )
    return weekly_path, totals_path


def _minutes(row: dict) -> float:
    raw = row.get("numMinutes") or 0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0
