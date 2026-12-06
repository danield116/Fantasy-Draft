from __future__ import annotations

import numpy as np

from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.sports import default_settings

NBA_STARS = [
    ("Nikola Jokic", "C", "DEN"),
    ("Shai Gilgeous-Alexander", "PG", "OKC"),
    ("Luka Doncic", "PG", "LAL"),
    ("Giannis Antetokounmpo", "PF", "MIL"),
    ("Anthony Davis", "C", "DAL"),
    ("Jayson Tatum", "SF", "BOS"),
    ("Anthony Edwards", "SG", "MIN"),
    ("Victor Wembanyama", "C", "SAS"),
    ("Tyrese Haliburton", "PG", "IND"),
    ("Kevin Durant", "SF", "HOU"),
    ("Cade Cunningham", "PG", "DET"),
    ("Domantas Sabonis", "C", "SAC"),
    ("Jalen Brunson", "PG", "NYK"),
    ("Devin Booker", "SG", "PHX"),
    ("LeBron James", "SF", "LAL"),
    ("Stephen Curry", "PG", "GSW"),
    ("Karl-Anthony Towns", "C", "NYK"),
    ("Donovan Mitchell", "SG", "CLE"),
    ("Paolo Banchero", "PF", "ORL"),
    ("Scottie Barnes", "SF", "TOR"),
    ("Jalen Williams", "SF", "OKC"),
    ("Trae Young", "PG", "ATL"),
    ("Bam Adebayo", "C", "MIA"),
    ("Jaylen Brown", "SF", "BOS"),
    ("James Harden", "SG", "LAC"),
    ("Franz Wagner", "SF", "ORL"),
    ("Alperen Sengun", "C", "HOU"),
    ("LaMelo Ball", "PG", "CHA"),
    ("Zion Williamson", "PF", "NOP"),
    ("De'Aaron Fox", "PG", "SAS"),
]

NFL_STARS = [
    ("Ja'Marr Chase", "WR", "CIN"),
    ("Justin Jefferson", "WR", "MIN"),
    ("Bijan Robinson", "RB", "ATL"),
    ("CeeDee Lamb", "WR", "DAL"),
    ("Jahmyr Gibbs", "RB", "DET"),
    ("Amon-Ra St. Brown", "WR", "DET"),
    ("Saquon Barkley", "RB", "PHI"),
    ("Puka Nacua", "WR", "LAR"),
    ("Justin Herbert", "QB", "LAC"),
    ("Lamar Jackson", "QB", "BAL"),
    ("Brock Bowers", "TE", "LV"),
    ("Trey McBride", "TE", "ARI"),
    ("Buffalo", "DST", "BUF"),
    ("Ka'imi Fairbairn", "K", "HOU"),
]


def generate_players(
    settings: LeagueSettings,
    seed: int = 7,
    extra: int = 40,
) -> list[Player]:
    """Synthetic board with a decaying talent curve. Names in the head are real; the rest are fillers.

    Projections are SAMPLE DATA for engine development, not a forecasting model.
    """
    rng = np.random.default_rng(seed)
    if settings.sport == "football":
        return _football_players(settings, rng, extra)
    return _basketball_players(settings, rng, extra)


def generate_league(
    sport: str = "basketball",
    scoring: str = "points",
    n_teams: int = 12,
    seed: int = 7,
) -> tuple[list[Player], LeagueSettings]:
    settings = default_settings(sport, scoring=scoring, n_teams=n_teams)
    return generate_players(settings, seed=seed), settings


def _basketball_players(settings: LeagueSettings, rng: np.random.Generator, extra: int) -> list[Player]:
    primaries = ["PG", "SG", "SF", "PF", "C"]
    n = settings.n_teams * settings.roster_size() + extra
    players: list[Player] = []
    for i in range(n):
        primary = primaries[i % len(primaries)]
        if i < len(NBA_STARS):
            name, primary, team = NBA_STARS[i]
        else:
            name = f"{primary} Depth {i - len(NBA_STARS) + 1}"
            team = "FA"
        positions = [primary]
        if rng.random() < 0.28:
            if primary == "PG":
                positions.append("SG")
            elif primary == "SG":
                positions.append("SF")
            elif primary == "SF":
                positions.append("PF")
            elif primary == "PF":
                positions.append("C")
        talent = 72.0 * np.exp(-i / 38.0) + 8.0 + float(rng.normal(0, 1.2))
        pts = 28.0 * np.exp(-i / 45.0) + 8.0 + float(rng.normal(0, 0.8))
        reb = (12.0 if primary in {"C", "PF"} else 5.5) * np.exp(-i / 55.0) + float(rng.normal(0, 0.4))
        ast = (9.0 if primary == "PG" else 3.5) * np.exp(-i / 50.0) + float(rng.normal(0, 0.3))
        stl = 1.6 * np.exp(-i / 70.0) + 0.4
        blk = (2.2 if primary in {"C", "PF"} else 0.5) * np.exp(-i / 60.0)
        tov = 2.8 * np.exp(-i / 80.0) + 0.8
        stats = {
            "pts": max(pts, 4.0),
            "reb": max(reb, 1.5),
            "ast": max(ast, 0.8),
            "stl": max(stl, 0.2),
            "blk": max(blk, 0.05),
            "fg_pct": float(np.clip(0.46 + rng.normal(0, 0.03) + (0.04 if primary == "C" else 0), 0.38, 0.62)),
            "ft_pct": float(np.clip(0.78 + rng.normal(0, 0.04) - (0.08 if primary == "C" else 0), 0.55, 0.94)),
            "tpm": max(2.8 * np.exp(-i / 50.0) + (0.4 if primary in {"PG", "SG", "SF"} else 0.1), 0.1),
            "tov": max(tov, 0.5),
        }
        players.append(
            Player(
                id=f"nba-{i+1}",
                name=name,
                positions=positions,
                primary_position=primary,
                adp=float(i + 1) + float(rng.normal(0, 0.4)),
                team=team,
                stats=stats,
                projected_points=max(talent, 5.0),
            )
        )
    players.sort(key=lambda p: p.adp)
    return players


def _football_players(settings: LeagueSettings, rng: np.random.Generator, extra: int) -> list[Player]:
    # Positional mix roughly tracks a 12-team draft pool.
    sequence = (
        ["RB"] * 40
        + ["WR"] * 50
        + ["QB"] * 20
        + ["TE"] * 20
        + ["DST"] * 16
        + ["K"] * 16
    )
    n = settings.n_teams * settings.roster_size() + extra
    players: list[Player] = []
    for i in range(n):
        primary = sequence[i] if i < len(sequence) else ["RB", "WR", "QB", "TE"][i % 4]
        if i < len(NFL_STARS):
            name, primary, team = NFL_STARS[i]
        else:
            name = f"{primary} {i - len(NFL_STARS) + 1}"
            team = "FA"
        talent = 55.0 * np.exp(-i / 28.0) + 4.0 + float(rng.normal(0, 1.0))
        if primary in {"K", "DST"}:
            talent = 12.0 * np.exp(-(i - 80) / 18.0) + 6.0 if i > 70 else 8.0
        players.append(
            Player(
                id=f"nfl-{i+1}",
                name=name,
                positions=[primary],
                primary_position=primary,
                adp=float(i + 1) + float(rng.normal(0, 0.5)),
                team=team,
                projected_points=max(talent, 3.0),
            )
        )
    players.sort(key=lambda p: p.adp)
    return players
