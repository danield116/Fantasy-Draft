from fantasy_draft.data.adp_hashtag import parse_adp_text
from fantasy_draft.data.names import normalize_name
from fantasy_draft.data.scoring import game_fantasy_points, nba_season_start_year
from datetime import date


def test_normalize_name():
    assert normalize_name("Nikola Jokić") == normalize_name("Nikola Jokic")
    assert normalize_name("Shai Gilgeous-Alexander") == normalize_name("Shai Gilgeous Alexander")
    assert normalize_name("Jaren Jackson Jr.") == normalize_name("Jaren Jackson Jr")


def test_season_year_and_fp():
    assert nba_season_start_year(date(2026, 12, 5)) == 2026
    assert nba_season_start_year(date(2027, 4, 10)) == 2026
    fp = game_fantasy_points(
        {
            "points": "25",
            "reboundsTotal": "10",
            "assists": "8",
            "steals": "1",
            "blocks": "1",
            "turnovers": "3",
            "threePointersMade": "2",
        }
    )
    assert fp == 25 + 10 + 8 + 1 + 1 - 3 + 2


def test_parse_adp_snippet():
    text = (
        "Nikola Jokic DEN C 1.4 1 C 1.4 1 "
        "Victor Wembanyama SA C 2.0 2 C 3.0 2 "
        "Luka Doncic LAL PG SG 3.3 3 PG 3.6 4"
    )
    rows = parse_adp_text(text)
    names = [r["name"] for r in rows]
    assert "Nikola Jokic" in names
    assert "Victor Wembanyama" in names
    jokic = next(r for r in rows if r["name"] == "Nikola Jokic")
    assert jokic["espn_adp"] == 1.4
