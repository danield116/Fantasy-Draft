from pathlib import Path

import numpy as np

from fantasy_draft.backtest import backtest
from fantasy_draft.engine import DraftEngine
from fantasy_draft.models import DraftState, Player
from fantasy_draft.season import (
    attach_realized,
    evaluate_season,
    generate_season,
    lineup_score,
    load_season_csv,
)
from fantasy_draft.sports import default_settings


def test_lineup_uses_realized_not_projection():
    settings = default_settings("basketball", n_teams=2)
    settings.roster_slots = {"PG": 1, "C": 1, "BE": 0}
    star = Player(
        id="star",
        name="Star",
        positions=["PG"],
        primary_position="PG",
        adp=1,
        projected_points=50,
        weekly_realized=[0.0, 40.0],
    )
    bench = Player(
        id="big",
        name="Big",
        positions=["C"],
        primary_position="C",
        adp=2,
        projected_points=5,
        weekly_realized=[30.0, 1.0],
    )
    assert lineup_score([star, bench], settings, week=0) == 30.0
    assert lineup_score([star, bench], settings, week=1) == 41.0


def test_season_has_one_champion():
    players, settings = generate_season("basketball", n_teams=4, seed=3)
    settings.n_regular_weeks = 6
    settings.n_playoff_weeks = 2
    settings.playoff_teams = 2
    attach_realized(players, settings, np.random.default_rng(3))
    n = settings.roster_size()
    rosters = {slot: [] for slot in range(1, 5)}
    for i, player in enumerate(players[: 4 * n]):
        rosters[(i % 4) + 1].append(player.id)
    result = evaluate_season(rosters, players, settings)
    champs = [t.slot for t in result.teams.values() if t.champion]
    assert champs == [result.champion_slot]
    assert result.champion_slot in result.playoff_slots


def test_hybrid_ignores_realized_at_draft_time():
    players, settings = generate_season("basketball", n_teams=4, seed=4)
    settings.n_sims = 24
    settings.fast_fit = True
    engine = DraftEngine(players, settings)
    state = DraftState(pick_number=1, user_slot=1)
    first = engine.pick(state, rng=np.random.default_rng(0))
    for player in players:
        player.weekly_realized = [999.0] * 20
    second = engine.pick(state, rng=np.random.default_rng(0))
    assert first is not None and second is not None
    assert first.id == second.id


def test_backtest_adp_runs():
    report = backtest(
        policy_name="adp",
        n=3,
        n_teams=4,
        slot=1,
        mix="adp",
        seed=2,
        fast=True,
    )
    assert report.n == 3
    assert 0.0 <= report.championship_rate <= 1.0
    assert 0.0 <= report.playoff_rate <= 1.0


def test_csv_roundtrip(tmp_path: Path):
    settings = default_settings("basketball", n_teams=4)
    path = tmp_path / "season.csv"
    path.write_text(
        "id,name,positions,primary,adp,projected,week1,week2,week3\n"
        "1,A,PG,PG,1,40,3,3,3\n"
        "2,B,C,C,2,30,2,2,2\n",
        encoding="utf-8",
    )
    players = load_season_csv(path, settings)
    assert len(players) == 2
    assert players[0].weekly_realized == [3.0, 3.0, 3.0]
    assert players[0].projected_points == 40.0
