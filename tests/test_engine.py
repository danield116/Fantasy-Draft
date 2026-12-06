import numpy as np

from fantasy_draft.engine import recommend
from fantasy_draft.models import DraftState
from fantasy_draft.sample_data import generate_league


def test_engine_returns_ranked_board():
    players, settings = generate_league("basketball", n_teams=8, seed=1)
    settings.n_sims = 80
    state = DraftState(pick_number=1, user_slot=1)
    recs = recommend(players, state, settings, n=5, rng=np.random.default_rng(1))
    assert len(recs) == 5
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert recs[0].player.name  # non-empty
    assert recs[0].vor != 0 or recs[0].expected_loss >= 0


def test_football_engine_runs():
    players, settings = generate_league("football", n_teams=8, seed=2)
    settings.n_sims = 60
    state = DraftState(pick_number=4, user_slot=4)
    recs = recommend(players, state, settings, n=3, rng=np.random.default_rng(2))
    assert recs
    assert recs[0].player.primary_position in {"QB", "RB", "WR", "TE", "K", "DST"}
