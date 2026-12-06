import numpy as np

from fantasy_draft.models import DraftState, Player
from fantasy_draft.monte_carlo import availability_by_next_pick
from fantasy_draft.sports import default_settings


def test_adp_one_is_unlikely_to_survive_a_long_gap():
    settings = default_settings("basketball", n_teams=12)
    settings.n_sims = 500
    settings.adp_noise = 2.0
    players = [
        Player(
            id=str(i),
            name=f"P{i}",
            positions=["PG"],
            primary_position="PG",
            adp=float(i),
            projected_points=50.0 - i,
            vor=20.0 - i * 0.1,
        )
        for i in range(1, 80)
    ]
    # Slot 1, currently pick 1: next user pick is 24, so 22 others pick if they pass.
    state = DraftState(pick_number=1, user_slot=1)
    rng = np.random.default_rng(0)
    probs = availability_by_next_pick(players, state, settings, rng=rng)
    assert probs["1"] < 0.15
    assert probs["70"] > 0.85
