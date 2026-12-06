from fantasy_draft.board import pick_owner, picks_until_next, upcoming_picks
from fantasy_draft.models import DraftState, LeagueSettings


def test_snake_owners():
    assert pick_owner(1, 12) == 1
    assert pick_owner(12, 12) == 12
    assert pick_owner(13, 12) == 12
    assert pick_owner(24, 12) == 1
    assert pick_owner(25, 12) == 1


def test_linear_owners():
    assert pick_owner(13, 12, snake=False) == 1
    assert pick_owner(24, 12, snake=False) == 12


def test_upcoming_and_gap():
    settings = LeagueSettings(n_teams=12, roster_slots={"PG": 1, "BE": 1})
    state = DraftState(pick_number=3, user_slot=3)
    assert upcoming_picks(state, settings, n=3)[0] == 3
    # User has 3, then 22 on a 12-team snake.
    assert picks_until_next(state, settings) == 22 - 3 - 1
