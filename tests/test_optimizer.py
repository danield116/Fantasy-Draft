from fantasy_draft.models import Player
from fantasy_draft.optimizer import empty_slots, greedy_fill, optimal_roster_value
from fantasy_draft.sports import default_settings


def test_empty_slots_prefer_dedicated_positions():
    settings = default_settings("basketball", n_teams=2)
    settings.roster_slots = {"PG": 1, "C": 1, "UTIL": 1, "BE": 1}
    roster = [
        Player(id="1", name="Guard", positions=["PG"], primary_position="PG", adp=1, value=10),
    ]
    slots = empty_slots(roster, settings)
    assert slots[0] == "C"


def test_lp_will_not_put_center_at_point_guard():
    settings = default_settings("basketball", n_teams=2)
    settings.roster_slots = {"PG": 1, "C": 1, "BE": 0}
    roster: list[Player] = []
    pg = Player(id="pg", name="PG", positions=["PG"], primary_position="PG", adp=2, value=8)
    c = Player(id="c", name="C", positions=["C"], primary_position="C", adp=1, value=30)
    # Only one pick left and the empty dedicated slot is PG first — C cannot fill it.
    value = optimal_roster_value(roster, [c, pg], settings, picks=1)
    greedy = greedy_fill(roster, [c, pg], settings, picks=1)
    assert value == greedy
    # With two picks both get filled.
    both = optimal_roster_value(roster, [c, pg], settings, picks=2)
    assert both == 38
