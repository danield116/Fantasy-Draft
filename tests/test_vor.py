from fantasy_draft.models import Player
from fantasy_draft.sports import default_settings
from fantasy_draft.value import assign_values
from fantasy_draft.vor import assign_vor


def _players():
    # Two PGs far above replacement, a pile of replacement-level PGs and Cs.
    out = []
    for i in range(1, 25):
        out.append(
            Player(
                id=f"pg{i}",
                name=f"PG{i}",
                positions=["PG"],
                primary_position="PG",
                adp=float(i),
                projected_points=40.0 - i if i <= 2 else 10.0 - i * 0.05,
            )
        )
    for i in range(1, 25):
        out.append(
            Player(
                id=f"c{i}",
                name=f"C{i}",
                positions=["C"],
                primary_position="C",
                adp=50.0 + i,
                projected_points=20.0 - i * 0.2,
            )
        )
    return out


def test_stars_have_positive_vor():
    settings = default_settings("basketball", n_teams=4)
    settings.roster_slots = {"PG": 1, "C": 1, "UTIL": 1, "BE": 1}
    players = _players()
    assign_values(players, settings)
    assign_vor(players, settings)
    by_id = {p.id: p for p in players}
    assert by_id["pg1"].vor > by_id["pg10"].vor
    assert by_id["pg1"].vor > 5


def test_category_invert_turnovers():
    settings = default_settings("basketball", scoring="categories", n_teams=4)
    settings.roster_slots = {"PG": 1, "C": 1, "BE": 1}
    settings.categories = ("pts", "tov")
    settings.invert_categories = ("tov",)
    a = Player(
        id="a",
        name="Clean",
        positions=["PG"],
        primary_position="PG",
        adp=1,
        stats={"pts": 20.0, "tov": 1.0},
    )
    b = Player(
        id="b",
        name="Careless",
        positions=["PG"],
        primary_position="PG",
        adp=2,
        stats={"pts": 20.0, "tov": 5.0},
    )
    filler = [
        Player(
            id=f"f{i}",
            name=f"F{i}",
            positions=["C"],
            primary_position="C",
            adp=10 + i,
            stats={"pts": 10.0, "tov": 2.0},
        )
        for i in range(12)
    ]
    players = [a, b, *filler]
    assign_values(players, settings)
    assert a.value > b.value
