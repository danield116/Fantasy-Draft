from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np
import typer
from dotenv import load_dotenv

from fantasy_draft.board import pick_owner
from fantasy_draft.engine import DraftEngine, Recommendation
from fantasy_draft.models import DraftState
from fantasy_draft.sample_data import generate_league

app = typer.Typer(no_args_is_help=True, add_completion=False)
load_dotenv()


def _print_recs(recs: list[Recommendation], pick_number: int) -> None:
    typer.echo(f"\nPick {pick_number} — top recommendations\n")
    typer.echo(
        f"{'#':>2}  {'Player':<28} {'Pos':<4} {'VOR':>7} {'P(next)':>8} {'E[loss]':>8} {'Fit':>7} {'Score':>7}"
    )
    typer.echo("-" * 88)
    for i, rec in enumerate(recs, start=1):
        p = rec.player
        typer.echo(
            f"{i:>2}  {p.name:<28} {p.primary_position:<4} {rec.vor:>7.2f} "
            f"{rec.p_available_next:>8.0%} {rec.expected_loss:>8.2f} {rec.roster_fit:>7.2f} {rec.score:>7.2f}"
        )
        typer.echo(f"    {rec.reason}")


@app.command()
def mock(
    sport: str = typer.Option("basketball", help="basketball or football"),
    scoring: str = typer.Option("points", help="points or categories"),
    teams: int = typer.Option(12, min=4, max=20),
    slot: int = typer.Option(3, help="Your 1-indexed draft slot"),
    seed: int = typer.Option(7),
    sims: int = typer.Option(400, help="Monte Carlo draws per user pick"),
    interactive: bool = typer.Option(False, help="Pause on your pick and choose an index"),
) -> None:
    """Run a full snake mock. CPU teams pick by ADP; you pick with the hybrid engine."""
    players, settings = generate_league(sport=sport, scoring=scoring, n_teams=teams, seed=seed)
    settings.n_sims = sims
    engine = DraftEngine(players, settings)
    rng = np.random.default_rng(seed)
    state = DraftState(pick_number=1, user_slot=slot, drafted_ids=set(), user_roster_ids=[], rosters={})
    total = teams * settings.roster_size()
    by_id = {p.id: p for p in players}

    typer.echo(
        f"Mock {sport} {scoring} draft · {teams} teams · slot {slot} · "
        f"replacement C/PG shown after first pick"
    )

    while state.pick_number <= total:
        owner = pick_owner(state.pick_number, teams, settings.snake)
        remaining = [p for p in players if p.id not in state.drafted_ids]
        if owner == slot:
            recs = engine.recommend(state, n=8, rng=rng)
            _print_recs(recs, state.pick_number)
            choice = recs[0].player if recs else remaining[0]
            if interactive and recs:
                idx = typer.prompt("Select recommendation index", default=1, type=int)
                idx = max(1, min(idx, len(recs)))
                choice = recs[idx - 1].player
            typer.echo(f">>> YOU pick {choice.name} ({choice.primary_position})  VOR={choice.vor:.2f}")
        else:
            choice = sorted(remaining, key=lambda p: p.adp)[0]
        state.drafted_ids.add(choice.id)
        state.rosters.setdefault(owner, []).append(choice.id)
        if owner == slot:
            state.user_roster_ids.append(choice.id)
        state.pick_number += 1

    typer.echo("\nYour roster")
    total_vor = 0.0
    for pid in state.user_roster_ids:
        p = by_id[pid]
        total_vor += p.vor
        typer.echo(f"  {p.primary_position:<4} {p.name:<28} VOR {p.vor:7.2f}  ADP {p.adp:6.1f}")
    typer.echo(f"\nSum of VOR: {total_vor:.1f}")


@app.command("espn-status")
def espn_status(
    slot: Optional[int] = typer.Option(None, help="Your 1-indexed draft slot"),
) -> None:
    """Fetch league settings + draft detail from ESPN's unofficial API (read-only)."""
    from fantasy_draft.espn import EspnClient, EspnConfigError

    user_slot = slot or int(os.getenv("ESPN_DRAFT_SLOT") or "1")
    try:
        with EspnClient.from_env() as client:
            snap = client.snapshot(user_slot=user_slot)
    except EspnConfigError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"ESPN request failed: {exc}")
        raise typer.Exit(code=1) from exc

    drafted = len(snap.state.drafted_ids)
    typer.echo(f"Sport: {snap.settings.sport}   teams: {snap.settings.n_teams}   scoring: {snap.settings.scoring}")
    typer.echo(f"Roster slots: {snap.settings.roster_slots}")
    typer.echo(f"Player pool: {len(snap.players)}   drafted: {drafted}   next pick: {snap.state.pick_number}")
    in_progress = bool(snap.raw_draft.get("inProgress"))
    typer.echo(f"draftDetail.inProgress: {in_progress}")
    if drafted == 0:
        typer.echo(
            "No picks yet (or live-room picks are not on mDraftDetail). "
            "The engine still works on a mock or a manually updated board."
        )


@app.command()
def watch(
    slot: int = typer.Option(..., help="Your 1-indexed draft slot"),
    interval: float = typer.Option(8.0, help="Polling interval in seconds"),
) -> None:
    """Poll ESPN draft detail and print a recommendation when it is your pick.

    Does not submit picks. If live-room picks never appear on mDraftDetail, stop
    and feed the board from the mock CLI or a manual JSON dump instead.
    """
    from fantasy_draft.espn import EspnClient, EspnConfigError

    try:
        client = EspnClient.from_env()
    except EspnConfigError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc

    seen = -1
    typer.echo(f"Watching league {client.league_id} as slot {slot}. Ctrl+C to stop.")
    try:
        while True:
            snap = client.snapshot(user_slot=slot)
            if len(snap.state.drafted_ids) == seen:
                time.sleep(interval)
                continue
            seen = len(snap.state.drafted_ids)
            if not snap.players:
                typer.echo("Empty player pool — check cookies / season year.")
                time.sleep(interval)
                continue
            engine = DraftEngine(snap.players, snap.settings)
            owner = pick_owner(snap.state.pick_number, snap.settings.n_teams, snap.settings.snake)
            typer.echo(
                f"\nBoard: pick {snap.state.pick_number} belongs to slot {owner}  "
                f"({seen} players drafted)"
            )
            if owner == slot:
                recs = engine.recommend(snap.state, n=8)
                _print_recs(recs, snap.state.pick_number)
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    finally:
        client.close()


if __name__ == "__main__":
    app()
