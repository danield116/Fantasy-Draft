from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np
import typer
from dotenv import load_dotenv

from pathlib import Path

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


@app.command()
def backtest(
    policy: str = typer.Option("hybrid", help="hybrid, adp, espn-rank, vor, mcts, ppo, hoard-PG, ..."),
    compare: str = typer.Option("", help="Comma-separated extra policies to run"),
    n: int = typer.Option(40, min=1, help="Draft+season trials"),
    sport: str = typer.Option("basketball"),
    scoring: str = typer.Option("points"),
    teams: int = typer.Option(8, min=4, max=20),
    slot: int = typer.Option(3),
    mix: str = typer.Option("room", help="room | adp | ranks"),
    seed: int = typer.Option(0),
    csv: Optional[str] = typer.Option(None, help="Historical season CSV (see docs/BACKTEST_AND_RL.md)"),
    season: Optional[int] = typer.Option(None, help="NBA start year, e.g. 2025 for 2025-26. Uses ingested archive."),
    fast: bool = typer.Option(True, help="Greedy roster-fit instead of CBC each pick"),
) -> None:
    """Replay many drafts and score championship / playoff rate on realized weeks.

    Draft policies see only pre-season projections + ADP. Weekly realized points
    are applied after the draft (no look-ahead).
    """
    from fantasy_draft.backtest import backtest as run_backtest
    from fantasy_draft.season import generate_season, load_season_csv
    from fantasy_draft.sports import default_settings

    names = [policy] + [p.strip() for p in compare.split(",") if p.strip()]
    settings = default_settings(sport, scoring=scoring, n_teams=teams)
    players = None
    resample = True
    if season is not None:
        players, settings = _real_board(season, teams)
        resample = False
    elif csv:
        players = load_season_csv(csv, settings)
        resample = False
    else:
        players, settings = generate_season(sport=sport, scoring=scoring, n_teams=teams, seed=seed)
        resample = True

    typer.echo(f"{'policy':<14} {'n':>4}  {'champ':>8}  {'playoff':>8}  {'wins':>6}  {'points':>8}")
    typer.echo("-" * 56)
    for name in names:
        report = run_backtest(
            policy_name=name,
            n=n,
            sport=sport,
            scoring=scoring,
            n_teams=teams,
            slot=slot,
            mix=mix,
            seed=seed,
            resample_realized=resample,
            players=players,
            settings=settings,
            fast=fast,
        )
        typer.echo(
            f"{report.policy:<14} {report.n:>4}  {report.championship_rate:>7.1%}  "
            f"{report.playoff_rate:>7.1%}  {report.mean_wins:>6.2f}  {report.mean_points:>8.1f}"
        )


def _processed_dir() -> Path:
    return Path("data/processed")


def _real_board(season: int, teams: int):
    from fantasy_draft.data.boards import build_board

    processed = _processed_dir()
    totals = processed / "season_totals.csv"
    weekly = processed / "weekly_fp.csv"
    if not totals.exists() or not weekly.exists():
        raise typer.BadParameter("Run `fantasy-draft ingest` first (needs the NBA zip + ADP PDF).")
    adp = processed / "adp_espn.csv"
    # Hashtag file is the current preseason list (2026-27). Older seasons use
    # prior-year fantasy-point rank as an ADP stand-in so we do not leak future ADP.
    use_adp = adp.exists() and season >= 2026
    return build_board(
        totals,
        weekly,
        season=season,
        adp_path=adp if use_adp else None,
        n_teams=teams,
    )


@app.command()
def ingest(
    zip_path: str = typer.Option("archive (3).zip", "--zip"),
    adp_pdf: str = typer.Option(
        "Fantasy Basketball ADP Data _ Hashtag Basketball.pdf",
        "--adp-pdf",
    ),
    min_season: int = typer.Option(2017),
) -> None:
    """Turn the NBA box-score zip + Hashtag ADP PDF into processed CSVs."""
    from fantasy_draft.data.adp_hashtag import ingest_adp_pdf
    from fantasy_draft.data.nba_archive import ingest_weekly

    out = _processed_dir()
    typer.echo(f"Ingesting box scores from {zip_path} (seasons {min_season}+)...")
    weekly, totals = ingest_weekly(zip_path, out, min_season=min_season)
    typer.echo(f"  wrote {weekly}")
    typer.echo(f"  wrote {totals}")
    pdf = Path(adp_pdf)
    if pdf.exists():
        adp_csv = ingest_adp_pdf(pdf, out / "adp_espn.csv")
        typer.echo(f"  wrote {adp_csv}")
    else:
        typer.echo(f"  skipped ADP PDF (missing {pdf})")


@app.command()
def calibrate(
    season: int = typer.Option(2025, help="Holdout NBA start year (projection = prior season)"),
    n: int = typer.Option(12, min=2),
    teams: int = typer.Option(10, min=4, max=14),
    slot: int = typer.Option(5),
    seed: int = typer.Option(0),
) -> None:
    """Search fp/vor/fit weights to maximize realized starting-lineup fantasy points."""
    from fantasy_draft.calibrate import calibrate as run_calibrate

    players, settings = _real_board(season, teams)
    typer.echo(f"Calibrating on {season}-{season+1} ({len(players)} players, {n} drafts/cell)...")
    typer.echo("Objective: mean realized lineup FP. Slot is a constraint via ADP, not the score.")
    rows = run_calibrate(players, settings, n=n, slot=slot, seed=seed)
    typer.echo(f"{'fp':>5} {'vor':>5} {'fit':>5}  {'points':>9}  {'champ':>7}  {'playoff':>8}  {'wins':>6}")
    typer.echo("-" * 58)
    for row in rows[:12]:
        typer.echo(
            f"{row.fp_weight:>5.2f} {row.vor_weight:>5.2f} {row.fit_weight:>5.2f}  "
            f"{row.mean_points:>9.1f}  {row.championship_rate:>6.1%}  {row.playoff_rate:>7.1%}  {row.mean_wins:>6.2f}"
        )
    best = rows[0]
    typer.echo(
        f"\nBest: fp_weight={best.fp_weight} vor_weight={best.vor_weight} "
        f"fit_weight={best.fit_weight}  ({best.mean_points:.1f} FP)"
    )


@app.command()
def board(
    season: int = typer.Option(2026),
    teams: int = typer.Option(12),
    slot: int = typer.Option(3),
    top: int = typer.Option(15),
) -> None:
    """Print the current hybrid board for a real season (Hashtag ADP + prior-year FP)."""
    from fantasy_draft.engine import DraftEngine
    from fantasy_draft.models import DraftState

    players, settings = _real_board(season, teams)
    settings.fast_fit = True
    settings.n_sims = 120
    engine = DraftEngine(players, settings)
    rng = np.random.default_rng(0)
    from fantasy_draft.agents import NoisyADP
    from fantasy_draft.board import pick_owner
    from fantasy_draft.draft import apply_pick

    state = DraftState(pick_number=1, user_slot=slot)
    bots = NoisyADP(sigma=0.0)
    while state.pick_number < slot:
        owner = pick_owner(state.pick_number, settings.n_teams, settings.snake)
        choice = bots.choose(players, state, settings, rng)
        apply_pick(state, choice, owner)
    recs = engine.recommend(state, n=top)
    taken = ", ".join(
        next(p.name for p in players if p.id == pid)
        for pid in list(state.drafted_ids)[: slot - 1]
    )
    typer.echo(f"{season}-{season+1} board · {len(players)} players · slot {slot} · pick {state.pick_number}")
    if taken:
        typer.echo(f"Already off the board (strict ADP): {taken}")
    _print_recs(recs, state.pick_number)


@app.command("train-rl")
def train_rl(
    episodes: int = typer.Option(80, min=2),
    sport: str = typer.Option("basketball"),
    teams: int = typer.Option(8, min=4, max=12),
    slot: int = typer.Option(3),
    seed: int = typer.Option(0),
    out: str = typer.Option("artifacts/ppo.npz"),
    shaping: bool = typer.Option(True, help="Add playoff/champ bonus on top of fantasy points"),
    season: Optional[int] = typer.Option(None, help="Train on a real ingested season"),
) -> None:
    """Train a masked PPO policy. Reward is realized lineup FP (plus optional champ bonus)."""
    from fantasy_draft.rl.env import DraftEnv
    from fantasy_draft.rl.ppo import train_ppo
    from fantasy_draft.season import generate_season

    if season is not None:
        players, settings = _real_board(season, teams)
    else:
        players, settings = generate_season(sport=sport, n_teams=teams, seed=seed)
    settings.fast_fit = True
    settings.n_sims = 32
    env = DraftEnv(players, settings, user_slot=slot, mix="room", shaping=shaping)
    typer.echo(f"Training masked PPO for {episodes} episodes ({teams} teams, slot {slot})...")
    policy = train_ppo(env, episodes=episodes, seed=seed, shaping=shaping)
    path = Path(out)
    policy.save(path)
    typer.echo(f"Saved {path}")


if __name__ == "__main__":
    app()
