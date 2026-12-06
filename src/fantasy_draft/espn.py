from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import httpx

from fantasy_draft.models import DraftState, LeagueSettings, Player
from fantasy_draft.sports import default_settings

GAME_CODES = {"basketball": "fba", "football": "ffl"}

# ESPN basketball defaultPositionId. Football uses a different map.
BASKETBALL_POSITION = {1: "PG", 2: "SG", 3: "SF", 4: "PF", 5: "C"}
FOOTBALL_POSITION = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}

# Eligible slot ids used by ESPN's player object (subset).
BASKETBALL_SLOT_ID = {
    0: "PG",
    1: "SG",
    2: "SF",
    3: "PF",
    4: "C",
    5: "G",
    6: "F",
    11: "UTIL",
    12: "BE",
}
FOOTBALL_SLOT_ID = {
    0: "QB",
    2: "RB",
    4: "WR",
    6: "TE",
    16: "DST",
    17: "K",
    23: "FLEX",
    20: "BE",
}

READS_BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games"


class EspnConfigError(RuntimeError):
    pass


@dataclass
class LeagueSnapshot:
    settings: LeagueSettings
    players: list[Player]
    state: DraftState
    raw_draft: dict[str, Any]


class EspnClient:
    """Read-only client for ESPN's unofficial fantasy API.

    Live draft *submission* is intentionally not implemented: the draft room uses a
    separate undocumented transport, and auto-picking is the ToS-risky part. This
    client polls league views (`mSettings`, `mDraftDetail`, player pool) so the
    engine can recommend; you still click the pick.
    """

    def __init__(
        self,
        league_id: int,
        season: int,
        sport: str = "basketball",
        swid: str | None = None,
        espn_s2: str | None = None,
        timeout: float = 20.0,
    ):
        if sport not in GAME_CODES:
            raise ValueError(f"Unsupported sport: {sport}")
        self.league_id = league_id
        self.season = season
        self.sport = sport
        self.game = GAME_CODES[sport]
        cookies: dict[str, str] = {}
        if swid:
            cookies["SWID"] = swid if swid.startswith("{") else swid
        if espn_s2:
            cookies["espn_s2"] = unquote(espn_s2)
        self._client = httpx.Client(
            timeout=timeout,
            cookies=cookies or None,
            headers={
                "Accept": "application/json",
                "User-Agent": "fantasy-draft-engine/0.1 (personal draft copilot)",
            },
        )

    @classmethod
    def from_env(cls) -> "EspnClient":
        league_id = os.getenv("ESPN_LEAGUE_ID", "").strip()
        season = os.getenv("ESPN_SEASON", "2026").strip()
        if not league_id:
            raise EspnConfigError("Set ESPN_LEAGUE_ID in .env (see .env.example).")
        return cls(
            league_id=int(league_id),
            season=int(season),
            sport=os.getenv("SPORT", "basketball").strip() or "basketball",
            swid=os.getenv("ESPN_SWID") or None,
            espn_s2=os.getenv("ESPN_S2") or None,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "EspnClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def league_url(self) -> str:
        return (
            f"{READS_BASE}/{self.game}/seasons/{self.season}"
            f"/segments/0/leagues/{self.league_id}"
        )

    def fetch(self, views: list[str]) -> dict[str, Any]:
        params = [("view", v) for v in views]
        response = self._client.get(self.league_url(), params=params)
        response.raise_for_status()
        if "application/json" not in response.headers.get("content-type", ""):
            raise EspnConfigError(
                "ESPN returned HTML instead of JSON. For private leagues set ESPN_SWID "
                "and ESPN_S2 from a logged-in browser session."
            )
        return response.json()

    def snapshot(self, user_slot: int) -> LeagueSnapshot:
        payload = self.fetch(["mSettings", "mDraftDetail", "mRoster", "kona_player_info"])
        settings = self._parse_settings(payload)
        players = self._parse_players(payload)
        state = self._parse_draft_state(payload, user_slot)
        return LeagueSnapshot(
            settings=settings,
            players=players,
            state=state,
            raw_draft=payload.get("draftDetail") or {},
        )

    def _parse_settings(self, payload: dict[str, Any]) -> LeagueSettings:
        settings = default_settings(self.sport)
        raw = payload.get("settings") or {}
        size = raw.get("size")
        if isinstance(size, int) and size >= 2:
            settings.n_teams = size
        roster = raw.get("rosterSettings") or {}
        slot_counts = roster.get("lineupSlotCounts") or {}
        slot_map = BASKETBALL_SLOT_ID if self.sport == "basketball" else FOOTBALL_SLOT_ID
        if slot_counts:
            mapped: dict[str, int] = {}
            for key, count in slot_counts.items():
                try:
                    slot_id = int(key)
                except (TypeError, ValueError):
                    continue
                name = slot_map.get(slot_id)
                if name and int(count) > 0:
                    mapped[name] = mapped.get(name, 0) + int(count)
            if mapped:
                settings.roster_slots = mapped
        scoring = raw.get("scoringSettings") or {}
        scoring_type = str(scoring.get("scoringType", "")).upper()
        if "H2H_POINTS" in scoring_type or scoring_type == "POINTS":
            settings.scoring = "points"
        elif scoring_type:
            settings.scoring = "categories"
        return settings

    def _parse_players(self, payload: dict[str, Any]) -> list[Player]:
        rows = payload.get("players") or []
        pos_map = BASKETBALL_POSITION if self.sport == "basketball" else FOOTBALL_POSITION
        slot_map = BASKETBALL_SLOT_ID if self.sport == "basketball" else FOOTBALL_SLOT_ID
        players: list[Player] = []
        for row in rows:
            pdata = row.get("player") or row
            pid = str(row.get("id") or pdata.get("id") or "")
            name = pdata.get("fullName") or pdata.get("name") or pid
            if not pid:
                continue
            default_id = pdata.get("defaultPositionId")
            primary = pos_map.get(int(default_id), "UTIL") if default_id is not None else "UTIL"
            elig = []
            for slot_id in pdata.get("eligibleSlots") or []:
                label = slot_map.get(int(slot_id))
                if label and label not in {"G", "F", "UTIL", "BE", "FLEX"}:
                    elig.append(label)
            if primary not in elig:
                elig.insert(0, primary)
            ownership = pdata.get("ownership") or {}
            adp = ownership.get("averageDraftPosition") or ownership.get("auctionValue") or 999.0
            projected = 0.0
            for stat_row in pdata.get("stats") or []:
                # statSourceId 1 ≈ projected in many ESPN payloads
                if stat_row.get("statSourceId") == 1 and stat_row.get("appliedTotal"):
                    projected = float(stat_row["appliedTotal"])
                    break
            if not projected:
                projected = float((pdata.get("ownership") or {}).get("percentOwned") or 0.0)
            players.append(
                Player(
                    id=pid,
                    name=str(name),
                    positions=elig or [primary],
                    primary_position=primary,
                    adp=float(adp) if adp else 999.0,
                    team=str(pdata.get("proTeamId") or ""),
                    projected_points=float(projected),
                )
            )
        return players

    def _parse_draft_state(self, payload: dict[str, Any], user_slot: int) -> DraftState:
        detail = payload.get("draftDetail") or {}
        picks = detail.get("picks") or []
        drafted: set[str] = set()
        rosters: dict[int, list[str]] = {}
        user_roster: list[str] = []
        last_pick = 0
        for pick in picks:
            player_id = pick.get("playerId")
            if not player_id:
                continue
            pid = str(player_id)
            drafted.add(pid)
            team_id = int(pick.get("teamId") or 0)
            rosters.setdefault(team_id, []).append(pid)
            overall = int(pick.get("overallPickNumber") or 0)
            last_pick = max(last_pick, overall)
            # ESPN teamId is not always the draft slot; user_slot is still the draft position.
            if overall and _pick_belongs_to_slot(overall, user_slot, payload):
                user_roster.append(pid)
        return DraftState(
            pick_number=last_pick + 1 if last_pick else 1,
            user_slot=user_slot,
            drafted_ids=drafted,
            user_roster_ids=user_roster,
            rosters=rosters,
        )


def _pick_belongs_to_slot(overall: int, user_slot: int, payload: dict[str, Any]) -> bool:
    size = int((payload.get("settings") or {}).get("size") or 12)
    from fantasy_draft.board import pick_owner

    return pick_owner(overall, size, snake=True) == user_slot
