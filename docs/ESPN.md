# ESPN access (unofficial, read-only)

There is no public ESPN Fantasy API. This project talks to the same internal REST host the website uses:

```
https://lm-api-reads.fantasy.espn.com/apis/v3/games/{fba|ffl}/seasons/{year}/segments/0/leagues/{id}
```

Useful `view` params: `mSettings`, `mDraftDetail`, `mRoster`, `kona_player_info`.

The community wrapper [`espn-api`](https://github.com/cwendt94/espn-api) covers football and basketball and is an optional extra (`pip install -e ".[espn]"`). Cookie names are the same either way: `SWID` and `espn_s2`.

## What is reliable

- League settings, roster slots, scoring type
- Player pool and (often) ADP / projected `appliedTotal`
- Completed drafts via `draftDetail.picks`
- Private leagues **if** you pass fresh cookies

## What is not

- An official, stable contract — ESPN can change hosts or payloads without notice
- Guaranteed live-pick streaming. The draft room has used a separate transport; `espn-api` maintainers have said `League.draft` is stale until after the draft. Unofficial docs claim `mDraftDetail` updates while `inProgress` is true. Treat that as something to verify on a mock draft, not as a promise
- Pick submission. This repo will not POST a pick for you

## Cookies

Private leagues need two cookies from a logged-in `fantasy.espn.com` session: `SWID` and `espn_s2`. Put them in `.env` (see `.env.example`). Do not commit `.env`. `espn_s2` is a session secret; rotate it if it leaks.

Publicly viewable leagues sometimes work with league id + season only.

## Recommended use

1. Build and tune the engine on `fantasy-draft mock` (no ESPN required).
2. Before draft day, run `fantasy-draft espn-status` and confirm JSON comes back.
3. On draft day, prefer `watch` as a copilot. If the pick list does not move, keep a second window on ESPN and type the board into a mock / JSON snapshot — the recommendation quality is unchanged.
