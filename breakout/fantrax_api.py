"""Fantrax, read-only, through its official external API.

Since mid-December 2026 every call needs an API key issued by Fantrax (https://www.fantrax.com/developer, a
single-league key for this league). It is read from the FANTRAX_API_KEY environment variable, which the refresh workflow
fills from the repository secret of the same name; it is never written to the repo or printed. Without a key (or with
one Fantrax rejects) the sync keeps the last synced files, says why, and exits 0 so the rest of the refresh still runs.

    python -m breakout.fantrax_api            # refresh data/fantrax/{rosters,standings,teams}_<season>.csv/json and the owner tables

Endpoints (https://www.fantrax.com/fxea/general/...): getLeagueInfo, getTeamRosters, getStandings, getDraftResults,
getDraftPicks, getPlayerIds. Nothing here can change a roster, make a claim, propose a trade or post a message; it only reads.
"""
from __future__ import annotations
import json, os, re, sys, time
import pandas as pd
import requests
from . import config as C

BASE = "https://www.fantrax.com/fxea/general"
UA = {"User-Agent": "philly-special-lab/1.0 (read-only league sync)"}
KEY = os.environ.get("FANTRAX_API_KEY", "").strip()


class KeyNeeded(RuntimeError):
    """Fantrax answered that this call needs a (valid) API key."""
DRAFT_RULE = "bottom4_then_reverse"  # 9th-12th place pick 1-4 in that order, then 8th..1st pick 5..12 (fixed order, no snake)


def _get(path: str, **params) -> dict | list:
    if KEY: params = {**params, "apiKey": KEY}
    last = None
    for attempt in range(3):
        try:
            # requests follows Fantrax's 307 (a single-league key call without leagueId) on its own
            r = requests.get(f"{BASE}/{path}", params=params, headers=UA, timeout=60)
        except requests.RequestException as e:   # never echo the URL: it carries the key
            last = f"{path}: {type(e).__name__}"; time.sleep(2 + 3 * attempt); continue
        if r.ok:
            try:
                d = json.loads(r.content.decode("utf-8"))
            except ValueError:
                d = None; last = f"{path}: not JSON"
            if isinstance(d, dict) and isinstance(d.get("error"), dict):
                msg = str(d["error"].get("message") or d["error"].get("code") or "error")
                if re.search(r"api key", msg, re.I): raise KeyNeeded(msg)
                raise RuntimeError(f"{path}: {msg}")
            if d is not None: return d
        else:
            last = f"{path}: HTTP {r.status_code}"
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(last or f"{path}: failed")


def league_id(season: int | None = None) -> str:
    cfg = json.loads((C.DATA / "fantrax" / "league_config.json").read_text())
    ids = cfg.get("league_ids", {}); season = season or C.CURRENT_SEASON
    if str(season) in ids: return ids[str(season)]
    # no league configured for this season yet (the season was bumped before Fantrax's 2027 league existed): say so
    # loudly rather than quietly syncing last year's league into this year's files
    print(f"WARNING: no Fantrax league id for {season} in league_config.json league_ids; using the latest configured "
          f"({max(ids) if ids else 'league_id'}). Add the {season} id once the league is created.", flush=True)
    return ids[max(ids)] if ids else cfg.get("league_id")


def player_ids() -> dict:
    return _get("getPlayerIds", sport="MLB")


def flip_name(n: str) -> str:
    """'Henderson, Gunnar' -> 'Gunnar Henderson'; suffixes stay ('Witt Jr., Bobby' -> 'Bobby Witt Jr.')."""
    if "," in n:
        last, first = [x.strip() for x in n.split(",", 1)]
        return f"{first} {last}".strip()
    return n.strip()


def teams(lid: str) -> pd.DataFrame:
    info = _get("getLeagueInfo", leagueId=lid)
    seen = {}
    for m in info.get("matchups", []):
        for g in m.get("matchupList", []):
            for side in ("away", "home"):
                t = g.get(side) or {}
                if t.get("id"): seen[t["id"]] = dict(team_id=t["id"], team=t.get("name"), abbrev=t.get("shortName"))
    for tid, t in (info.get("teamInfo") or {}).items():
        seen.setdefault(tid, dict(team_id=tid, team=t.get("name"), abbrev=t.get("shortName")))
    return pd.DataFrame(list(seen.values()))


def standings(lid: str, tm: pd.DataFrame) -> pd.DataFrame:
    st = _get("getStandings", leagueId=lid)
    rows = []
    for r in st if isinstance(st, list) else st.get("standings", []):
        w, l, t = (r.get("points") or "0-0-0").split("-")[:3]
        rows.append(dict(rank=int(r.get("rank", 0)), team=r.get("teamName"), team_id=r.get("teamId"), W=int(w), L=int(l), T=int(t),
                         win_pct=r.get("winPercentage"), points_for=r.get("totalPointsFor"), games_back=r.get("gamesBack")))
    df = pd.DataFrame(rows).sort_values("rank")
    return df.merge(tm[["team_id", "abbrev"]], on="team_id", how="left")


def draft_slots_from_standings(st: pd.DataFrame, rule: str = DRAFT_RULE) -> pd.DataFrame:
    """Next year's fixed (non-snake) draft order from this year's regular-season finish."""
    n = len(st); order = st.sort_values("rank")["abbrev"].tolist()  # index 0 = 1st place
    if rule == "bottom4_then_reverse" and n >= 6:
        seq = order[n - 4:] + order[: n - 4][::-1]   # 9th,10th,11th,12th then 8th ... 1st
    else:
        seq = order[::-1]                            # plain reverse standings
    return pd.DataFrame([dict(slot=i + 1, abbrev=a, team=st.loc[st["abbrev"] == a, "team"].iloc[0]) for i, a in enumerate(seq)])


def rosters(lid: str, tm: pd.DataFrame, ids: dict) -> pd.DataFrame:
    ro = _get("getTeamRosters", leagueId=lid)
    ab = dict(zip(tm["team_id"], tm["abbrev"])); rows = []
    for tid, t in (ro.get("rosters") or {}).items():
        for it in t.get("rosterItems", []):
            p = ids.get(it.get("id"), {})
            rows.append(dict(fantrax_id=it.get("id"), player=flip_name(p.get("name", "")), mlb=p.get("team"), pos=p.get("position"),
                             slot=it.get("position"), status=it.get("status"), owner=ab.get(tid, tid), team=t.get("teamName")))
    return pd.DataFrame(rows)


def draft_results(lid: str, tm: pd.DataFrame, ids: dict) -> pd.DataFrame:
    d = _get("getDraftResults", leagueId=lid); nm = dict(zip(tm["team_id"], tm["team"])); rows = []
    for p in d.get("draftPicks", []):
        pl = ids.get(p.get("playerId"), {})
        rows.append(dict(overall=p.get("pick"), round=p.get("round"), pick=p.get("pickInRound"), team=nm.get(p.get("teamId"), p.get("teamId")),
                         player=flip_name(pl.get("name", "")), pos=pl.get("position"), mlb=pl.get("team")))
    return pd.DataFrame(rows).sort_values("overall")


def draft_picks(lid: str, tm: pd.DataFrame) -> pd.DataFrame:
    """Who holds every tradeable future pick: year, round, the team it originally belonged to (which fixes its slot in the
    fixed-order draft) and the team that holds it now. Fantrax lists only picks that can still be traded."""
    d = _get("getDraftPicks", leagueId=lid); ab = dict(zip(tm["team_id"], tm["abbrev"])); rows = []
    for p in (d.get("futureDraftPicks") or []) + (d.get("currentDraftPicks") or []):
        if p.get("year") is None or p.get("round") is None: continue
        rows.append(dict(year=int(p["year"]), round=int(p["round"]), original=ab.get(p.get("originalOwnerTeamId"), p.get("originalOwnerTeamId")),
                         owner=ab.get(p.get("currentOwnerTeamId"), p.get("currentOwnerTeamId"))))
    return pd.DataFrame(rows, columns=["year", "round", "original", "owner"]).drop_duplicates().sort_values(["year", "round", "original"])


def schedule(lid: str) -> dict:
    """The league's scoring periods and its head-to-head schedule, straight from getLeagueInfo.

    Regular-season periods name the two teams. Playoff periods name only SEEDS, because who fills them depends on
    results Fantrax has not played yet, so the matchup simulator falls back to a team picker once the bracket starts.
    """
    info = _get("getLeagueInfo", leagueId=lid)
    periods = [dict(n=int(p["number"]), start=str(p["startDate"])[:10], end=str(p["endDate"])[:10]) for p in info.get("scoringPeriods", [])]
    games = []
    for grp in info.get("matchups", []):
        for g in grp.get("matchupList", []):
            a, h = g.get("away") or {}, g.get("home") or {}
            games.append(dict(period=int(grp["period"]), away=a.get("shortName"), home=h.get("shortName"),
                              away_seed=a.get("seed"), home_seed=h.get("seed")))
    pl = info.get("playoffs") or {}
    return dict(periods=periods, games=games, first_playoff_period=pl.get("firstPlayoffPeriod"),
                last_regular_period=pl.get("lastRegularSeasonPeriod"), playoff_teams=pl.get("numPlayoffTeams"))


def sync(season: int | None = None) -> dict:
    season = season or C.CURRENT_SEASON; lid = league_id(season); out = C.DATA / "fantrax"; out.mkdir(parents=True, exist_ok=True)
    ids = player_ids(); tm = teams(lid); st = standings(lid, tm); ro = rosters(lid, tm, ids); slots = draft_slots_from_standings(st)
    tm.to_csv(out / f"teams_{season}.csv", index=False); st.to_csv(out / f"standings_{season}.csv", index=False)
    ro.to_csv(out / f"rosters_{season}.csv", index=False); slots.to_csv(out / f"draft_slots_{season + 1}.csv", index=False)
    # owner tables the pipelines read (player, owner, mlb): every rostered player in both files, so a two-way player
    # (Ohtani is listed as "DH" by Fantrax) is found from either side; the pipelines only keep names they know. Free agents are absent.
    cols = ["player", "pos", "mlb", "owner", "status"]
    ro[cols].to_csv(out / f"hitters_{season}.csv", index=False); ro[cols].to_csv(out / f"pitchers_{season}.csv", index=False)
    # keep the league config's team names in step
    cfg_p = out / "league_config.json"; cfg = json.loads(cfg_p.read_text())
    names = cfg.get("fantasy_team_abbrevs", {}); names.update({a: n for a, n in zip(tm["abbrev"], tm["team"]) if a and n})
    if cfg.get("user_team_abbrev") in names: names[cfg["user_team_abbrev"]] = f"{names[cfg['user_team_abbrev']].split(' (')[0]} (Bort)"
    cfg["fantasy_team_abbrevs"] = names; cfg[f"standings_{season}"] = st[["rank", "team", "abbrev", "W", "L", "points_for"]].to_dict(orient="records")
    cfg[f"draft_order_{season + 1}"] = slots["team"].tolist(); cfg["draft_order_rule"] = DRAFT_RULE
    # traded picks: without this every team was assumed to hold its own 15, and some hold 20 while others hold 9
    try:
        dp = draft_picks(lid, tm)
        if len(dp): dp.to_csv(out / f"draft_picks_{season + 1}.csv", index=False)
    except Exception as e: print("draft pick sync failed, keeping what is on file:", e)
    try: cfg["schedule"] = schedule(lid)          # scoring periods + head-to-head, for the matchup simulator
    except Exception as e: print("schedule sync failed, keeping what is on file:", e)
    cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    try: fx_map(ids, out)
    except Exception as e: print("fantrax id map skipped:", e)
    res = dict(teams=len(tm), rostered=len(ro), standings=len(st), synced_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), season=season)
    (out / "sync_meta.json").write_text(json.dumps(res, indent=2))
    return res


def fx_map(ids: dict, out) -> dict:
    """Fantrax player id -> the lab's own key ('h' + MLBAM id for a hitter, 'p' + id for a pitcher), for every player on
    the projection boards. The draft page reads getDraftResults live during the draft, and Fantrax names players by its
    own ids, so this is what lets a pick on Fantrax take the right man off the lab's board. Matched on name, with the
    MLB club deciding between namesakes and Fantrax's position deciding hitter or pitcher."""
    from .names import key
    boards = []
    for kind, f in (("h", C.OUT / "v3" / "hitter_projections_2027.csv"), ("p", C.OUT / "v3" / "pitcher_projections_2027.csv")):
        if f.exists():
            d = pd.read_csv(f, usecols=lambda c: c in ("mlbam_id", "name", "team", "team_abbr"))
            for r in d.itertuples(): boards.append((kind, int(r.mlbam_id), key(r.name), str(getattr(r, "team_abbr", "") or getattr(r, "team", "") or "")))
    by = {}
    for kind, mid, k, club in boards: by.setdefault((kind, k), []).append((mid, club))
    m = {}
    for fid, p in ids.items():
        nm = flip_name(p.get("name", "")); pos = str(p.get("position") or ""); kind = "p" if pos.split(",")[0] in ("SP", "RP", "P") else "h"
        c = by.get((kind, key(nm)))
        if not c: continue
        if len(c) > 1:
            c = [x for x in c if x[1] == p.get("team")] or c[:1]
        m[fid] = kind + str(c[0][0])
    (out / "fx_map.json").write_text(json.dumps(m, separators=(",", ":"), sort_keys=True))
    print(f"fantrax id map: {len(m)} players on the boards")
    return m


def main(argv=None):
    try:
        r = sync()
    except KeyNeeded as e:
        meta = C.DATA / "fantrax" / "sync_meta.json"
        m = json.loads(meta.read_text()) if meta.exists() else {}
        m.update(last_error=str(e)[:200], last_attempt_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta.write_text(json.dumps(m, indent=2))
        print(f"Fantrax sync skipped, keeping the rosters synced {m.get('synced_utc', 'earlier')}. Fantrax says: {e}",
              "(no FANTRAX_API_KEY secret is set)" if not KEY else "(the FANTRAX_API_KEY secret was sent and rejected)", flush=True)
        return 0
    print(r)
    st = pd.read_csv(C.DATA / "fantrax" / f"standings_{C.CURRENT_SEASON}.csv"); print(st[["rank", "abbrev", "team", "W", "L"]].to_string(index=False))
    print(pd.read_csv(C.DATA / "fantrax" / f"draft_slots_{C.CURRENT_SEASON + 1}.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
