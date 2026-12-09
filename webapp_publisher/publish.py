"""Local refresh job: score current season -> build bundle -> upload to Blob.

Runs the validated scorer (08_staff_scores.py) as a subprocess so its logic is
never restructured, then transforms + uploads. Fails loudly on any step.
"""
import argparse, json, os, pathlib, subprocess, sys
from datetime import datetime, timezone

import pandas as pd

from webapp_publisher.build_bundle import build_bundle, to_native
from webapp_publisher.build_pitcher_bundle import (
    build_pitcher_bundle, enrich_loc_where, enrich_stuff_attr_detail, pitcher_index,
    stamp_pitcher_ids,
)
from webapp_publisher.build_command_bundle import build_command_section, resolve_tags_dir
from webapp_publisher.schema import validate_bundle, validate_command_pairs, validate_pitcher_bundle
from webapp_publisher.storage import auth_label, require_storage, storage_settings
from webapp_publisher.upload import upload_bundle

REPO = pathlib.Path(__file__).resolve().parents[1]
SCORER = REPO / "component_model" / "analysis" / "08_staff_scores.py"
PITCHER_SCORER = REPO / "component_model" / "analysis" / "14_pitcher_pages.py"


def _load_env_file() -> None:
    """Load webapp_publisher/.env if python-dotenv is available.

    Best-effort only: the scheduler (run_refresh.ps1) may already populate
    os.environ directly, so a missing python-dotenv install or a missing
    .env file should never be fatal here.
    """
    env_path = pathlib.Path(__file__).parent / ".env"
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[publish] python-dotenv not installed; skipping .env load "
              "(relying on process environment variables instead)")
        return
    load_dotenv(env_path)


def resolve_years(cli_years: str | None) -> str:
    """The train,eval year pair, from --years or STUFFPLUS_YEARS, never guessed.

    This used to be read only inside default_season(), with a hardcoded
    "2024,2025" fallback, and it was never forwarded to the two scorer
    subprocesses at all. They picked the pair up from the inherited environment
    instead. That worked silently right up until it didn't: publishing with
    STUFFPLUS_YEARS unset produced a bundle labelled for one season while the
    scorer graded another, or, once the source CSV no longer carried 2024,
    crashed inside the scorer on an empty training slice with nothing pointing
    back at the real cause.

    So the pair is resolved once, here, and passed explicitly to both
    subprocesses. There is deliberately no fallback: a stale default is worse
    than a stopped publish, because the wrong-season bundle looks entirely
    normal in the app and nobody finds out until a coach asks why a name is
    missing.
    """
    raw = cli_years or os.environ.get("STUFFPLUS_YEARS")
    if not raw:
        raise ValueError(
            "No season pair given. Pass --years 2025,2026 or set STUFFPLUS_YEARS. "
            "This is not defaulted on purpose: a bundle built for the wrong seasons "
            "renders normally and is only caught by someone noticing absent pitchers.")
    years = [int(y.strip()) for y in raw.split(",")]
    if len(years) != 2:
        raise ValueError(f"--years must be two comma-separated years, got {raw!r}")
    if years[0] >= years[1]:
        raise ValueError(f"--years must be ascending (train,eval), got {raw!r}")
    return f"{years[0]},{years[1]}"


def default_season(years: str) -> int:
    """The season the scorer actually grades: the later year of the pair.

    08_staff_scores.py's population is always the LATER year of the
    train,eval pair (relabeled internally to the "2025" role regardless of
    the literal year) -- see fair_criterion.py's --years/STUFFPLUS_YEARS
    docstring. Labels must follow that, not a free-text default.
    """
    return max(int(y) for y in years.split(","))


def derive_data_through(data_path: str, season: int, team: str) -> str:
    """Latest game date (YYYY-MM-DD) `team` threw a pitch in `data_path`, within `season`.

    `data_path` is the full population source (every D1 team), so the date
    must be scoped to `team` -- otherwise it describes the whole population's
    latest game, not the bundle's own team, which is a correctness defect
    (the frontend renders this value next to that team's rows only).

    Reads only the Date and PitcherTeam columns. Dates may be strings
    ("2025-05-16") or yyyymmdd integers/strings (20250516); both are handled.
    Fails loudly (rather than silently falling back to "today" or to the
    population-wide maximum) if the Date column is missing or no rows match
    both `team` and the season year -- a wrong-but-quiet label is worse than
    a crash here.
    """
    df = pd.read_csv(data_path, usecols=["Date", "PitcherTeam"])
    as_str = df["Date"].astype(str)
    parsed = pd.to_datetime(as_str, errors="coerce")
    still_missing = parsed.isna()
    if still_missing.any():
        yyyymmdd = pd.to_datetime(as_str[still_missing], format="%Y%m%d", errors="coerce")
        parsed.loc[still_missing] = yyyymmdd
    in_season = parsed[(parsed.dt.year == season) & (df["PitcherTeam"] == team)]
    if in_season.empty:
        raise ValueError(f"No rows in {data_path} with PitcherTeam == {team!r} and Date in "
                         f"season {season}; cannot derive --data-through. Pass it explicitly "
                         f"if this is expected.")
    return in_season.max().strftime("%Y-%m-%d")


def run_scorer(data: str, workdir: str, team: str, years: str) -> dict:
    workdir_p = pathlib.Path(workdir)
    workdir_p.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SCORER), "--data", data, "--workdir", workdir,
           "--team", team, "--years", years]
    subprocess.run(cmd, check=True)  # raises CalledProcessError -> loud failure
    out = workdir_p / "staff_scores.json"
    if not out.exists():
        raise FileNotFoundError(f"scorer did not produce {out}")
    return json.loads(out.read_text())


def run_pitcher_scorer(data: str, workdir: str, team: str, years: str) -> dict:
    workdir_p = pathlib.Path(workdir)
    cmd = [sys.executable, str(PITCHER_SCORER), "--data", data, "--workdir", workdir,
           "--team", team, "--years", years]
    subprocess.run(cmd, check=True)  # raises CalledProcessError -> loud failure
    out = workdir_p / "pitcher_pages.json"
    if not out.exists():
        raise FileNotFoundError(f"pitcher scorer did not produce {out}")
    return json.loads(out.read_text())


def main() -> int:
    _load_env_file()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("STUFFPLUS_DATA"))
    ap.add_argument("--workdir", default=os.environ.get("STUFFPLUS_WORKDIR"))
    ap.add_argument("--team", default="DEL_BLU")
    ap.add_argument("--season", type=int, default=None,
                    help="Override the graded population's season. Default: the later "
                         "year in STUFFPLUS_YEARS (the year the scorer actually populates).")
    ap.add_argument("--data-through", default=None,
                    help="Override YYYY-MM-DD latest game date. Default: derived from the "
                         "max Date in --data restricted to the season year.")
    ap.add_argument("--years", default=None,
                    help="Train,eval season pair, e.g. 2025,2026. Falls back to "
                         "STUFFPLUS_YEARS. Required: not defaulted, because a bundle "
                         "built for the wrong seasons renders normally.")
    ap.add_argument("--tags-dir", default=os.environ.get("COMMAND_TAGS_DIR"),
                    help="Local mirror of the api's session-tags container, for Command+.")
    ap.add_argument("--pitch-roots", default=os.environ.get("COMMAND_PITCH_ROOTS"),
                    help="os.pathsep-separated roots of dated TrackMan practice CSVs "
                         "(with UTCDateTime) that the tags are joined against.")
    ap.add_argument("--pull-tags", action="store_true",
                    default=os.environ.get("COMMAND_PULL_TAGS") == "1",
                    help="Mirror the session-tags container before building Command+ "
                         "(read-only; uses WEBAPP_STORAGE_ACCOUNT_URL, or "
                         "WEBAPP_STORAGE_CONNECTION_STRING when set).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.data or not args.workdir:
        ap.error("--data and --workdir (or STUFFPLUS_DATA/STUFFPLUS_WORKDIR) required")

    years = resolve_years(args.years)
    storage = storage_settings()
    if not args.dry_run:
        # Checked before the scorers run, not after: they take minutes, and a
        # missing setting should not cost a full scoring pass to find out.
        require_storage(storage, "Uploading the bundle")
    season = args.season if args.season is not None else default_season(years)
    data_through = args.data_through if args.data_through is not None else derive_data_through(args.data, season, args.team)

    staff_scores = run_scorer(args.data, args.workdir, args.team, years)
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    bundle = build_bundle(staff_scores, season=season, data_through=data_through, built_iso=built)
    pages = run_pitcher_scorer(args.data, args.workdir, args.team, years)
    pitcher_files = build_pitcher_bundle(pages)
    validate_pitcher_bundle(pitcher_files)
    bundle["manifest.json"]["pitchers"] = pitcher_index(pages)
    stamp_pitcher_ids(bundle, pages)
    enrich_stuff_attr_detail(bundle, pages)
    enrich_loc_where(bundle, pages)
    bundle.update(pitcher_files)
    validate_bundle(bundle)

    command = build_command_section(
        tags_dir=resolve_tags_dir(args.tags_dir, args.workdir, args.pull_tags),
        pitch_roots=args.pitch_roots, pull=args.pull_tags,
        connection_string=storage["connection_string"],
        account_url=storage["account_url"],
        container=os.environ.get("COMMAND_TAGS_CONTAINER", "session-tags"))
    validate_command_pairs(command)
    bundle["command_pairs.json"] = command

    if args.dry_run:
        out = pathlib.Path(args.workdir) / "bundle"
        out.mkdir(parents=True, exist_ok=True)
        for name, payload in bundle.items():
            # Bundle keys can be nested (e.g. "pitchers/1000123.json"), so the
            # per-file parent has to exist before the write, not just <workdir>/bundle.
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(to_native(payload), indent=2, allow_nan=False))
        print(f"[dry-run] wrote {len(bundle)} files to {out}")
        return 0

    container = os.environ.get("WEBAPP_BUNDLE_CONTAINER", "bundles")
    print(f"[publish] storage auth: {auth_label(storage)}")
    names = upload_bundle(bundle, container=container,
                          connection_string=storage["connection_string"],
                          account_url=storage["account_url"])
    print(f"uploaded {len(names)} files to {container}: {names} (season {season}, data through {data_through})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
