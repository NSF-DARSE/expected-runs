import os
import pathlib

import pandas as pd
import pytest

import webapp_publisher.publish as pub
from webapp_publisher.publish import default_season, derive_data_through, resolve_years


def test_default_season_uses_later_year_of_the_pair():
    assert default_season("2024,2025") == 2025


def test_resolve_years_reads_the_environment_when_no_flag_is_given(monkeypatch):
    monkeypatch.setenv("STUFFPLUS_YEARS", "2025,2026")
    assert resolve_years(None) == "2025,2026"


def test_resolve_years_prefers_the_flag_over_the_environment(monkeypatch):
    monkeypatch.setenv("STUFFPLUS_YEARS", "2024,2025")
    assert resolve_years("2025,2026") == "2025,2026"


def test_resolve_years_refuses_to_guess_when_nothing_is_set(monkeypatch):
    # This used to fall back to a hardcoded "2024,2025", and the pair was never
    # forwarded to the scorer subprocesses either -- they read the environment
    # themselves. Publishing with the variable unset therefore produced a bundle
    # for whatever seasons the default named, which renders completely normally
    # in the app. The only symptom is a coach eventually noticing a pitcher is
    # missing. A stopped publish is the cheaper failure, so the fallback is gone
    # on purpose: do not restore it to make this test pass.
    monkeypatch.delenv("STUFFPLUS_YEARS", raising=False)
    with pytest.raises(ValueError, match="No season pair given"):
        resolve_years(None)


def test_resolve_years_rejects_a_descending_pair():
    # The pair is train,eval and the scorer grades the later year. Reversed, it
    # would train on the season it is meant to grade.
    with pytest.raises(ValueError, match="ascending"):
        resolve_years("2026,2025")


def test_default_season_tracks_a_non_default_pair():
    assert default_season("2025,2026") == 2026


def test_derive_data_through_picks_max_date_for_season(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": ["2025-03-01", "2025-05-16", "2024-11-01", "2025-04-10"],
        "PitcherTeam": ["FAKE_TEAM"] * 4,
    }).to_csv(csv, index=False)
    assert derive_data_through(str(csv), 2025, "FAKE_TEAM") == "2025-05-16"


def test_derive_data_through_ignores_other_teams_later_dates(tmp_path):
    """Regression for the shipped defect: dataThrough must reflect the target
    team's own last game date, not the max across the whole population. The
    other team here is given a date over a month later so the assertion is
    unambiguous if the team filter is dropped.
    """
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": ["2025-03-01", "2025-04-10", "2025-05-16", "2025-06-22"],
        "PitcherTeam": ["FAKE_TEAM", "FAKE_TEAM", "FAKE_TEAM", "OTHER_TEAM"],
    }).to_csv(csv, index=False)
    assert derive_data_through(str(csv), 2025, "FAKE_TEAM") == "2025-05-16"


def test_derive_data_through_handles_yyyymmdd_ints(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": [20250301, 20250516, 20241101],
        "PitcherTeam": ["FAKE_TEAM", "FAKE_TEAM", "FAKE_TEAM"],
    }).to_csv(csv, index=False)
    assert derive_data_through(str(csv), 2025, "FAKE_TEAM") == "2025-05-16"


def test_derive_data_through_raises_when_no_rows_match_season(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": ["2024-03-01", "2024-05-16"],
        "PitcherTeam": ["FAKE_TEAM", "FAKE_TEAM"],
    }).to_csv(csv, index=False)
    with pytest.raises(ValueError):
        derive_data_through(str(csv), 2025, "FAKE_TEAM")


def test_derive_data_through_raises_when_no_rows_match_team(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": ["2025-03-01", "2025-05-16"],
        "PitcherTeam": ["OTHER_TEAM", "OTHER_TEAM"],
    }).to_csv(csv, index=False)
    with pytest.raises(ValueError) as excinfo:
        derive_data_through(str(csv), 2025, "FAKE_TEAM")
    message = str(excinfo.value)
    assert "FAKE_TEAM" in message
    assert "2025" in message


def test_derive_data_through_excludes_team_rows_in_a_different_season(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({
        "Date": ["2024-03-01", "2024-05-16"],
        "PitcherTeam": ["FAKE_TEAM", "FAKE_TEAM"],
    }).to_csv(csv, index=False)
    with pytest.raises(ValueError) as excinfo:
        derive_data_through(str(csv), 2025, "FAKE_TEAM")
    message = str(excinfo.value)
    assert "FAKE_TEAM" in message
    assert "2025" in message


def test_derive_data_through_raises_when_date_column_missing(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({"NotDate": ["2025-03-01"], "PitcherTeam": ["FAKE_TEAM"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError):
        derive_data_through(str(csv), 2025, "FAKE_TEAM")


def test_dry_run_writes_nested_bundle_keys(tmp_path, monkeypatch):
    """Bundle keys like "pitchers/1000123.json" are nested, and the dry-run
    writer previously created only <workdir>/bundle -- so the first pitcher
    file raised FileNotFoundError. This drives the real main() dry-run path
    (with the scorer subprocesses stubbed out) so a regression there, not
    just in the write-loop pattern, would be caught.
    """
    staff_scores = {
        "population": {"n": 1},
        "team": "DEL_BLU",
        "staff": [{
            "name": "Test Pitcher", "hand": "R", "ff": 90.0, "stuff": 100.0,
            "loc": 100.0, "adjres": 100.0, "pitch": 100.0,
            "stuff_nohand": 100.0, "pitch_nohand": 100.0, "whiff": 0.25,
            "zone": 0.45, "heart": 0.1, "mean_height": 2.5, "loc_flag": "",
            "stuff_attr": [("SpinRate", 0.1)],
            "stuff_attr_nohand": [("SpinRate", 0.1)],
        }],
    }
    pages = {
        "season": 2026,
        "model": {
            "featureOrder": ["SpinRate"],
            "byPitchType": {"FF": {"coef": [0.01], "scalerMean": [2200.0],
                                    "scalerScale": [180.0], "populationMeanZ": [0.0],
                                    "displayMu": 0.0, "displaySd": 0.02,
                                    "sampleFloor": 100, "nQualified": 400}},
        },
        "grids": {"pooled": [{"x": 0.0, "z": 2.5, "v": 0.01}]},
        "pitchers": [{
            "pitcherId": 1000123, "name": "Test-Pitcher, Alpha", "hand": "R",
            "arsenal": [{"type": "FF", "n": 412, "usage": 1.0, "stuff": 124.0,
                         "loc": 103.0, "recentChange": -6.2, "avgVelo": 93.1,
                         "trend": {"stuff": None, "velo": None,
                                   "movAngle": None, "movMag": None},
                         "aboveFloor": True,
                         "locWhere": [{"region": "Down and away", "n": 412,
                                       "share": 1.0, "leagueShare": 0.3, "points": 3.0,
                                       "occupancyPoints": 1.5, "placementPoints": 1.0,
                                       "value": -0.01, "leagueValue": -0.005,
                                       "byCount": [{"count": "ahead", "n": 412, "share": 1.0}]}],
                         "locBaseline": 0.5,
                         "typical": [2350.0], "percentiles": [78]}],
            "outings": [{"date": "2026-03-15", "type": "FF", "n": 42, "stuff": 118.0}],
            "pitches": [{"d": "2026-03-15", "t": "FF", "x": -0.42, "z": 2.31,
                         "c": "0-2", "g": 131.0, "f": [2350.0]}],
        }],
    }

    # The stubs take `years` because main() now resolves the season pair once and
    # passes it to both scorers explicitly, rather than letting them each read it
    # out of the inherited environment. Asserting on it here is what would catch
    # a future change that stopped forwarding it.
    seen = {}
    monkeypatch.setattr(pub, "run_scorer",
                        lambda data, workdir, team, years: seen.setdefault("staff", years) and None
                        or staff_scores)
    monkeypatch.setattr(pub, "run_pitcher_scorer",
                        lambda data, workdir, team, years: seen.setdefault("pages", years) and None
                        or pages)
    monkeypatch.setattr(pub.sys, "argv", [
        "publish.py", "--data", "unused.csv", "--workdir", str(tmp_path),
        "--season", "2026", "--data-through", "2026-03-15", "--years", "2025,2026",
        "--dry-run",
    ])

    assert pub.main() == 0
    assert (tmp_path / "bundle" / "pitchers" / "1000123.json").exists()
    assert (tmp_path / "bundle" / "manifest.json").exists()
    # Both scorers were told which seasons to use, rather than inferring them.
    assert seen == {"staff": "2025,2026", "pages": "2025,2026"}


def test_real_run_without_storage_fails_before_scoring(tmp_path, monkeypatch):
    """A missing storage setting used to surface as a KeyError after both scorers had
    run. It is now checked first, so the scorers are never reached."""
    monkeypatch.setattr(pub, "_load_env_file", lambda: None)
    monkeypatch.delenv("WEBAPP_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("WEBAPP_STORAGE_ACCOUNT_URL", raising=False)

    def scorer_must_not_run(*a, **k):
        raise AssertionError("scorer ran before the storage check")
    monkeypatch.setattr(pub, "run_scorer", scorer_must_not_run)
    monkeypatch.setattr(pub.sys, "argv", [
        "publish.py", "--data", "unused.csv", "--workdir", str(tmp_path),
        "--season", "2026", "--data-through", "2026-03-15", "--years", "2025,2026",
    ])
    with pytest.raises(ValueError, match="WEBAPP_STORAGE_ACCOUNT_URL"):
        pub.main()


def test_real_run_uploads_by_account_url_with_no_key(tmp_path, monkeypatch):
    """With only the account URL set, the upload is handed the URL and no connection
    string, so it signs in by identity. Key access on the account is being turned off."""
    monkeypatch.setattr(pub, "_load_env_file", lambda: None)
    monkeypatch.delenv("WEBAPP_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("WEBAPP_STORAGE_ACCOUNT_URL", "https://acct.blob.core.windows.net")
    monkeypatch.setenv("WEBAPP_BUNDLE_CONTAINER", "bundles")
    monkeypatch.setattr(pub, "run_scorer", lambda *a: {"staff": []})
    monkeypatch.setattr(pub, "run_pitcher_scorer", lambda *a: {"pitchers": []})
    # Everything between scoring and upload is covered by the dry-run test above;
    # stub it so this test is only about which credentials reach the upload.
    monkeypatch.setattr(pub, "build_pitcher_bundle", lambda *a, **k: {})
    monkeypatch.setattr(pub, "pitcher_index", lambda *a, **k: [])
    monkeypatch.setattr(pub, "build_bundle", lambda *a, **k: {"manifest.json": {}})
    for name in ("validate_pitcher_bundle", "stamp_pitcher_ids", "enrich_stuff_attr_detail",
                 "enrich_loc_where", "validate_bundle", "validate_command_pairs"):
        monkeypatch.setattr(pub, name, lambda *a, **k: None)
    monkeypatch.setattr(pub, "build_command_section", lambda **k: {"sessions": []})
    seen = {}

    def fake_upload(bundle, **kw):
        seen.update(kw)
        return list(bundle)
    monkeypatch.setattr(pub, "upload_bundle", fake_upload)
    monkeypatch.setattr(pub.sys, "argv", [
        "publish.py", "--data", "unused.csv", "--workdir", str(tmp_path),
        "--season", "2026", "--data-through", "2026-03-15", "--years", "2025,2026",
    ])
    assert pub.main() == 0
    assert seen == {"container": "bundles", "connection_string": None,
                    "account_url": "https://acct.blob.core.windows.net"}
