# webapp_publisher

Turns the current-season staff scoresheet into the frontend bundle contract
and publishes it to Blob storage on a schedule, so the web app always has a
fresh `manifest.json` + `staff_board.json` without anyone running the
notebook by hand.

## Data flow

1. `run_refresh.ps1` (scheduled task) invokes `python -m webapp_publisher.publish`.
2. `publish.py` shells out to `component_model/analysis/08_staff_scores.py`
   (the validated scorer — never reimplemented here) with `--data`,
   `--workdir`, `--team`, and waits for it to write `<workdir>/staff_scores.json`.
   A non-zero exit or a missing output file fails the job loudly
   (`subprocess.run(..., check=True)` + an explicit existence check).
3. `build_bundle.build_bundle()` (Task 5) transforms `staff_scores.json` into
   the two bundle files (`manifest.json`, `staff_board.json`), converting
   numpy types and NaN/inf to native JSON-safe values (`to_native`).
4. `schema.validate_bundle()` (Task 5) checks the bundle shape before
   anything is published — required manifest keys, non-empty pitcher list,
   valid `locFlag` values, required per-row keys.
5. `upload.upload_bundle()` serializes each file with
   `json.dumps(to_native(payload), allow_nan=False, ...)` (NaN becomes
   `null`, never the invalid JSON token `NaN`) and uploads it to the
   `WEBAPP_BUNDLE_CONTAINER` container, setting `content-type:
   application/json` and `cache-control: no-cache` so the web app never
   serves a stale cached copy.

The bundle also carries the pitcher development page files: `location_maps.json`
(count-conditioned run-value surface, shared), `model_artifacts.json` (ridge
coefficients, scaler, display moments, plain-English labels), and one
`pitchers/{pitcherId}.json` per pitcher. These come from
`component_model/analysis/14_pitcher_pages.py` and are keyed by TrackMan
PitcherId, which is stable across seasons.

## Running it

### Season and data-through labels

`season` and `dataThrough` in the published manifest are derived, not
free-typed, so the board's labels always match what the scorer actually
graded:

- **season** = the later year in `STUFFPLUS_YEARS` (default `2024,2025`,
  so season defaults to `2025`). `08_staff_scores.py`'s population is
  always the later year of that train/eval pair, relabeled internally to
  the "2025" role regardless of the literal year — see
  `component_model/analysis/fair_criterion.py`. Until 2026 is validated,
  keep `STUFFPLUS_YEARS=2024,2025` in `.env` so the board represents 2025.
- **dataThrough** = the latest game date present in `--data` whose year
  matches `season` (read from the `Date` column only). If the column is
  missing or no rows fall in that season, `publish.py` fails loudly rather
  than silently stamping today's date.

Both can still be overridden explicitly with `--season` / `--data-through`
for backfills or one-off runs.

### Dry run (no Azure credentials needed)

```
python -m webapp_publisher.publish --data <csv> --workdir <dir> --team DEL_BLU --dry-run
```

Writes `manifest.json` and `staff_board.json` under `<workdir>/bundle/`
instead of uploading, so you can inspect the output or feed it to the
frontend locally.

### Real run (uploads to Blob)

Requires `WEBAPP_STORAGE_ACCOUNT_URL` (and optionally
`WEBAPP_BUNDLE_CONTAINER`, default `bundles`) set in the environment, plus
`STUFFPLUS_DATA` / `STUFFPLUS_WORKDIR` (or pass `--data`/`--workdir`
explicitly). The storage setting is checked before the scorers run, so a missing
one fails in seconds rather than after a full scoring pass.

```
python -m webapp_publisher.publish
```

### Storage sign-in

The publisher signs in to Blob storage with your Entra identity, not the
account key (`webapp_publisher/storage.py`). Set
`WEBAPP_STORAGE_ACCOUNT_URL=https://stbaseballpitchingud.blob.core.windows.net`
and run `az login` first; `DefaultAzureCredential` picks that sign-in up. The
person running it needs **Storage Blob Data Contributor** on
`stbaseballpitchingud` (it writes `bundles` and, with `COMMAND_PULL_TAGS=1`,
reads `session-tags`). The display-policy check only reads, so Storage Blob
Data Reader is enough for it.

The az CLI on this machine is a venv shim that is not on PATH, and
`DefaultAzureCredential` finds az by searching PATH. Set `AZ_CLI_DIR` to the
folder holding `az.bat` (here `C:\az\venv\Scripts`) and the publisher adds it
to its own PATH when az is not already findable. Without it, identity runs fail
with "Azure CLI not found", which is a PATH problem, not a missing install.

`WEBAPP_STORAGE_CONNECTION_STRING` still works and wins when set, for a local
Azurite run. Leave it out of `.env` for real runs: key access on
`stbaseballpitchingud` is being turned off, after which a key-based string is
refused with a 403.

### Env file

Copy `.env.example` to `webapp_publisher/.env` and fill in
`WEBAPP_STORAGE_ACCOUNT_URL` and `AZ_CLI_DIR` (and `STUFFPLUS_YEARS`, `STUFFPLUS_DATA`,
`STUFFPLUS_WORKDIR`, etc). `publish.py` auto-loads `webapp_publisher/.env`
at startup via `python-dotenv` (best-effort: if `python-dotenv` isn't
installed, or the file doesn't exist, it degrades gracefully and falls
back to whatever is already in the process environment — e.g. from the
scheduler). `.env` is git-ignored and blocked from being staged by a repo
deny rule — **Jack stages/creates `.env` himself**; this repo only ever
tracks `.env.example` with placeholders.

On top of `STUFFPLUS_YEARS` and `STUFFPLUS_WORKDIR`, the pipeline stage of a
scheduled run reads two more `.env` keys: `STUFFPLUS_GAME_TREE` (root of the
`year/month/day/CSV` game tree, filled by either the FTP mirror or
`trackman_api/backfill.py --refresh`) and `STUFFPLUS_SUMMARY` (game-state summary
path). It regenerates `Final_Target_Calc_current.csv` in the workdir and points the
scorer at it, so new games reach the page without a manual rebuild. Pass
`-SkipPipeline` to reuse an existing `STUFFPLUS_DATA` CSV instead.

`run_refresh.ps1` parses `webapp_publisher/.env` itself before it uses any of
these, because the pipeline stage runs in PowerShell and `publish.py`'s own `.env`
load only reaches the child process. Values already present in the environment
win, so a value passed on the command line or set by the scheduler is never
overridden.

### Scheduled task

`run_refresh.ps1` wraps the publish CLI with bounded retries (default 4),
exponential backoff (5s, 10s, 20s, ...), and an overall timeout (default 30
minutes) so a transient failure doesn't retry forever and a hung run doesn't
block the next day's schedule. It fails loudly (non-zero exit, `Write-Error`)
if all retries are exhausted or the timeout is exceeded. It does NOT pass
`--season`/`--data-through` — `publish.py` derives both (see above); set
`STUFFPLUS_YEARS` in `webapp_publisher/.env` to control the season. Each
attempt's stdout/stderr is redirected to
`webapp_publisher/logs/refresh-<date>-attempt<N>.log` / `.err.log` so an
unattended scheduled run (including any failed retries) leaves a trace.

Register it once (run by Jack, not part of this repo's test suite):

```powershell
schtasks /Create /TN "PitchingAppRefresh" /TR "powershell -File C:\Users\jackdav\repos\baseball-stuff-plus\webapp_publisher\run_refresh.ps1" /SC DAILY /ST 23:30
```

## Tests

```
python -m pytest webapp_publisher/tests/ -v
```

`test_upload.py` injects a fake `upload_fn` so the test suite never touches
real Azure Blob storage or requires credentials.

## Command+ (bullpen execution)

The bundle also ships `command_pairs.json`: every tagged bullpen pitch joined to
its TrackMan location (intended zone, the tag's pitch class, PlateLocSide /
PlateLocHeight) plus the session's recorded PitcherThrows and BatterSide. The app
scores Command+ from these pairs and the coach's settings, so editing a target or
band in the app needs no republish. Built by
`component_model/analysis/command_pairs.py` on top of `bullpen_tag_join.py`; no
pitcher names are written.

Inputs, all optional (a publish without them ships an empty section with a note):

- `COMMAND_TAGS_DIR`: a local mirror of the app api's `session-tags` container,
  same layout (`<date>/<pitcherId>/<sessionId>.json`).
- `COMMAND_PULL_TAGS=1` (or `--pull-tags`): mirror that container first,
  read-only, with the same storage sign-in as the upload, into `COMMAND_TAGS_DIR` or
  `<workdir>/session_tags`. `COMMAND_TAGS_CONTAINER` overrides the name.
- `COMMAND_PITCH_ROOTS`: `;`-separated roots of `<year>/<month>/<day>` TrackMan
  practice CSVs. They must carry `UTCDateTime` to time-anchor the tags; API pulls
  flattened before this change do not, and need re-pulling.

Tags found with no `COMMAND_PITCH_ROOTS` stops the publish rather than shipping
every session as unmatched. A session the join refuses ships as `unjoined` with
its reason and no pairs.
