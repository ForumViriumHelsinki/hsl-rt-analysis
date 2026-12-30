# HFP archive demo

`hfp-demo` (`src/hsl_rt_analysis/hfp_demo/`) reads the HFP archive (format v1, see
[hfp-archive-format.md](hfp-archive-format.md)) straight from Parquet with DuckDB and shows two analyses:

- `report`: punctuality as text. It shows the delay per transport mode, the ten latest routes and the
  delay by hour, and `--compare` puts two days side by side.
- `marey`: a Marey chart of one route and service day as an HTML file.

Only the needed columns are read, and the event type, route and day filters are pushed into the Parquet
scan. A day's report reads about 1 M of the 40 M rows. From Azure it takes about 5 s per day, and from a
local disk about 1 s.

## Running it

```bash
just demo-run report --day 2026-01-05
just demo-run report --day 2026-01-05 --compare 2026-01-03   # a weekday next to a weekend day
just demo-run report --from 2026-01-01 --to 2026-01-06       # several days pooled
just demo-run marey --day 2026-01-05 --route 1004 --window 07:00-10:00
```

`just demo-run` is `uv run hfp-demo`; `uv run hfp-demo --help` lists every option. Every command takes
`--source azure|local` (default `azure`), `--day`, and `--log DEBUG|INFO|WARNING|ERROR`.

### From Azure Blob

The container is given in `.env` (never committed). The SAS token needs the read and list permissions:

```
AZURE_BLOB_SAS_URL=https://<account>.blob.core.windows.net/<container>?<sas-token>
AZURE_HFP_PREFIX=/hsl/hfp/        # optional, this is the default
```

The demo loads `.env` from the current directory. Another file can be given with `--env-file`, e.g. in a
git worktree: `--env-file ../../../.env`. The data is read with DuckDB's `azure` extension, which DuckDB
downloads on first use. The SAS token goes into a DuckDB secret and is never logged; the log shows only
the account and container.

### From a local directory or the storage box

`--data-dir` (or `HFP_DEMO_DATA_DIR`) is the directory that holds the `dt=YYYY-MM-DD/` directories:

```bash
# the storage box mounted over WebDAV
just demo-run report --source local --data-dir "/Volumes/<storagebox>/2025_HSL_RT/hsl/hfp" --day 2026-01-03
# or a local copy of some days, fetched read-only over SSH
rsync -a -e "ssh -p 23" --include='part-*.parquet' --exclude='*' \
    "$HFP_ARCHIVE_REMOTE:2025_HSL_RT/hsl/hfp/dt=2026-01-03/" ~/hfp-demo-data/hsl/hfp/dt=2026-01-03/
just demo-run marey --source local --data-dir ~/hfp-demo-data/hsl/hfp --day 2026-01-03 --route 1500
```

Reading over WebDAV works but is slower than a local copy. On macOS the terminal app needs the Network
Volumes permission to read the mount.

## What the numbers mean

- **Service day.** `--day` is the service day (`oday`). Its departures after midnight are received on the
  next UTC day, so they sit in the next `dt` partition, which is read too when the source has it.
- **Delay** is `-dl` at the ARR and DEP events, in seconds, positive when late (HFP's `dl` is negative
  behind schedule). Values beyond ±1 h are dropped as glitches. A stop event is **on time** when it is
  1 min early to 3 min late. `p90_s` is the 90th percentile.
- **Ten latest routes** are ranked by mean delay among routes with at least 200 events, so rare night
  routes with a handful of events do not dominate.
- **Hours** are local time (Europe/Helsinki), in service day order from 04 to 03.
- Metro and ferries send only VP events without `dl`, so they are missing from the report.

## The Marey chart

Time runs on the x axis and `odo` on the y axis; `odo` is the distance the vehicle has travelled on the
journey, in km. Each departure (`oper`, `veh`, `jrn`, `oday`) is one line, with one panel per direction.
Steep parts mean fast running. Flat parts are stops, terminals and congestion, and lines that come
together show bunching. Hovering shows a departure's start time, vehicle and journey number. VP messages
come every second; the chart keeps one point per 10 s.

`--route` is the route id as in the data (`route`), not the public line number: bus 500 is `1500` and
tram 4 is `1004`. If a route has no data, the demo lists the busiest routes of the day. `--window`
sets the initial zoom; the whole day stays reachable by zooming out. The output defaults to
`marey-<route>-<day>.html`.

The chart is made with **Plotly**, which is already a project dependency. The chart is one
self-contained HTML file with plotly.js embedded (about 8 MB), so it opens without a network on a
presentation laptop. Its WebGL traces handle the ~40 000 points of a busy route smoothly, and hover
and zoom let you explore a bunching episode live, which a static matplotlib image cannot do.

## Data available

Azure held 2026-01-01 to 2026-01-06 and 2026-10-15 when the demo was written; the storage box holds
every converted day. Good demo days are 2026-01-05 (Mon) and 2026-01-03 (Sat).
