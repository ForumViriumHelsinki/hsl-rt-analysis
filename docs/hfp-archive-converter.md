# HFP archive converter (`hfp-archive`)

`hsl_rt_analysis.hfp_archive` converts the HSL HFP data on the Hetzner storage box from the current
layout (`raw/all/`, `interim/`) to the archive format v1 defined in
[`hfp-archive-format.md`](hfp-archive-format.md), one day at a time, without losing data in any
situation. A run can last weeks; it survives interruptions, sleep and lost connections.

## Setup

```bash
just setup
echo 'HFP_ARCHIVE_REMOTE=<user>@<user>.your-storagebox.de' >> .env   # not committed
```

| Environment variable | Meaning |
| --- | --- |
| `HFP_ARCHIVE_REMOTE` | SSH target of the storage box (key-based login on port 23 must work) |
| `AZURE_BLOB_SAS_URL` | Container URL with a SAS token (permissions read, create, write, list; no delete needed) |
| `AZURE_HFP_PREFIX` | Where the Parquet days go in the container, default `/hsl/hfp/`: `<container>/hsl/hfp/dt=YYYY-MM-DD/` |
| `AZURE_HFP_RAW_PREFIX` | When set (e.g. `/hsl/hfp-raw/`), the raw tars are copied to `<container><prefix>YYYY/MM/DD/`; empty or unset copies no tars |

`hfp-archive` reads `.env` from the working directory itself, so the SAS token never has to be on a
command line. Never commit `.env` or paste the token anywhere else.

Everything goes over SSH and rsync, so the WebDAV mount is not needed. The archive root
`2025_HSL_RT/` must hold the sentinel file `.hfp-archive-sentinel`, created once with:

```bash
ssh -p 23 <user>@<user>.your-storagebox.de touch 2025_HSL_RT/.hfp-archive-sentinel
```

Local state lives in `~/.local/state/hfp-archive/` (SQLite database `state.sqlite`, lock file
`run.lock`), scratch data in `~/hfp-archive-work/` (one directory per day, removed when the day is done).

## The state machine

| State | Reached when |
| --- | --- |
| `pending` | the day is known |
| `fetched` | the raw day is copied here and every file's SHA-256 equals the one computed on the storage box |
| `converted` | the Parquet parts, repeats and rejects are written and C1-C4 pass |
| `verified` | C8 (raw rebuild), C5 (tar, if kept) and C7 (interim) pass |
| `uploaded` | the tar and the `dt=` directory are on the storage box: uploaded to temporary names, SHA-256 read back on the server (C6), renamed; the manifest written last |
| `swapped` | `raw/all/<day>` and `interim/<day>` moved to `_superseded/`, after checking on the server that they still hold exactly what was converted |
| `done` | the manifest says `done` and the local scratch is removed |
| `needs_review` | a decision is needed: C7 failed, a source changed after the fetch, a conflict on the storage box |
| `failed` | a check or a step failed; `retry` resumes the day where it stopped |

The state is in SQLite and, from `uploaded` on, also in the day's `_manifest.json`
(`archive_state`). Every step first looks at what already exists, so a run that stops anywhere picks
up from the last recorded state. A `dt=` directory appears in one atomic rename, so readers never see a
half-uploaded day.

Before every step the run checks the stop flag, the sentinel on the storage box and the free local
disk; before uploading also the free space on the storage box (`--min-remote-free-gb`, default 200).
The first SIGINT / SIGTERM lets the current step finish and then stops; a second one aborts at once
(still safe: the step is redone). A lost connection is waited out for up to 6 hours; a missing
sentinel stops the run at once. Rsync and SSH run in their own process group, so a Ctrl-C does not
kill a transfer in the middle.

Days newer than today minus 14 days are never touched: dckr3's cron syncs only yesterday's
directories and keeps its own copies for 8 days. Days that have interim files but no raw files are
only reported.

## Commands

```bash
just archive run --days 2026-10-15 --dry-run   # fetch, convert, verify locally; nothing changes remotely
just archive run --days 2026-10-15             # one day for real (continues a dry-run day from verified)
just archive run --from 2025-03-11 --limit 3   # the next three days
just archive-bg                                # bulk run in tmux + caffeinate, log in ~/hfp-archive-work/logs/run.log
just archive-log                               # follow the log
just archive-status                            # progress per day (--all also lists finished days)
just archive report                            # interim-only days, needs_review, failed, reappeared originals
just archive retry 2026-01-05                  # resume a failed / needs_review day
just archive-stop                              # stop the bulk run after its current step
```

`archive-bg` keeps running when the terminal closes. `caffeinate -is` keeps the Mac from idle sleep
and, on AC power, from system sleep; a closed lid still sleeps the Mac unless it runs clamshell with
power and a display. After waking, the run waits for the network and carries on.

## Copying to Azure Blob storage

`replicate` copies finished days (manifest state `done` or `purged`, all checks passed) from the
storage box to the Azure container, to the Cool tier. It never deletes or overwrites a blob, except a
day's `_manifest.json`.

1. For each data file (Parquet parts, repeats, rejects, and the tar if `AZURE_HFP_RAW_PREFIX` is set),
   it downloads the file here, compares its SHA-256 with the storage box manifest, and uploads it as
   a new blob. The SDK checks the MD5 of every block, the blob gets `sha256` metadata and its
   Content-MD5, and the size and metadata are read back after the upload. One file at a time is on
   the local disk.
2. A blob that already exists with the same size and SHA-256 is skipped. A blob that exists with other
   content fails the day, and nothing is overwritten.
3. The manifest goes last. A `dt=` prefix without `_manifest.json` is incomplete, and the next run
   finishes it. Readers should treat a day as present only when its manifest is.
4. `--verify` downloads every blob back and compares its SHA-256. This costs Azure egress, so use it
   on a sample.

It has its own lock (`replicate.lock`), so it can run next to a conversion run. Failed days are tried
again on the next run. Three failures in a row stop the run, and so do an expired or refused SAS
token (exit code 5) and an Azure outage longer than 6 hours.

```bash
just archive azure-check                         # write, read back and list a probe blob
just archive replicate --days 2026-10-15 --verify  # one day, read back from Azure
just archive-replicate-bg                        # every converted day, in tmux
just archive-replica-status                      # copied / failed / not yet
```

The Azure copy of a manifest is the one from the time of copying (`done`). When a day is purged
later, the storage box manifest says `purged`, but the Azure copy is not updated.

## Daily operation

`just archive-daily` converts the days that have passed the cutoff and then copies every finished day
to Azure. On Linux, `just archive-timer-install` installs a systemd user timer that runs it every day
at 06:30, catching up missed runs. Run `loginctl enable-linger "$USER"` once so the timer also runs
while you are logged out. `just archive-timer-status` shows the next run and the last log lines.
The log is `~/hfp-archive-work/logs/daily.log`. While a bulk `archive-bg` run is still going, the
daily conversion step exits at once (the lock is taken) and only the copy runs.

## Running on a Linux server

The tool runs the same on Linux. It needs `git`, `uv`, `just`, `tmux`, `rsync` and an SSH key that the
storage box accepts on port 23. A server does not sleep, so `archive-bg` runs without `caffeinate`
there. Size the machine from the measurements below: at least 15 GB free on the work disk and 24 GB
RAM for the default `--memory-limit 8GB`. With less RAM, lower `--memory-limit`; DuckDB then spills
more to the work disk. By default DuckDB gets one thread per GB of the memory limit, at most one per
core: with all 32 cores of a big server and 8 GB it runs out of memory instead of spilling. On a
machine with plenty of RAM, raise the limit to use more cores. The options go after the command,
e.g. `just archive run --memory-limit 24GB --limit 1 --dry-run`.

1. Clone the repository, run `just setup` and write `HFP_ARCHIVE_REMOTE` to `.env`.
2. Check the connection: `ssh -p 23 "$HFP_ARCHIVE_REMOTE" ls 2025_HSL_RT/.hfp-archive-sentinel`.
3. Copy the state database from the machine that ran before, with the old machine's run stopped:
   `scp ~/.local/state/hfp-archive/state.sqlite <server>:.local/state/hfp-archive/`. It carries the
   `done` days, their audits and the `needs_review` decisions, which `purge-superseded` and
   `select_days` rely on. Never run two machines at once: the lock is local to each machine.
4. `just archive run --limit 1 --dry-run`, then `just archive run --limit 1`, then `just archive-bg`.

Without the copied database, finished days are still skipped (their raw directories are gone), but
days that need review are tried again, and the days finished on the old machine can only be purged
from there.

## Days left out

- 2025-03-11, the first raw day: collection started during the day, so the interim files hold more
  than the raw files (C7 fails). It stays `needs_review` and keeps its original layout. Without the
  state database, run with `--from 2025-03-12`.

## Corrupted messages

A line with a value that does not fit its column type, such as a timestamp with a corrupted digit, goes
verbatim to the day's `_rejects.json.gz`, and the day converts as usual. The hour is staged twice then: the
fast strict pass stops at the value, and a second pass tests every value. The log names the files, `just
archive report` lists the days with rejected lines, and C8 proves that the files still rebuild exactly. More
than 100 such lines in a day (`TooManyBadValuesError`) stop the day: check whether the feed's format changed.

Days that failed on such lines or on odd file names before this was handled finish with
`just archive retry <day> ...` followed by a normal run.

## Before purging `_superseded/`

The storage box has 1.2 TB free and is shared with other projects. The new files take roughly
1.4 TB with the tar (0.6 TB without), while the originals stay in `_superseded/`, so the box fills
up about halfway through the bulk run. The run then stops by itself (`--min-remote-free-gb`), and
the superseded data of finished days has to be purged.

1. `just archive audit --from <first> --to <last>` checks every converted day on the storage box
   alone, without trusting the local database:
   - the manifest says every required check passed and the schema version is 1;
   - the SHA-256 of every Parquet file, the repeats, the rejects and the tar, computed on the server
     now, equals the manifest (no damage since the upload);
   - `_superseded/` holds exactly the files the manifest lists as converted, by name and SHA-256;
   - the original paths `raw/all/<day>` and `interim/<day>` are gone (nothing reappeared).
2. `--deep` additionally downloads the Parquet files and rebuilds every raw file, comparing it with
   the manifest's `content_sha256` (C8 again, independent of the conversion run). Run it on a sample,
   e.g. one day per week, or on all days if time allows (about the download time of the Parquet files).
3. `just archive status` and `just archive report` must show no `failed` / `needs_review` day in the
   range that you have not decided about.
4. `just archive purge-superseded --before <day>` lists what would be deleted, per day and in GB.
   Only `done` days with a passed audit from the last 7 days are included; others are listed as
   blocked with the reason.
5. `just archive purge-superseded --before <day> --execute` deletes them. Nothing outside
   `_superseded/` can be deleted by the tool.

## Restoring raw files

```bash
just archive restore 2026-10-15 --out /tmp/restored
```

downloads the day's `dt=` directory and writes every raw file with its original content (the gzip
bytes differ from the original gzip, the decompressed content is identical). For a day with a tar, the
tar holds the byte-exact original gzip files.

## Measurements

2026-10-15, a full October 2026 day, on a MacBook with 14 cores and 48 GB RAM (DuckDB memory limit
8 GB, all cores):

| Measure | Value |
| --- | --- |
| Raw | 5,087 files, 1.59 GB gzip, 85.0 M lines (24 % exact repeats, 0 rejects) |
| Parquet | 64.5 M rows, 9 parts, 1.05 GB, plus `_repeats.parquet` 58 MB; no row needed `payload_raw` |
| Raw tar | 1.60 GB |
| Fetch | about 3 min download (~10 MB/s) + 2 min server-side SHA-256 of raw and interim |
| Convert (stage, parts, C1-C4) | 407 s |
| Verify (C8, tar + C5, C7) | 321 s |
| Upload + swap + done | 1.5 min |
| Peak local working disk | 7.4 GB (raw copy, stage, DuckDB spill, parts) |
| Peak process memory | 20 GB (DuckDB exceeds its limit during the hourly staging and the C8 rebuild) |

A first measurement with 6-hour VP parts and verbatim repeats peaked at 17.5 GB of working disk and
took 30 minutes; 3-hour parts and repeats stored as distances brought it to the figures above.
Expect roughly 15-20 minutes per full day, so the 600 raw days take about a week of running time.
