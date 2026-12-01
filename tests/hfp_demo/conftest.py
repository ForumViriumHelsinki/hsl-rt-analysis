"""Fixtures: small synthetic archive roots in the v1 layout, written by hand or by the real converter."""

import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tests.hfp_archive.conftest import make_box  # noqa: F401  (fixture used by test_demo_pipeline_day)


MON, SUN, TUE = dt.date(2026, 1, 5), dt.date(2026, 1, 4), dt.date(2026, 1, 6)

# The columns the demo reads, with their archive types.
COLUMNS = {
    "event_type": "VARCHAR",
    "transport_mode": "VARCHAR",
    "route": "VARCHAR",
    "desi": "VARCHAR",
    "dir": "VARCHAR",
    "start": "VARCHAR",
    "oper": "SMALLINT",
    "veh": "INTEGER",
    "jrn": "INTEGER",
    "dl": "INTEGER",
    "odo": "INTEGER",
    "tst": "TIMESTAMPTZ",
    "oday": "DATE",
}


def event(kind: str, tst: str, oday: dt.date, dl: int | None = None, **fields: object) -> dict[str, object]:
    """Return one synthetic row; route 1500 (bus 500), direction 1, vehicle 22/1400 unless overridden.

    Args:
        kind: Event type.
        tst: UTC timestamp, ISO format.
        oday: Service day.
        dl: Timetable offset in seconds (negative = late).
        **fields: Other columns to set.

    Returns:
        The row.
    """
    row: dict[str, object] = {
        "event_type": kind, "transport_mode": "bus", "route": "1500", "desi": "500", "dir": "1", "start": "08:05",
        "oper": 22, "veh": 1400, "jrn": 1, "dl": dl, "odo": None, "tst": tst + "Z", "oday": oday,
    }  # fmt: skip
    row.update(fields)
    return row


def write_partition(root: Path, partition: dt.date, rows: list[dict[str, object]]) -> Path:
    """Write rows as `dt=<partition>/part-000.parquet` with the archive column types.

    Args:
        root: Archive root (the directory holding `dt=*`).
        partition: The `dt` value.
        rows: Rows from event().

    Returns:
        The partition directory.
    """
    day_dir = root / f"dt={partition.isoformat()}"
    day_dir.mkdir(parents=True)
    frame = pd.DataFrame(rows, columns=list(COLUMNS)).astype({"tst": str, "oday": str})  # noqa: F841
    casts = ", ".join(f"CAST({name} AS {kind}) AS {name}" for name, kind in COLUMNS.items())
    duckdb.sql(f"COPY (SELECT {casts} FROM frame) TO '{day_dir / 'part-000.parquet'}' (FORMAT parquet)")
    return day_dir


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Return an archive root with three partitions whose delays are known.

    - Monday, bus 500: delays 0, 60, 120, 240 and -30 s (mean 78, p90 192, on time 80 %), plus one row
      of a Sunday departure that was received on Monday, and two rows that must be dropped (no dl,
      |dl| > 1 h).
    - Monday, tram 4: one event 600 s late.
    - Sunday, bus 500: two events 30 s late.
    - Tuesday partition: a Monday departure received after midnight (the service day's tail).
    - Junk that must not be read: a manifest, a macOS resource fork and a repeats file.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        The archive root.
    """
    root = tmp_path / "hsl" / "hfp"
    mon = [
        event("DEP", "2026-01-05T06:30:00", MON, dl=0),
        event("DEP", "2026-01-05T06:40:00", MON, dl=-60),
        event("ARR", "2026-01-05T07:10:00", MON, dl=-120),
        event("DEP", "2026-01-05T07:20:00", MON, dl=30),
        event("ARR", "2026-01-05T07:30:00", MON, dl=None),
        event("DEP", "2026-01-05T07:40:00", MON, dl=-5000),
        event("DEP", "2026-01-05T00:10:00", SUN, dl=-900),
        event("DEP", "2026-01-05T09:00:00", MON, dl=-600, route="1004", desi="4", transport_mode="tram"),
        event("VP", "2026-01-05T06:30:00", MON, odo=0),
        event("VP", "2026-01-05T06:31:00", MON, odo=500),
        event("VP", "2026-01-05T06:33:00", MON, odo=1500),
        event("VP", "2026-01-05T06:40:00", MON, odo=0, veh=1401, dir="2", start="08:15"),
        event("VP", "2026-01-05T06:45:00", MON, odo=2000, veh=1401, dir="2", start="08:15"),
        event("VP", "2026-01-05T06:45:00", MON, odo=2000, route="1004"),
    ]
    day_dir = write_partition(root, MON, mon)
    (day_dir / "_manifest.json").write_text("{}")
    (day_dir / "._part-000.parquet").write_bytes(b"\x00\x05\x16\x07 not parquet")
    (day_dir / "_repeats.parquet").write_bytes(b"not parquet either")
    write_partition(root, SUN, [event("DEP", "2026-01-04T10:00:00", SUN, dl=-30)] * 2)
    write_partition(root, TUE, [event("DEP", "2026-01-05T22:30:00", MON, dl=-240)])
    return root
