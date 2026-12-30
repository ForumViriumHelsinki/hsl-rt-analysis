"""Tests of days with corrupted messages: values that do not fit their type and odd route names."""

import gzip
import json
import logging
from collections.abc import Callable

import duckdb
import pytest

from hsl_rt_analysis.hfp_archive import convert
from hsl_rt_analysis.hfp_archive.pipeline import Pipeline
from hsl_rt_analysis.hfp_archive.state import DayState
from tests.hfp_archive.conftest import DAY, Box, lines_dep, make_interim_day, snapshot, vp, write_gz
from tests.hfp_archive.test_pipeline import assert_converted, run


# As seen on 2025-04-18: a digit of tst and letters of two keys were corrupted in the same message.
BAD_VP = (
    vp("3002L", 8, 7)
    .replace(f"{DAY}T08:00:07.123Z", f"{DAY}T08:00:07.?23Z")
    .replace('"hdg"', '"`dg"')
    .replace('"lat"', '"da|"')
)
# As seen on 2026-02-21: only ttdep is corrupted.
BAD_DEP = lines_dep("3002L", 8).replace("T08:10:00.000Z", "T08:10;00.000Z")


def add_raw(box: Box, route: str, lines: list[str], hour: int = 8) -> str:
    """Add a raw file to the box's day.

    Args:
        box: The fake storage box.
        route: Route id, which names the file.
        lines: Lines without newlines.
        hour: Receive hour.

    Returns:
        The file name.
    """
    raw_dir = box.root / "raw" / "all" / DAY
    name = f"{route}-{DAY}T{hour:02d}.txt.gz"
    write_gz(raw_dir / name, "\n".join(lines) + "\n")
    box.raw_before = snapshot(raw_dir)
    return name


def test_corrupted_values_are_rejected_verbatim(make_box: Callable[..., Box]) -> None:
    """A line with a value that does not fit goes to the rejects; the rest of the day converts as usual."""
    box = make_box()
    good = [vp("3002L", 8, s) for s in range(3)]
    name = add_raw(box, "3002L", [good[0], BAD_VP, good[1], BAD_VP, BAD_DEP, good[2], lines_dep("3002L", 8)])
    # The interim builder kept the corrupted VP lines too: C7 must not take them for data that raw lacks.
    make_interim_day(box.base, vp_rows={"3002": 5})
    box.interim_before = snapshot(box.root / "interim" / DAY)
    run(box)
    manifest = assert_converted(box)
    assert all(check["ok"] for check in manifest["checks"].values())
    assert manifest["counts"]["rejected"] == 5  # two of them from the synthetic day itself
    assert manifest["counts"]["rejected_bad_values"] == 3
    dt = box.root / "hsl" / "hfp" / f"dt={DAY}"
    rejects = [json.loads(line) for line in gzip.decompress((dt / "_rejects.json.gz").read_bytes()).splitlines()]
    assert [r for r in rejects if r["source_file"] == name] == [
        {"source_file": name, "line_no": 1, "line": BAD_VP},
        {"source_file": name, "line_no": 3, "line": BAD_VP},
        {"source_file": name, "line_no": 4, "line": BAD_DEP},
    ]
    rows = duckdb.sql(f"SELECT count(*) FROM '{dt}/part-*.parquet' WHERE topic_route_id = '3002L'").fetchone()
    assert rows == (4,)


def test_hour_with_only_corrupted_lines(make_box: Callable[..., Box]) -> None:
    """A file and an hour without a single good line still convert and rebuild."""
    box = make_box()
    add_raw(box, "3002L", [BAD_VP], hour=11)
    run(box)
    manifest = assert_converted(box)
    assert manifest["checks"]["C8 raw rebuild"]["ok"] is True
    assert manifest["counts"]["rejected_bad_values"] == 1


def test_many_bad_values_fail_the_day(make_box: Callable[..., Box], monkeypatch: pytest.MonkeyPatch) -> None:
    """Many values that do not fit mean a changed feed: the day stops instead of rejecting it wholesale."""
    monkeypatch.setattr(convert, "MAX_BAD_VALUE_LINES", 2)
    box = make_box()
    add_raw(box, "3002L", [BAD_VP, BAD_VP, BAD_DEP])
    run(box)
    record = box.db.require(DAY)
    assert record.state == DayState.FAILED
    assert "TooManyBadValuesError: 3 lines" in (record.last_error or "")
    assert snapshot(box.root / "raw" / "all" / DAY) == box.raw_before
    # Nothing is lost: once the limit allows it, retry finishes the day.
    monkeypatch.setattr(convert, "MAX_BAD_VALUE_LINES", 3)
    pipeline = Pipeline(box.settings, box.remote, box.db)
    pipeline.retry(DAY)
    pipeline.run([DAY])
    assert_converted(box)


def test_clean_hours_are_staged_once(make_box: Callable[..., Box], caplog: pytest.LogCaptureFixture) -> None:
    """Only the hour that holds a corrupted value is staged a second time."""
    box = make_box()
    add_raw(box, "3002L", [BAD_VP], hour=9)
    with caplog.at_level(logging.WARNING):
        run(box)
    again = [r.getMessage()[:13] for r in caplog.records if "staging again" in r.getMessage()]
    assert again == [f"{DAY}T09"]


@pytest.mark.parametrize("route", ["", "4\x1d70"], ids=["empty", "control-character"])
def test_odd_route_names(make_box: Callable[..., Box], route: str) -> None:
    """A file named after an empty or corrupted route converts and rebuilds like any other."""
    box = make_box()
    name = add_raw(box, route, [vp(route, 8, s) for s in range(3)])
    run(box)
    manifest = assert_converted(box)
    assert manifest["checks"]["C8 raw rebuild"]["ok"] is True
    assert name in {f["name"] for f in manifest["source"]["files"]}


def test_fits_covers_every_typed_field() -> None:
    """The test for corrupted values knows every strict cast of the staging SQL."""
    stage_sql = convert.sql("stage_hour.sql")
    keys = dict(convert.CAST_RE.findall(stage_sql))
    assert {"tst", "ttarr", "ttdep", "oday", "tsi", "lat", "tlp-att-seq"} <= keys.keys()
    assert stage_sql.count("(f->>'") == len(keys)
    con = duckdb.connect()
    con.execute(f"CREATE MACRO fits(f, geohash_level) AS ({convert.fits_sql(stage_sql)})")

    def fits(payload: dict[str, object], level: str | None = "5") -> bool:
        return con.execute("SELECT fits(?::JSON, ?::VARCHAR)", [json.dumps(payload), level]).fetchone()[0]

    assert fits({"tst": "2026-01-05T08:00:07.123Z", "oper": 22, "spd": 4.5, "stop": None, "desi": "?"})
    assert fits({}, None)
    assert not fits({}, "?")
    assert [key for key in keys if fits({key: "1?"})] == []
