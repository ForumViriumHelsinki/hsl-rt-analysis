"""Tests for the HFP demo: sources, punctuality report, Marey chart and CLI, on synthetic archives."""

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import pytest

from hsl_rt_analysis.hfp_archive.pipeline import Pipeline
from hsl_rt_analysis.hfp_demo import cli, punctuality
from hsl_rt_analysis.hfp_demo.marey import journey_points, write_marey
from hsl_rt_analysis.hfp_demo.punctuality import build_report, latest_routes, load_events, stats
from hsl_rt_analysis.hfp_demo.source import SourceError, azure_source, local_source
from tests.hfp_archive.conftest import DAY, Box
from tests.hfp_demo.conftest import MON, SUN, TUE


def test_local_source_reads_only_part_files(archive: Path) -> None:
    """The glob skips the manifest, repeats and macOS `._` files, and adds the next day for the tail."""
    source = local_source(archive)
    files = source.files_for([MON])
    assert files == [source.day_glob(MON), source.day_glob(TUE)]
    rows = source.con.execute(f"SELECT count(*) FROM read_parquet({punctuality.sql_list(files)})").fetchone()
    assert rows == (15,)


def test_missing_day_is_an_error(archive: Path) -> None:
    """A day the source does not hold stops the demo with a clear message."""
    with pytest.raises(SourceError, match="2026-01-09"):
        local_source(archive).files_for([dt.date(2026, 1, 9)])


def test_missing_directory_is_an_error(tmp_path: Path) -> None:
    """A wrong --data-dir is reported, not read as an empty archive."""
    with pytest.raises(SourceError, match="Not a directory"):
        local_source(tmp_path / "nope")


def test_delay_statistics(archive: Path) -> None:
    """Delays are -dl of the service day's ARR/DEP events, glitches and other days dropped."""
    source = local_source(archive)
    assert load_events(source, [MON]) == 6
    bus = stats(source, ["transport_mode"]).set_index("transport_mode").loc["bus"]
    assert (bus["events"], bus["mean_s"], bus["p90_s"], bus["on_time_pct"]) == (5, 78, 192, 80.0)


def test_hours_are_local_and_in_service_day_order(archive: Path) -> None:
    """06:30 UTC is 08 in Helsinki in winter, and the after-midnight tail comes last."""
    source = local_source(archive)
    load_events(source, [MON])
    assert list(stats(source, ["hour"])["hour"]) == [8, 9, 11, 0]


def test_latest_routes(archive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Routes are ranked by mean delay, and routes with few events are left out."""
    source = local_source(archive)
    load_events(source, [MON])
    monkeypatch.setattr(punctuality, "MIN_ROUTE_EVENTS", 1)
    assert list(latest_routes(source)["route"]) == ["1004", "1500"]
    monkeypatch.setattr(punctuality, "MIN_ROUTE_EVENTS", 2)
    assert list(latest_routes(source)["route"]) == ["1500"]


def test_compare_report(archive: Path) -> None:
    """With compare, each day gets its own columns, in the order given."""
    text = build_report(local_source(archive), [MON, SUN], compare=True)
    header = next(line for line in text.splitlines() if line.startswith(" hour") or line.startswith("hour"))
    assert header.index("Mon 01-05") < header.index("Sun 01-04")
    assert "Ten latest routes, 2026-01-04 Sun" in text


def test_marey_points(archive: Path) -> None:
    """Marey points are the route's VP rows with an odometer, one line per departure, in km."""
    points = journey_points(local_source(archive), "1500", MON)
    assert len(points[["oper", "veh", "jrn", "oday"]].drop_duplicates()) == 2
    assert points["km"].max() == 2.0
    assert set(points["dir"]) == {"1", "2"}


def test_marey_html(archive: Path, tmp_path: Path) -> None:
    """The chart is written as one HTML file with plotly.js embedded."""
    output = tmp_path / "out" / "marey.html"
    window = (dt.time(8), dt.time(9))
    assert write_marey(local_source(archive), "1500", MON, output, window) == 2
    html = output.read_text(encoding="utf-8")
    assert "Marey chart: line 500" in html
    assert "plotly.js" in html


def test_marey_unknown_route_writes_nothing(archive: Path, tmp_path: Path) -> None:
    """A route without data writes no file and reports failure."""
    output = tmp_path / "marey.html"
    assert write_marey(local_source(archive), "9999", MON, output) == 0
    assert not output.exists()


def test_demo_on_a_converted_day(make_box: Callable[..., Box], tmp_path: Path) -> None:
    """The demo reads a day written by the real converter (archive format v1)."""
    box = make_box()
    Pipeline(box.settings, box.remote, box.db).run([DAY])
    source = local_source(box.root / "hsl" / "hfp")
    day = dt.date.fromisoformat(DAY)
    assert write_marey(source, "1001", day, tmp_path / "marey.html") == 1
    assert "By hour" in build_report(source, [day])


def test_cli_report_local(archive: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The report command prints the report and writes it to --output."""
    output = tmp_path / "report.txt"
    argv = ["report", "--source", "local", "--data-dir", str(archive), "--day", "2026-01-05", "--output", str(output)]
    assert cli.main([*argv, "--env-file", str(tmp_path / "none.env")]) == 0
    assert "Ten latest routes" in capsys.readouterr().out
    assert "By transport mode" in output.read_text(encoding="utf-8")


def test_cli_azure_without_sas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without AZURE_BLOB_SAS_URL the Azure source fails with exit status 2."""
    monkeypatch.delenv("AZURE_BLOB_SAS_URL", raising=False)
    argv = ["report", "--source", "azure", "--day", "2026-01-05", "--env-file", str(tmp_path / "none.env")]
    assert cli.main(argv) == cli.EXIT_ERROR


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--day", "2026-01-05", "--from", "2026-01-01", "--to", "2026-01-02"], "either --day"),
        (["--compare", "2026-01-04"], "--compare needs --day"),
        (["--from", "2026-01-05", "--to", "2026-01-01"], "--from <= --to"),
        (["--from", "2026-01-01", "--to", "2026-03-01"], "at most"),
    ],
)
def test_report_days_rejects_bad_ranges(argv: list[str], message: str) -> None:
    """Inconsistent day options are refused before anything is read."""
    with pytest.raises(SourceError, match=message):
        cli.report_days(cli.parse_args(["report", *argv]))


def test_report_days_range() -> None:
    """--from/--to covers every day of the range."""
    args = cli.parse_args(["report", "--from", "2026-01-01", "--to", "2026-01-03"])
    assert cli.report_days(args) == [dt.date(2026, 1, 1), dt.date(2026, 1, 2), dt.date(2026, 1, 3)]


def test_azure_source_needs_a_sas_token() -> None:
    """A container URL without a SAS query is refused before any connection is made."""
    with pytest.raises(SourceError, match="SAS token"):
        azure_source("https://account.blob.core.windows.net/container")
