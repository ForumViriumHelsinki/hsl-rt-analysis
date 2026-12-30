"""Demo analyses of the HSL HFP archive (format v1), read from Azure Blob or a local/mounted directory.

Commands:
  report  punctuality as text: delay per transport mode, the ten latest routes, delay by hour
          (--compare shows the days side by side, e.g. a weekday and a weekend day)
  marey   Marey chart of one route and service day as an HTML file

Sources:
  --source azure  AZURE_BLOB_SAS_URL (container URL with a SAS token) and AZURE_HFP_PREFIX
                  (default /hsl/hfp/), from the environment or --env-file
  --source local  --data-dir (or HFP_DEMO_DATA_DIR): the directory holding dt=YYYY-MM-DD/,
                  e.g. <mount>/2025_HSL_RT/hsl/hfp

Examples:
  hfp-demo report --source azure --day 2026-01-05
  hfp-demo report --source azure --day 2026-01-05 --compare 2026-01-03
  hfp-demo marey --source local --data-dir ~/hfp-demo-data/hsl/hfp --day 2026-01-03 --route 1500 \\
      --window 07:00-10:00
"""

import argparse
import datetime as dt
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from hsl_rt_analysis.hfp_demo.marey import write_marey
from hsl_rt_analysis.hfp_demo.punctuality import build_report
from hsl_rt_analysis.hfp_demo.source import DEFAULT_AZURE_PREFIX, Source, SourceError, azure_source, local_source


logger = logging.getLogger(__name__)

MAX_DAYS = 31
EXIT_ERROR = 2


def setup_logging(log_level: str) -> None:
    """Configure logging with the specified level.

    Args:
        log_level: Logging level string (DEBUG, INFO, WARNING, ERROR).
    """
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # The Azure SDK logs request URLs at INFO; keep it quiet even though DuckDB, not the SDK, reads here.
    logging.getLogger("azure").setLevel(logging.WARNING)


def parse_day(value: str) -> dt.date:
    """Parse a YYYY-MM-DD day argument.

    Args:
        value: The argument.

    Returns:
        The date.

    Raises:
        argparse.ArgumentTypeError: If it is not a valid day.
    """
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a day (YYYY-MM-DD): {value}") from exc


def parse_window(value: str) -> tuple[dt.time, dt.time]:
    """Parse a local time window such as `07:00-10:00`.

    Args:
        value: The argument.

    Returns:
        Start and end time.

    Raises:
        argparse.ArgumentTypeError: If it is not a valid window.
    """
    try:
        start, end = (dt.time.fromisoformat(part) for part in value.split("-"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a window (HH:MM-HH:MM): {value}") from exc
    if end <= start:
        raise argparse.ArgumentTypeError(f"window ends before it starts: {value}")
    return start, end


def _common(parser: argparse.ArgumentParser) -> None:
    """Add the source and day options shared by all commands.

    Args:
        parser: A subcommand parser.
    """
    parser.add_argument("--source", choices=["azure", "local"], default="azure", help="where to read (default azure)")
    parser.add_argument("--data-dir", type=Path, help="local source: directory holding dt=YYYY-MM-DD/")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="file with the Azure settings")
    parser.add_argument("--day", type=parse_day, help="service day (oday)")
    parser.add_argument("--log", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments (default sys.argv).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="punctuality report as text")
    _common(report)
    report.add_argument("--from", dest="start", type=parse_day, help="first service day of a range")
    report.add_argument("--to", dest="end", type=parse_day, help="last service day of a range")
    report.add_argument("--compare", type=parse_day, help="a second day to show side by side with --day")
    report.add_argument("--output", type=Path, help="also write the report to this file")
    marey = sub.add_parser("marey", help="Marey chart of one route and day (HTML)")
    _common(marey)
    marey.add_argument("--route", required=True, help="route id as in the data, e.g. 1500 (bus 500), 1004 (tram 4)")
    marey.add_argument("--output", type=Path, help="HTML file (default marey-<route>-<day>.html)")
    marey.add_argument("--window", type=parse_window, help="local time range shown at first, e.g. 07:00-10:00")
    return parser.parse_args(argv)


def report_days(args: argparse.Namespace) -> list[dt.date]:
    """Return the service days a report covers, from --day, --from/--to and --compare.

    Args:
        args: Parsed arguments.

    Returns:
        Days in order (the --compare day last).

    Raises:
        SourceError: If the days are missing, inconsistent or too many.
    """
    if args.day and (args.start or args.end):
        raise SourceError("give either --day or --from/--to")
    if args.compare and not args.day:
        raise SourceError("--compare needs --day")
    if args.day:
        return [args.day, args.compare] if args.compare else [args.day]
    if not (args.start and args.end) or args.end < args.start:
        raise SourceError("give --day, or --from and --to with --from <= --to")
    count = (args.end - args.start).days + 1
    if count > MAX_DAYS:
        raise SourceError(f"at most {MAX_DAYS} days at a time ({count} requested)")
    return [args.start + dt.timedelta(days=i) for i in range(count)]


def open_source(args: argparse.Namespace) -> Source:
    """Open the source chosen on the command line.

    Args:
        args: Parsed arguments.

    Returns:
        The source.

    Raises:
        SourceError: If its settings are missing.
    """
    if args.source == "local":
        data_dir = args.data_dir or os.environ.get("HFP_DEMO_DATA_DIR")
        if not data_dir:
            raise SourceError("--source local needs --data-dir or HFP_DEMO_DATA_DIR")
        return local_source(Path(data_dir).expanduser())
    sas_url = os.environ.get("AZURE_BLOB_SAS_URL", "").strip()
    if not sas_url:
        raise SourceError(f"AZURE_BLOB_SAS_URL is not set (looked in the environment and {args.env_file})")
    return azure_source(sas_url, os.environ.get("AZURE_HFP_PREFIX") or DEFAULT_AZURE_PREFIX)


def run(args: argparse.Namespace) -> int:
    """Run a command.

    Args:
        args: Parsed arguments.

    Returns:
        Exit status.

    Raises:
        SourceError: If the options or the source are wrong.
    """
    if args.command == "report":
        days = report_days(args)
        source = open_source(args)
        logger.info("Source: %s", source.label)
        text = build_report(source, days, compare=bool(args.compare))
        sys.stdout.write(text)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
            logger.info("Wrote %s", args.output)
        return 0
    if not args.day:
        raise SourceError("marey needs --day")
    source = open_source(args)
    logger.info("Source: %s", source.label)
    output = args.output or Path(f"marey-{args.route}-{args.day.isoformat()}.html")
    return 0 if write_marey(source, args.route, args.day, output, args.window) else 1


def main(argv: list[str] | None = None) -> int:
    """Run the main logic.

    Args:
        argv: Arguments (default sys.argv).

    Returns:
        Exit status.
    """
    args = parse_args(argv)
    setup_logging(args.log)
    load_dotenv(args.env_file, override=False)
    try:
        return run(args)
    except SourceError as exc:
        logger.error("%s", exc)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
