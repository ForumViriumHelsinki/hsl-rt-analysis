"""Punctuality report: delay statistics from the `dl` field of the ARR and DEP events, as plain text.

`dl` is the offset from the timetable in seconds, negative when the vehicle is behind schedule. The
report turns it into a delay (`-dl`, positive = late) and calls a stop event on time when it is at most
one minute early and three minutes late. Values beyond an hour are dropped as glitches.
"""

import datetime as dt
import logging

import pandas as pd

from hsl_rt_analysis.hfp_demo.source import Source


logger = logging.getLogger(__name__)

LOCAL_TZ = "Europe/Helsinki"
MAX_ABS_DL_S = 3600
ON_TIME_EARLY_S, ON_TIME_LATE_S = -60, 180
MIN_ROUTE_EVENTS = 200
TOP_ROUTES = 10
BAR_WIDTH = 30
# Hours are listed in service day order: the night after midnight belongs to the end of the day.
SERVICE_DAY_START_HOUR = 4

STATS_SQL = f"""
    count(*) AS events,
    round(avg(delay_s))::INTEGER AS mean_s,
    round(quantile_cont(delay_s, 0.9))::INTEGER AS p90_s,
    round(100 * avg((delay_s BETWEEN {ON_TIME_EARLY_S} AND {ON_TIME_LATE_S})::INTEGER), 1) AS on_time_pct
"""


def sql_list(values: list[str]) -> str:
    """Return values as a SQL list of string literals.

    Args:
        values: Strings (file globs or dates).

    Returns:
        `['a', 'b']` with quotes escaped.
    """
    return "[" + ", ".join("'" + v.replace("'", "''") + "'" for v in values) + "]"


def load_events(source: Source, days: list[dt.date]) -> int:
    """Read the ARR and DEP events of the service days into the temporary table `events`.

    Only seven columns are read, and the event type filter is pushed into the Parquet scan, so a day
    costs a few seconds even from Azure.

    Args:
        source: The archive.
        days: Service days (`oday`).

    Returns:
        Number of events loaded.
    """
    files = source.files_for(days)
    source.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT oday AS day, route, desi, transport_mode, -dl AS delay_s,
               hour(timezone('{LOCAL_TZ}', tst)) AS hour
        FROM read_parquet({sql_list(files)})
        WHERE event_type IN ('ARR', 'DEP') AND dl IS NOT NULL AND abs(dl) < {MAX_ABS_DL_S}
          AND oday IN ({", ".join(f"DATE '{d.isoformat()}'" for d in days)})
    """)
    row = source.con.execute("SELECT count(*) FROM events").fetchone()
    count = row[0] if row else 0
    logger.info("Loaded %d ARR/DEP events", count)
    return count


def stats(source: Source, keys: list[str]) -> pd.DataFrame:
    """Return the delay statistics of the loaded events grouped by some columns.

    Args:
        source: The archive whose connection holds the `events` table.
        keys: Grouping columns.

    Returns:
        One row per group, ordered by the keys.
    """
    group = ", ".join(keys)
    order = ", ".join(f"(hour + {24 - SERVICE_DAY_START_HOUR}) % 24" if k == "hour" else k for k in keys)
    return source.con.execute(f"SELECT {group}, {STATS_SQL} FROM events GROUP BY {group} ORDER BY {order}").df()


def latest_routes(source: Source, day: dt.date | None = None) -> pd.DataFrame:
    """Return the routes with the highest mean delay, ignoring routes with few events.

    Args:
        source: The archive whose connection holds the `events` table.
        day: Restrict to one service day, or None for all loaded days.

    Returns:
        Up to TOP_ROUTES rows, latest first.
    """
    where = f"WHERE day = DATE '{day.isoformat()}'" if day else ""
    return source.con.execute(f"""
        SELECT route, any_value(desi) AS desi, any_value(transport_mode) AS mode, {STATS_SQL}
        FROM events {where}
        GROUP BY route HAVING count(*) >= {MIN_ROUTE_EVENTS}
        ORDER BY mean_s DESC, route LIMIT {TOP_ROUTES}
    """).df()


def hour_bars(table: pd.DataFrame) -> pd.DataFrame:
    """Add a text bar of the mean delay to an hourly table.

    Args:
        table: Hourly statistics with a `mean_s` column.

    Returns:
        The table with a `mean delay` bar column.
    """
    top = max(int(table["mean_s"].max()), 1) if len(table) else 1
    bars = [("█" * round(BAR_WIDTH * max(m, 0) / top)).ljust(BAR_WIDTH) for m in table["mean_s"]]
    return table.assign(**{"mean delay": bars})


def day_label(day: dt.date) -> str:
    """Return a day with its weekday, e.g. `2026-01-05 Mon`.

    Args:
        day: The day.

    Returns:
        The label.
    """
    return f"{day.isoformat()} {day.strftime('%a')}"


def side_by_side(table: pd.DataFrame, key: str, days: list[dt.date]) -> pd.DataFrame:
    """Turn per-day rows into one row per key with the days' statistics next to each other.

    Args:
        table: Statistics with a `day` column and the key.
        key: The row key (e.g. `hour`).
        days: The days, in the column order wanted.

    Returns:
        Wide table with columns such as `mean_s Mon 01-05`, grouped per day.
    """
    table = table.assign(day=pd.to_datetime(table["day"]).dt.date)
    wide = table[[key]].drop_duplicates()
    for day in days:
        one = table[table["day"] == day].drop(columns=["day", "events"])
        suffix = f"{day.strftime('%a')} {day.strftime('%m-%d')}"
        one = one.rename(columns={c: f"{c} {suffix}" for c in one.columns if c != key})
        wide = wide.merge(one, on=key, how="left")
    return wide.convert_dtypes()


def text_table(title: str, table: pd.DataFrame) -> str:
    """Format a titled table.

    Args:
        title: Heading line.
        table: The data.

    Returns:
        Text block.
    """
    body = table.to_string(index=False) if len(table) else "(no data)"
    return f"{title}\n{'-' * len(title)}\n{body}\n"


def build_report(source: Source, days: list[dt.date], compare: bool = False) -> str:
    """Build the punctuality report for some service days.

    Args:
        source: The archive.
        days: Service days. With compare, each day gets its own columns instead of being pooled.
        compare: Show the days side by side.

    Returns:
        The report text.
    """
    load_events(source, days)
    names = ", ".join(day_label(d) for d in days)
    parts = [
        f"HSL HFP punctuality: {names} ({source.label})\n"
        f"Delay = -dl at ARR/DEP events, seconds (positive = late). "
        f"On time = {-ON_TIME_EARLY_S // 60} min early .. {ON_TIME_LATE_S // 60} min late.\n"
    ]
    if compare:
        modes = side_by_side(stats(source, ["day", "transport_mode"]), "transport_mode", days)
        parts.append(text_table("By transport mode", modes))
        for day in days:
            parts.append(text_table(f"Ten latest routes, {day_label(day)}", latest_routes(source, day)))
        parts.append(text_table(f"By hour ({LOCAL_TZ})", side_by_side(stats(source, ["day", "hour"]), "hour", days)))
    else:
        parts.append(text_table("By transport mode", stats(source, ["transport_mode"])))
        parts.append(text_table(f"Ten latest routes (at least {MIN_ROUTE_EVENTS} events)", latest_routes(source)))
        parts.append(text_table(f"By hour ({LOCAL_TZ})", hour_bars(stats(source, ["hour"]))))
    return "\n".join(parts)
