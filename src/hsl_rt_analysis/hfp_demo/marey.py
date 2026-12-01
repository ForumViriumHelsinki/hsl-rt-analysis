"""Marey chart of one route and service day: time on x, odometer (distance along the journey) on y.

Every departure (`oper`, `veh`, `jrn`, `oday`) is one line. Steep lines are fast running, flat parts are
stops and congestion, and lines that come together show bunching. The chart is written with Plotly as
one self-contained HTML file: Plotly is already a project dependency, its WebGL traces handle the tens of
thousands of points of a busy route smoothly, and the hover shows which departure a line is, which a
static matplotlib image cannot do in a live demo.
"""

import datetime as dt
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hsl_rt_analysis.hfp_demo.punctuality import LOCAL_TZ, sql_list
from hsl_rt_analysis.hfp_demo.source import Source


logger = logging.getLogger(__name__)

BUCKET_S = 10
JOURNEY = ["oper", "veh", "jrn", "oday"]
DIRECTION_COLORS = {"1": "#1f6fb4", "2": "#c4472b"}


def journey_points(source: Source, route: str, day: dt.date) -> pd.DataFrame:
    """Return the VP positions of a route's departures on a service day, one point per 10 seconds.

    VP messages come every second; keeping the furthest odometer reading per 10-second bucket cuts the
    data tenfold without a visible change at the scale of a day.

    Args:
        source: The archive.
        route: Route id as in the `route` column (e.g. `1500`, `1004`).
        day: Service day (`oday`).

    Returns:
        Columns oper, veh, jrn, oday, dir, start, desi, t (local time, naive) and km, ordered by journey
        and time.
    """
    files = source.files_for([day])
    return source.con.execute(
        f"""
        SELECT oper, veh, jrn, oday, any_value(dir) AS dir, any_value(start) AS start,
               any_value(desi) AS desi,
               timezone('{LOCAL_TZ}', time_bucket(INTERVAL '{BUCKET_S} seconds', tst)) AS t,
               max(odo) / 1000.0 AS km
        FROM read_parquet({sql_list(files)})
        WHERE event_type = 'VP' AND route = $route AND oday = $day AND odo IS NOT NULL AND tst IS NOT NULL
        GROUP BY ALL
        ORDER BY oper, veh, jrn, oday, t
        """,
        {"route": route, "day": day},
    ).df()


def busiest_routes(source: Source, day: dt.date, limit: int = 10) -> pd.DataFrame:
    """Return the routes with the most departures on a day, as suggestions when a route has no data.

    Args:
        source: The archive.
        day: Service day.
        limit: Number of routes.

    Returns:
        Columns route, desi, mode, departures.
    """
    files = source.files_for([day])
    return source.con.execute(
        f"""
        SELECT route, any_value(desi) AS desi, any_value(transport_mode) AS mode,
               count(DISTINCT (oper, veh, jrn)) AS departures
        FROM read_parquet({sql_list(files)})
        WHERE event_type = 'DEP' AND oday = $day
        GROUP BY route ORDER BY departures DESC LIMIT {limit}
        """,
        {"day": day},
    ).df()


def direction_trace(points: pd.DataFrame, direction: str) -> go.Scattergl:
    """Return one WebGL line trace holding every departure of a direction, separated by gaps.

    One trace per direction instead of one per departure keeps the browser fast with hundreds of
    departures; the gaps (None rows) keep the departures as separate lines.

    Args:
        points: Points of one direction, ordered by journey and time.
        direction: `1` or `2`.

    Returns:
        The trace.
    """
    xs: list[object] = []
    ys: list[object] = []
    labels: list[object] = []
    for (oper, veh, jrn, _oday), journey in points.groupby(JOURNEY, sort=False):
        label = f"start {journey['start'].iat[0]}, vehicle {oper}/{veh}, journey {jrn}"
        xs += [*journey["t"], None]
        ys += [*journey["km"], None]
        labels += [label] * len(journey) + [None]
    return go.Scattergl(
        x=xs,
        y=ys,
        customdata=labels,
        mode="lines",
        line={"width": 1.2, "color": DIRECTION_COLORS.get(direction, "#555555")},
        name=f"direction {direction}",
        hovertemplate="%{customdata}<br>%{x|%H:%M:%S}, %{y:.1f} km<extra></extra>",
    )


def marey_figure(
    points: pd.DataFrame, route: str, day: dt.date, window: tuple[dt.time, dt.time] | None = None
) -> go.Figure:
    """Build the Marey chart, one panel per direction with a shared time axis.

    Args:
        points: Output of journey_points.
        route: Route id, for the title.
        day: Service day, for the title.
        window: Local time range shown at first (the rest stays reachable by zooming out).

    Returns:
        The figure.
    """
    directions = sorted(points["dir"].dropna().unique())
    counts = points.groupby("dir")[JOURNEY].apply(lambda g: len(g.drop_duplicates()))
    fig = make_subplots(
        rows=len(directions),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[f"Direction {d}: {counts[d]} departures" for d in directions],
    )
    for row, direction in enumerate(directions, start=1):
        fig.add_trace(direction_trace(points[points["dir"] == direction], direction), row=row, col=1)
        fig.update_yaxes(title_text="distance (km)", row=row, col=1)
    desi = points["desi"].dropna().iat[0] if points["desi"].notna().any() else route
    fig.update_xaxes(title_text=f"time ({LOCAL_TZ})", row=len(directions), col=1)
    fig.update_layout(
        title=f"Marey chart: line {desi} (route {route}), {day.isoformat()} {day.strftime('%a')}",
        template="plotly_white",
        height=380 * len(directions) + 120,
        hovermode="closest",
        showlegend=False,
    )
    if window:
        fig.update_xaxes(range=[dt.datetime.combine(day, window[0]), dt.datetime.combine(day, window[1])])
    return fig


def write_marey(
    source: Source, route: str, day: dt.date, output: Path, window: tuple[dt.time, dt.time] | None = None
) -> int:
    """Read a route's day and write its Marey chart as a self-contained HTML file.

    Args:
        source: The archive.
        route: Route id.
        day: Service day.
        output: HTML file to write.
        window: Local time range shown at first, or None for the whole day.

    Returns:
        Number of departures drawn (0 means nothing was written).
    """
    points = journey_points(source, route, day)
    if points.empty:
        suggestions = busiest_routes(source, day)
        logger.error("No VP data for route %s on %s. Busiest routes that day:\n%s", route, day, suggestions)
        return 0
    departures = len(points[JOURNEY].drop_duplicates())
    logger.info("Route %s on %s: %d departures, %d points", route, day, departures, len(points))
    output.parent.mkdir(parents=True, exist_ok=True)
    # The plotly.js bundle is embedded so the file opens without a network, e.g. on a presentation laptop.
    marey_figure(points, route, day, window).write_html(output, include_plotlyjs=True)
    logger.info("Wrote %s", output)
    return departures
