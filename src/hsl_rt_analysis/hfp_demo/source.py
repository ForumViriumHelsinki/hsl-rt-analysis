"""Where the archive is read from: a local (or mounted) directory, or the Azure Blob container.

Both sources hold the archive format v1 layout `<root>/dt=YYYY-MM-DD/part-*.parquet` and are read by DuckDB
directly, so filters and the column list are pushed down into the Parquet scan. Azure is read with DuckDB's
`azure` extension and a SAS connection string; the SAS token never leaves the DuckDB secret.
"""

import datetime as dt
import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import duckdb


logger = logging.getLogger(__name__)

DEFAULT_AZURE_PREFIX = "/hsl/hfp/"


class SourceError(Exception):
    """The source is misconfigured or lacks a requested day."""


@dataclass(frozen=True)
class Source:
    """An archive root that DuckDB can glob, with the connection that can read it."""

    con: duckdb.DuckDBPyConnection
    root: str
    label: str

    def day_glob(self, day: dt.date) -> str:
        """Return the glob of one day's data files (never `_manifest.json`, `_repeats` or hidden files).

        Args:
            day: The `dt` partition.

        Returns:
            Glob pattern for DuckDB.
        """
        return f"{self.root}/dt={day.isoformat()}/part-*.parquet"

    def has_day(self, day: dt.date) -> bool:
        """Tell whether the source holds data files for a day.

        Args:
            day: The `dt` partition.

        Returns:
            True if at least one part file exists.
        """
        row = self.con.execute("SELECT count(*) FROM glob(?)", [self.day_glob(day)]).fetchone()
        return bool(row and row[0])

    def files_for(self, service_days: list[dt.date]) -> list[str]:
        """Return the globs that hold the given service days.

        A service day (`oday`) runs past midnight, and `dt` is the UTC receive date, so a day's late
        departures sit in the next `dt`. That next partition is read too when the source has it.

        Args:
            service_days: Requested service days.

        Returns:
            Globs for DuckDB's read_parquet.

        Raises:
            SourceError: If a requested day is missing.
        """
        missing = [d for d in service_days if not self.has_day(d)]
        if missing:
            raise SourceError(f"{self.label} has no data for {', '.join(d.isoformat() for d in missing)}")
        partitions = sorted(set(service_days))
        tails = {d + dt.timedelta(days=1) for d in partitions} - set(partitions)
        partitions += [d for d in sorted(tails) if self.has_day(d)]
        logger.info("Reading %s: dt=%s", self.label, ", ".join(d.isoformat() for d in sorted(partitions)))
        return [self.day_glob(d) for d in sorted(partitions)]


def new_connection() -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection that works in UTC, so local-time conversions are explicit in SQL.

    Returns:
        The connection.
    """
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def local_source(data_dir: Path) -> Source:
    """Open a directory that holds the `dt=YYYY-MM-DD/` partitions (local copy or mounted storage box).

    Args:
        data_dir: For the storage box, `<mount>/2025_HSL_RT/hsl/hfp`.

    Returns:
        The source.

    Raises:
        SourceError: If the directory does not exist.
    """
    if not data_dir.is_dir():
        raise SourceError(f"Not a directory: {data_dir}")
    return Source(new_connection(), str(data_dir.resolve()), f"local {data_dir}")


def azure_source(sas_url: str, prefix: str = DEFAULT_AZURE_PREFIX) -> Source:
    """Open the archive in an Azure Blob container with a container SAS URL (read and list permissions).

    Args:
        sas_url: `https://<account>.blob.core.windows.net/<container>?<sas>`. It is never logged.
        prefix: Path of the archive inside the container, e.g. `/hsl/hfp/`.

    Returns:
        The source.

    Raises:
        SourceError: If the URL has no container or no SAS token.
    """
    parts = urlsplit(sas_url)
    container = parts.path.strip("/")
    if not parts.netloc or not container or not parts.query:
        raise SourceError("AZURE_BLOB_SAS_URL must be a container URL with a SAS token")
    con = new_connection()
    con.execute("INSTALL azure; LOAD azure")
    connection_string = f"BlobEndpoint=https://{parts.netloc};SharedAccessSignature={parts.query}"
    # CREATE SECRET takes no prepared parameters; quotes are escaped instead. DuckDB's error text could
    # echo the statement, so it is dropped to keep the token out of logs and tracebacks.
    try:
        con.execute(f"CREATE SECRET hfp_demo (TYPE azure, CONNECTION_STRING '{connection_string.replace("'", "''")}')")
    except duckdb.Error:
        raise SourceError("DuckDB refused the Azure SAS connection string (details hidden)") from None
    root = f"az://{container}/{prefix.strip('/')}"
    return Source(con, root, f"azure {parts.netloc}/{container}")
