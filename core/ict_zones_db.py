"""ICT Zone persistence — SQLite storage for FVG, IFVG, MSS, CRT, and consolidation zones.

All tables are in the same database file (default: data/ict_zones.db).
Each strategy creates its own table. The DB is created lazily on first use.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "data/ict_zones.db"


class ICTZonesDB:
    """SQLite storage for all ICT zone types.

    Create one instance per strategy. Each instance manages one table.
    WAL journal mode is enabled for concurrent read access from the dashboard.

    Args:
        db_path: Path to SQLite file. Parent directories are created
            automatically. Defaults to ``data/ict_zones.db``.
        table_name: Which table this instance manages. Must be a key in
            :attr:`SCHEMAS`. Defaults to ``"fvg_zones"``.

    Raises:
        ValueError: If ``table_name`` is not a recognised schema key.

    Example::

        db = ICTZonesDB(db_path="data/ict_zones.db", table_name="fvg_zones")
        row_id = db.insert({"symbol": "ES", "direction": "BULLISH", ...})
        db.update_status(row_id, "MITIGATED", mitigated_time="2026-03-18T10:30:00")
        if db.exists(symbol="ES", status="ACTIVE"):
            print("Active FVG found")
        db.close()
    """

    SCHEMAS: dict[str, str] = {
        "fvg_zones": """
            CREATE TABLE IF NOT EXISTS fvg_zones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT DEFAULT '5m',
                direction TEXT NOT NULL,
                top_price REAL NOT NULL,
                bottom_price REAL NOT NULL,
                creation_time TEXT NOT NULL,
                creation_bar INTEGER NOT NULL,
                status TEXT DEFAULT 'ACTIVE',
                mitigated_time TEXT,
                volume_ratio REAL
            )""",
        "ifvg_zones": """
            CREATE TABLE IF NOT EXISTS ifvg_zones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                top_price REAL NOT NULL,
                bottom_price REAL NOT NULL,
                mitigation_time TEXT NOT NULL,
                mitigation_bar INTEGER NOT NULL,
                original_direction TEXT NOT NULL,
                status TEXT DEFAULT 'ACTIVE',
                signal_count INTEGER DEFAULT 0
            )""",
        "swing_points": """
            CREATE TABLE IF NOT EXISTS swing_points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                type TEXT NOT NULL,
                price REAL NOT NULL,
                timestamp TEXT NOT NULL,
                bar_index INTEGER NOT NULL
            )""",
        "structure_shifts": """
            CREATE TABLE IF NOT EXISTS structure_shifts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                break_price REAL NOT NULL,
                break_time TEXT NOT NULL,
                retest_price REAL,
                retest_time TEXT,
                signal_generated INTEGER DEFAULT 0
            )""",
        "crt_patterns": """
            CREATE TABLE IF NOT EXISTS crt_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                candle1_time TEXT NOT NULL,
                candle1_high REAL NOT NULL,
                candle1_low REAL NOT NULL,
                candle2_time TEXT NOT NULL,
                candle2_sweep_direction TEXT NOT NULL,
                candle2_sweep_price REAL NOT NULL,
                candle3_time TEXT NOT NULL,
                candle3_break_direction TEXT NOT NULL,
                pattern_type TEXT NOT NULL,
                entry_price REAL,
                stop_price REAL,
                target1 REAL,
                target2 REAL,
                status TEXT DEFAULT 'DETECTED'
            )""",
        "consolidation_zones": """
            CREATE TABLE IF NOT EXISTS consolidation_zones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                range_high REAL NOT NULL,
                range_low REAL NOT NULL,
                start_time TEXT,
                end_time TEXT NOT NULL,
                bar_count INTEGER NOT NULL,
                equal_highs_count INTEGER DEFAULT 0,
                equal_lows_count INTEGER DEFAULT 0,
                breakout_direction TEXT,
                breakout_type TEXT,
                breakout_time TEXT
            )""",
    }

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        table_name: str = "fvg_zones",
    ) -> None:
        if table_name not in self.SCHEMAS:
            raise ValueError(
                f"Unknown table_name '{table_name}'. "
                f"Valid options: {list(self.SCHEMAS)}"
            )
        self.db_path = Path(db_path)
        self.table_name = table_name
        self._conn: sqlite3.Connection | None = None
        self._initialize()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        """Create the DB file and the managed table if they do not exist.

        Called automatically from ``__init__``. Also enables WAL mode for
        safe concurrent access and sets synchronous=NORMAL for performance.
        """
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._get_conn()
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(self.SCHEMAS[self.table_name])
            conn.commit()
            logger.debug(
                "ICTZonesDB initialised: table=%s db=%s",
                self.table_name, self.db_path,
            )
        except Exception:
            logger.exception(
                "ICTZonesDB failed to initialise table '%s' at '%s'.",
                self.table_name, self.db_path,
            )

    def _get_conn(self) -> sqlite3.Connection:
        """Return the cached connection, opening a new one if necessary.

        Returns:
            An open sqlite3 Connection with row_factory set.
        """
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert(self, row: dict[str, Any]) -> int:
        """Insert a row into the managed table.

        The ``row`` dict keys must match column names in the table schema.
        Unknown keys are silently ignored; missing columns use their
        schema-defined defaults.

        Args:
            row: Dictionary of column-name → value pairs to insert.

        Returns:
            The ``rowid`` (integer primary key) of the newly inserted row.
            Returns -1 if the insert fails.
        """
        try:
            conn = self._get_conn()
            columns = list(row.keys())
            placeholders = ", ".join("?" * len(columns))
            col_str = ", ".join(columns)
            values = [row[c] for c in columns]
            cur = conn.execute(
                f"INSERT INTO {self.table_name} ({col_str}) VALUES ({placeholders})",
                values,
            )
            conn.commit()
            row_id: int = cur.lastrowid or -1
            return row_id
        except Exception:
            logger.exception(
                "ICTZonesDB.insert failed on table '%s'.", self.table_name
            )
            return -1

    def update_status(self, row_id: int, status: str, **kwargs: Any) -> None:
        """Update the ``status`` column (when it exists) and any additional fields.

        Not all tables have a ``status`` column (e.g. ``consolidation_zones``
        omits it). When the column is absent it is silently dropped from the
        update; only ``**kwargs`` fields are written. If neither ``status`` nor
        any kwargs column exist in the table the call is a no-op.

        Args:
            row_id: Primary key of the row to update.
            status: New status value (e.g. ``"MITIGATED"``, ``"TRIGGERED"``).
                Silently ignored if the table has no ``status`` column.
            **kwargs: Additional column-name → value pairs to update in the
                same SQL statement. For example:
                ``update_status(3, "MITIGATED", mitigated_time="2026-03-18T10:30:00")``

        Returns:
            None. Errors are logged but not re-raised.
        """
        try:
            conn = self._get_conn()
            # Discover actual columns for this table to avoid OperationalError
            # on tables that lack a 'status' column.
            existing_cols: set[str] = {
                row[1]
                for row in conn.execute(
                    f"PRAGMA table_info({self.table_name})"
                ).fetchall()
            }

            candidates: dict[str, Any] = {"status": status, **kwargs}
            updates = {col: val for col, val in candidates.items() if col in existing_cols}

            if not updates:
                logger.debug(
                    "update_status: no valid columns to update for row_id=%d on table '%s'.",
                    row_id, self.table_name,
                )
                return

            set_clause = ", ".join(f"{col} = ?" for col in updates)
            values = list(updates.values()) + [row_id]
            conn.execute(
                f"UPDATE {self.table_name} SET {set_clause} WHERE id = ?",
                values,
            )
            conn.commit()
        except Exception:
            logger.exception(
                "ICTZonesDB.update_status failed for row_id=%d on table '%s'.",
                row_id, self.table_name,
            )

    def exists(self, **where: Any) -> bool:
        """Check whether at least one row matches all given conditions.

        All conditions are combined with AND. Values must be exact matches
        (uses ``=`` operator, not LIKE or BETWEEN).

        Args:
            **where: Column-name → value pairs to match.
                Example: ``exists(symbol="ES", status="ACTIVE")``

        Returns:
            ``True`` if at least one matching row exists, ``False`` otherwise.
            Returns ``False`` on database errors (logged).
        """
        if not where:
            return False
        try:
            conditions = " AND ".join(f"{col} = ?" for col in where)
            values = list(where.values())
            conn = self._get_conn()
            row = conn.execute(
                f"SELECT 1 FROM {self.table_name} WHERE {conditions} LIMIT 1",
                values,
            ).fetchone()
            return row is not None
        except Exception:
            logger.exception(
                "ICTZonesDB.exists failed on table '%s'.", self.table_name
            )
            return False

    def fetch(
        self,
        limit: int = 100,
        order_by: str = "id DESC",
        **where: Any,
    ) -> list[dict[str, Any]]:
        """Fetch rows from the managed table.

        Args:
            limit: Maximum number of rows to return. Default 100.
            order_by: SQL ORDER BY clause (column + direction). Default
                ``"id DESC"`` (newest first).
            **where: Optional column-name → value equality filters. When
                no ``where`` kwargs are supplied all rows are returned
                (subject to ``limit``).

        Returns:
            List of row dictionaries. Empty list on error.
        """
        try:
            conn = self._get_conn()
            if where:
                conditions = " AND ".join(f"{col} = ?" for col in where)
                values = list(where.values()) + [limit]
                rows = conn.execute(
                    f"SELECT * FROM {self.table_name} "
                    f"WHERE {conditions} ORDER BY {order_by} LIMIT ?",
                    values,
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT * FROM {self.table_name} ORDER BY {order_by} LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            logger.exception(
                "ICTZonesDB.fetch failed on table '%s'.", self.table_name
            )
            return []

    def close(self) -> None:
        """Close the database connection.

        Safe to call even if the connection was never opened or has already
        been closed. After calling this method the instance should no longer
        be used.
        """
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                logger.exception("ICTZonesDB.close encountered an error.")
            finally:
                self._conn = None
