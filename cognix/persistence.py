"""versioned state persistence: atomic json saves, a sqlite backend, save stores."""
import json
import os
import sqlite3
import tempfile
import time
from typing import Dict, List, Optional, Tuple

SAVE_VERSION = 1

# paths ending in one of these go to the sqlite backend, everything else is json
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
DEFAULT_SAVE_NAME = "default"


class StateError(Exception):
    """raised for corrupt, missing, or unsupported-version save files."""


def is_sqlite_path(path: str) -> bool:
    return isinstance(path, str) and path.lower().endswith(SQLITE_SUFFIXES)


def _migrate_0_to_1(payload: dict) -> dict:
    # version 0 saves were a bare state dict with no envelope
    return {"version": 1, "state": payload}


# version -> function upgrading that version's payload by one step
MIGRATIONS = {0: _migrate_0_to_1}


def _check_state(state) -> None:
    if not isinstance(state, dict):
        raise StateError("state must be a dict")


def _check_name(name) -> None:
    if not isinstance(name, str) or not name:
        raise StateError("save name must be a non-empty string")
    if "/" in name or "\\" in name or name.startswith("."):
        raise StateError("bad save name: {!r}".format(name))


def _unwrap(data, source: str) -> dict:
    # shared envelope check for json files and sqlite rows
    if not isinstance(data, dict):
        raise StateError(
            "save file is corrupt: {!r} (top level is not an object)".format(source))
    version = data.get("version", 0)
    if not isinstance(version, int) or version < 0:
        raise StateError("save file has bad version: {!r}".format(version))
    if version > SAVE_VERSION:
        raise StateError(
            "save version {} is newer than supported version {}".format(
                version, SAVE_VERSION))
    while version < SAVE_VERSION:
        migrate = MIGRATIONS.get(version)
        if migrate is None:
            raise StateError(
                "no migration available from save version {}".format(version))
        data = migrate(data)
        version = data.get("version", version + 1)
    state = data.get("state")
    if not isinstance(state, dict):
        raise StateError(
            "save file is corrupt: {!r} (state is not an object)".format(source))
    return state


def save_state(state: dict, path: str) -> str:
    """write state to path; .db/.sqlite paths use sqlite, the rest atomic json."""
    _check_state(state)
    if is_sqlite_path(path):
        SqliteStateStore(path).save(DEFAULT_SAVE_NAME, state)
        return path
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    payload = {"version": SAVE_VERSION, "state": state}
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".cognix_save_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return path


def load_state(path: str) -> dict:
    """read a save, verify version, run migrations, return the state dict."""
    if is_sqlite_path(path):
        if not os.path.isfile(path):
            raise StateError("save file not found: {!r}".format(path))
        return SqliteStateStore(path).load(DEFAULT_SAVE_NAME)
    if not os.path.isfile(path):
        raise StateError("save file not found: {!r}".format(path))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise StateError("save file is corrupt: {!r} ({})".format(path, exc))
    return _unwrap(data, path)


class StateStore:
    """named json saves inside one directory."""

    def __init__(self, directory: str):
        self.directory = os.path.abspath(directory)

    def _path(self, name: str) -> str:
        _check_name(name)
        return os.path.join(self.directory, name + ".json")

    def save(self, name: str, state: dict) -> str:
        return save_state(state, self._path(name))

    def load(self, name: str) -> dict:
        path = self._path(name)
        if not os.path.isfile(path):
            raise StateError("no save named {!r}".format(name))
        return load_state(path)

    def list_saves(self) -> List[Tuple[str, float]]:
        # (name, mtime) pairs, newest first
        if not os.path.isdir(self.directory):
            return []
        saves = []
        for entry in os.listdir(self.directory):
            if not entry.endswith(".json") or entry.startswith("."):
                continue
            full = os.path.join(self.directory, entry)
            if os.path.isfile(full):
                saves.append((entry[:-5], os.path.getmtime(full)))
        saves.sort(key=lambda item: item[1], reverse=True)
        return saves

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if not os.path.isfile(path):
            return False
        os.remove(path)
        return True

    def latest(self) -> Optional[str]:
        saves = self.list_saves()
        return saves[0][0] if saves else None


class SqliteStateStore:
    """named saves in one sqlite file, every save kept as a snapshot.

    json saves overwrite, so a bad save eats the good one. here each save
    appends a row instead: load() reads the newest snapshot for a name,
    load_snapshot() rolls back to an older one, prune() trims history.
    writes are single transactions, so a crash mid-save leaves the last
    good snapshot intact.
    """

    def __init__(self, path: str):
        self.path = os.path.abspath(path)

    def _connect(self, create: bool = False) -> Optional[sqlite3.Connection]:
        # reads on a missing file return None instead of creating an empty db
        if not create and not os.path.isfile(self.path):
            return None
        if create:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        try:
            conn = sqlite3.connect(self.path, timeout=5.0)
            if not create:
                found = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'snapshots'").fetchone()
                if not found:
                    conn.close()
                    raise StateError(
                        "save file is corrupt: {!r} (no snapshots table)".format(
                            self.path))
                return conn
            conn.execute(
                "CREATE TABLE IF NOT EXISTS snapshots ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL, "
                "version INTEGER NOT NULL, "
                "created_at REAL NOT NULL, "
                "state TEXT NOT NULL)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS snapshots_name_id "
                "ON snapshots (name, id)")
            conn.commit()
        except sqlite3.Error as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        return conn

    def _rows(self, query: str, params=()) -> list:
        conn = self._connect()
        if conn is None:
            return []
        try:
            return conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        finally:
            conn.close()

    def save(self, name: str, state: dict) -> int:
        """append a snapshot for name; returns the snapshot id."""
        _check_name(name)
        _check_state(state)
        try:
            blob = json.dumps({"version": SAVE_VERSION, "state": state})
        except (TypeError, ValueError) as exc:
            raise StateError("state is not json serializable: {}".format(exc))
        conn = self._connect(create=True)
        try:
            with conn:
                cursor = conn.execute(
                    "INSERT INTO snapshots (name, version, created_at, state) "
                    "VALUES (?, ?, ?, ?)",
                    (name, SAVE_VERSION, time.time(), blob))
            return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise StateError("could not save to {!r} ({})".format(self.path, exc))
        finally:
            conn.close()

    def _decode(self, blob: str) -> dict:
        try:
            data = json.loads(blob)
        except (json.JSONDecodeError, TypeError) as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        return _unwrap(data, self.path)

    def load(self, name: str = DEFAULT_SAVE_NAME) -> dict:
        """newest snapshot stored under name."""
        _check_name(name)
        rows = self._rows(
            "SELECT state FROM snapshots WHERE name = ? "
            "ORDER BY id DESC LIMIT 1", (name,))
        if not rows:
            raise StateError("no save named {!r}".format(name))
        return self._decode(rows[0][0])

    def load_snapshot(self, snapshot_id: int) -> dict:
        """one exact snapshot by id, for rolling back a bad save."""
        rows = self._rows(
            "SELECT state FROM snapshots WHERE id = ?", (snapshot_id,))
        if not rows:
            raise StateError("no snapshot with id {!r}".format(snapshot_id))
        return self._decode(rows[0][0])

    def list_saves(self) -> List[Tuple[str, float]]:
        # (name, newest snapshot time) pairs, newest first, like StateStore
        rows = self._rows(
            "SELECT name, MAX(created_at) FROM snapshots "
            "GROUP BY name ORDER BY MAX(id) DESC")
        return [(name, created) for name, created in rows]

    def list_snapshots(self, name: Optional[str] = None,
                       limit: int = 20) -> List[Dict]:
        """snapshot metadata, newest first; state itself is not included."""
        if name is not None:
            _check_name(name)
            rows = self._rows(
                "SELECT id, name, version, created_at, LENGTH(state) "
                "FROM snapshots WHERE name = ? ORDER BY id DESC LIMIT ?",
                (name, limit))
        else:
            rows = self._rows(
                "SELECT id, name, version, created_at, LENGTH(state) "
                "FROM snapshots ORDER BY id DESC LIMIT ?", (limit,))
        return [{"id": row[0], "name": row[1], "version": row[2],
                 "created_at": row[3], "bytes": row[4]} for row in rows]

    def delete(self, name: str) -> bool:
        """drop every snapshot under name; True if any existed."""
        _check_name(name)
        conn = self._connect()
        if conn is None:
            return False
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM snapshots WHERE name = ?", (name,))
            return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        finally:
            conn.close()

    def delete_snapshot(self, snapshot_id: int) -> bool:
        conn = self._connect()
        if conn is None:
            return False
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM snapshots WHERE id = ?", (snapshot_id,))
            return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        finally:
            conn.close()

    def prune(self, name: str, keep: int = 5) -> int:
        """keep only the newest `keep` snapshots for name; returns removed."""
        _check_name(name)
        if not isinstance(keep, int) or keep < 1:
            raise StateError("keep must be a positive int")
        conn = self._connect()
        if conn is None:
            return 0
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM snapshots WHERE name = ? AND id NOT IN "
                    "(SELECT id FROM snapshots WHERE name = ? "
                    "ORDER BY id DESC LIMIT ?)", (name, name, keep))
            return cursor.rowcount
        except sqlite3.Error as exc:
            raise StateError(
                "save file is corrupt: {!r} ({})".format(self.path, exc))
        finally:
            conn.close()

    def latest(self) -> Optional[str]:
        saves = self.list_saves()
        return saves[0][0] if saves else None
