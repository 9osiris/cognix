"""tests for the sqlite persistence backend (issue #2)."""
import json
import os
import sqlite3

import pytest

from cognix import CognitiveRuntime
from cognix.cli import main as cli_main
from cognix.persistence import (
    SAVE_VERSION,
    SqliteStateStore,
    StateError,
    is_sqlite_path,
    load_state,
    save_state,
)


def test_sqlite_suffix_detection():
    assert is_sqlite_path("state.db")
    assert is_sqlite_path("state.sqlite")
    assert is_sqlite_path("state.SQLITE3")
    assert not is_sqlite_path("state.json")
    assert not is_sqlite_path("state")


def test_save_load_roundtrip_via_db_path(tmp_path):
    path = str(tmp_path / "deep" / "state.db")
    save_state({"memory": {"working": [1, 2]}, "turn": 7}, path)
    assert os.path.isfile(path)
    assert load_state(path) == {"memory": {"working": [1, 2]}, "turn": 7}


def test_every_save_is_a_snapshot(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    first = store.save("default", {"n": 1})
    second = store.save("default", {"n": 2})
    assert second > first
    # load reads the newest, the older snapshot is still there to roll back to
    assert store.load("default") == {"n": 2}
    assert store.load_snapshot(first) == {"n": 1}
    assert [row["id"] for row in store.list_snapshots()] == [second, first]


def test_named_saves_are_isolated(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    store.save("alpha", {"who": "alpha"})
    store.save("beta", {"who": "beta"})
    store.save("alpha", {"who": "alpha2"})
    assert store.load("alpha") == {"who": "alpha2"}
    assert store.load("beta") == {"who": "beta"}
    names = [name for name, _ in store.list_saves()]
    assert names == ["alpha", "beta"]
    assert store.latest() == "alpha"
    assert len(store.list_snapshots(name="alpha")) == 2


def test_snapshot_metadata_shape(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    snap = store.save("default", {"a": 1})
    rows = store.list_snapshots()
    assert len(rows) == 1
    assert rows[0]["id"] == snap
    assert rows[0]["name"] == "default"
    assert rows[0]["version"] == SAVE_VERSION
    assert rows[0]["created_at"] > 0
    assert rows[0]["bytes"] > 0


def test_delete_and_delete_snapshot(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    keep = store.save("gone", {"n": 1})
    store.save("gone", {"n": 2})
    store.save("stays", {"n": 3})
    assert store.delete_snapshot(keep) is True
    assert store.delete_snapshot(keep) is False
    assert store.delete("gone") is True
    assert store.delete("gone") is False
    assert store.load("stays") == {"n": 3}
    with pytest.raises(StateError, match="no save"):
        store.load("gone")


def test_prune_keeps_newest(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    for n in range(6):
        store.save("default", {"n": n})
    assert store.prune("default", keep=2) == 4
    assert [row["id"] for row in store.list_snapshots()] == [6, 5]
    assert store.load("default") == {"n": 5}
    assert store.prune("default", keep=2) == 0
    with pytest.raises(StateError, match="keep"):
        store.prune("default", keep=0)


def test_missing_db_load_does_not_create_file(tmp_path):
    path = str(tmp_path / "nope.db")
    with pytest.raises(StateError, match="not found"):
        load_state(path)
    assert not os.path.exists(path)
    store = SqliteStateStore(path)
    assert store.list_saves() == []
    assert store.latest() is None
    assert store.delete("default") is False
    assert not os.path.exists(path)


def test_corrupt_db_errors_cleanly(tmp_path):
    path = str(tmp_path / "bad.db")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("this is not sqlite at all, just some text padding....")
    with pytest.raises(StateError, match="corrupt"):
        load_state(path)


def test_db_without_snapshots_table_is_corrupt(tmp_path):
    path = str(tmp_path / "other.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE unrelated (x INTEGER)")
    conn.commit()
    conn.close()
    with pytest.raises(StateError, match="corrupt"):
        load_state(path)


def test_newer_version_row_rejected(tmp_path):
    path = str(tmp_path / "s.db")
    store = SqliteStateStore(path)
    store.save("default", {"ok": True})
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO snapshots (name, version, created_at, state) "
        "VALUES (?, ?, ?, ?)",
        ("default", SAVE_VERSION + 5, 0.0,
         json.dumps({"version": SAVE_VERSION + 5, "state": {}})))
    conn.commit()
    conn.close()
    with pytest.raises(StateError, match="newer"):
        store.load("default")


def test_bad_inputs_rejected(tmp_path):
    store = SqliteStateStore(str(tmp_path / "s.db"))
    with pytest.raises(StateError, match="must be a dict"):
        store.save("default", [1, 2])
    with pytest.raises(StateError, match="bad save name"):
        store.save("../evil", {})
    with pytest.raises(StateError, match="serializable"):
        store.save("default", {"fn": object()})
    with pytest.raises(StateError, match="no snapshot"):
        store.load_snapshot(9999)


def test_runtime_roundtrip_through_db(tmp_path):
    db = str(tmp_path / "mind.db")
    rt = CognitiveRuntime(workspace_dir=str(tmp_path / "work"))
    rt.observe("the deployment server is called mercury-04")
    rt.cycles = 3
    assert rt.save(db) == db
    rt.cycles = 4
    rt.save(db)
    loaded = CognitiveRuntime.load(db, workspace_dir=str(tmp_path / "work2"))
    assert loaded.cycles == 4
    # the pre-bump snapshot is still in there
    store = SqliteStateStore(db)
    older = store.load_snapshot(store.list_snapshots()[-1]["id"])
    assert older["cycles"] == 3


def test_cli_saves_lists_and_prunes(tmp_path, capsys):
    db = str(tmp_path / "s.db")
    save_state({"n": 1}, db)
    save_state({"n": 2}, db)
    assert cli_main(["saves", db]) == 0
    out = capsys.readouterr().out
    assert "#2 default" in out and "#1 default" in out
    assert cli_main(["saves", db, "--prune", "1"]) == 0
    out = capsys.readouterr().out
    assert "pruned 1" in out
    assert "#1" not in out
    assert cli_main(["saves", str(tmp_path / "s.json")]) == 1


def test_json_backend_unchanged_next_to_db(tmp_path):
    json_path = str(tmp_path / "s.json")
    db_path = str(tmp_path / "s.db")
    save_state({"backend": "json"}, json_path)
    save_state({"backend": "sqlite"}, db_path)
    assert load_state(json_path) == {"backend": "json"}
    assert load_state(db_path) == {"backend": "sqlite"}
