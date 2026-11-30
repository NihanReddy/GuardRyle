import sqlite3

from guardrail_middleware.operational_store import OperationalStore


def test_file_database_uses_wal_and_normal_synchronous(tmp_path):
    database_path = tmp_path / "runtime.sqlite3"
    store = OperationalStore(database_path)

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    connection = store._connect()
    try:
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 1
    finally:
        connection.close()


def test_in_memory_database_uses_normal_synchronous():
    store = OperationalStore(":memory:")

    connection = store._connect()
    assert connection.execute("PRAGMA synchronous").fetchone()[0] == 1
