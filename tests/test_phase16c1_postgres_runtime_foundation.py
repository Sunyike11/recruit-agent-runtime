import pytest

from src.api import dependencies
from src.runtime.postgres_store import PostgreSQLRuntimeStore
from src.runtime.protocols import RuntimeStore
from src.runtime.sqlite_store import SQLiteRuntimeStore


def test_sqlite_store_satisfies_runtime_store_protocol(tmp_path):
    store = SQLiteRuntimeStore(tmp_path / "runtime.sqlite3")
    assert isinstance(store, RuntimeStore)


def test_postgres_store_rejects_non_postgres_url():
    with pytest.raises(ValueError, match="PostgreSQL database URL"):
        PostgreSQLRuntimeStore("sqlite:///runtime.sqlite3", initialize=False)


def test_runtime_store_factory_preserves_sqlite_default(tmp_path):
    store = dependencies.build_runtime_store(str(tmp_path / "runtime.sqlite3"))
    assert isinstance(store, SQLiteRuntimeStore)


def test_runtime_store_factory_routes_database_url_to_postgres(monkeypatch):
    captured = {}

    class FakePostgresStore:
        def __init__(self, database_url):
            captured["database_url"] = database_url

    monkeypatch.setattr(dependencies, "PostgreSQLRuntimeStore", FakePostgresStore)
    store = dependencies.build_runtime_store(database_url="postgresql://db/recruit")

    assert isinstance(store, FakePostgresStore)
    assert captured == {"database_url": "postgresql://db/recruit"}
