import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    path = ROOT / "scripts" / "run_cross_service_reliability.py"
    spec = importlib.util.spec_from_file_location("cross_service_reliability", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_reliability_compose_defines_postgres_redis_and_healthchecks():
    text = (ROOT / "compose.reliability.yml").read_text(encoding="utf-8")
    assert "postgres:16-alpine" in text
    assert "redis:7-alpine" in text
    assert text.count("healthcheck:") == 2
    assert text.count("tmpfs:") == 2


def test_reliability_script_defaults_are_bounded():
    module = _load_script()
    args = module.parse_args([])
    assert args.concurrency == 8
    assert args.timeout == 30.0
    assert 1024 < args.api_port < 65536


def test_reliability_script_rejects_missing_service_configuration(monkeypatch):
    module = _load_script()
    for key in ["RECRUIT_RUNTIME_DATABASE_URL", "RECRUIT_REDIS_URL", "RECRUIT_WORKER_TOKEN"]:
        monkeypatch.delenv(key, raising=False)
    try:
        module.main([])
    except SystemExit as exc:
        assert "missing environment variables" in str(exc)
    else:
        raise AssertionError("missing configuration should stop before starting processes")
