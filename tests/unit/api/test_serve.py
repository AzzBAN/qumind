import pytest

from qumind.api import serve
from tests.unit.api.conftest import make_settings


def test_main_disables_uvicorn_log_config_and_access_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(serve, "Settings", make_settings)
    monkeypatch.setattr(serve.uvicorn, "run", lambda *_a, **kw: captured.update(kw))

    serve.main()

    assert captured["log_config"] is None
    assert captured["access_log"] is False
    assert captured["factory"] is True
