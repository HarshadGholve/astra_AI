"""Settings — env override behavior."""

from __future__ import annotations

import pytest

from astra.config.settings import Settings


def test_defaults_load() -> None:
    s = Settings()
    assert s.host == "127.0.0.1"
    assert s.port == 8765
    assert s.persona_name == "Astra"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASTRA_PORT", "9001")
    monkeypatch.setenv("ASTRA_PERSONA_NAME", "Ada")
    s = Settings()
    assert s.port == 9001
    assert s.persona_name == "Ada"


def test_invalid_log_level_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASTRA_LOG_LEVEL", "yelling")
    with pytest.raises(Exception):  # noqa: B017 — pydantic ValidationError subclass
        Settings()
