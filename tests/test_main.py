from rag.config import Settings
from rag.main import main


def test_main_prints_app_name(capsys, monkeypatch) -> None:
    monkeypatch.delenv("APP_NAME", raising=False)
    main()
    assert capsys.readouterr().out == "Hello from rag\n"


def test_settings_from_env(monkeypatch) -> None:
    monkeypatch.setenv("APP_NAME", "custom")
    monkeypatch.setenv("DEBUG", "true")

    settings = Settings.from_env()

    assert settings.app_name == "custom"
    assert settings.debug is True
