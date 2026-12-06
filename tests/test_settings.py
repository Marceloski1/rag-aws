import os
from pathlib import Path
from unittest import mock

from rag.core.settings import Settings, _load_env_file


def test_explicit_env_isolated(tmp_path):
    # Crear un archivo .env.development en el cwd ficticio
    fake_env_file = tmp_path / ".env.development"
    fake_env_file.write_text("EMBEDDING_PROVIDER=openai_compat\nCHUNK_SIZE=999\n", encoding="utf-8")

    with mock.patch("os.getcwd", return_value=str(tmp_path)):
        settings = Settings.from_env({"EMBEDDING_PROVIDER": "cloudflare", "CHUNK_SIZE": "500"})
        # Debe usar el env pasado, no el archivo
        assert settings.embedding_provider == "cloudflare"
        assert settings.chunk_size == 500


def test_load_env_file_parser(tmp_path):
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        """
        # Comentario de prueba
        VAR_ONE=hello
        VAR_TWO="quoted string"
        VAR_THREE='single quoted'
        VAR_EMPTY=
        INVALID_LINE_WITHOUT_EQUALS
        # Fin de archivo
        """,
        encoding="utf-8",
    )
    loaded = _load_env_file(env_file)
    assert loaded["VAR_ONE"] == "hello"
    assert loaded["VAR_TWO"] == "quoted string"
    assert loaded["VAR_THREE"] == "single quoted"
    assert loaded["VAR_EMPTY"] == ""
    assert "INVALID_LINE_WITHOUT_EQUALS" not in loaded


def test_from_env_loads_file_and_os_environ_overrides(tmp_path, monkeypatch):
    test_env_file = tmp_path / ".env.development"
    test_env_file.write_text(
        "EMBEDDING_PROVIDER=openai_compat\nTOP_K=10\nPG_PORT=5432\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("TOP_K", "25")  # os.environ sobrescribe el archivo

    settings = Settings.from_env()
    assert settings.embedding_provider == "openai_compat"
    assert settings.top_k == 25
    assert settings.get("PG_PORT") == "5432"


def test_from_env_loads_specific_app_env(tmp_path, monkeypatch):
    prod_env_file = tmp_path / ".env.production"
    prod_env_file.write_text(
        "APP_ENV=production\nEMBEDDING_PROVIDER=cloudflare\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_ENV", "production")

    settings = Settings.from_env()
    assert settings.app_env == "production"
    assert settings.embedding_provider == "cloudflare"


def test_production_never_falls_back_to_development_credentials(tmp_path, monkeypatch):
    (tmp_path / ".env.development").write_text("PG_PASSWORD=local-password\nEMBEDDING_PROVIDER=openai_compat\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("PG_PASSWORD", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    settings = Settings.from_env()
    assert settings.get("PG_PASSWORD") is None
    assert settings.embedding_provider == "cloudflare"
