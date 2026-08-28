from __future__ import annotations

import pytest

from schoolio.sync.config import SyncConfig


class TestSyncConfigDefaults:
    def test_blackboard_url_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.blackboard_url == "https://youruniversity.blackboard.com/ultra/"

    def test_credentials_path_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.credentials_path == "credentials.json"

    def test_token_path_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.token_path == "token.json"

    def test_download_dir_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.download_dir == "synced_syllabi"

    def test_llm_base_url_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.llm_base_url == "http://localhost:11434/v1"

    def test_llm_api_key_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.llm_api_key == "ollama"

    def test_llm_model_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.llm_model == "granite4:350m"

    def test_google_calendar_id_default(self) -> None:
        cfg = SyncConfig()
        assert cfg.google_calendar_id == "primary"

    def test_scopes(self) -> None:
        cfg = SyncConfig()
        assert cfg.google_calendar_scopes == [
            "https://www.googleapis.com/auth/calendar",
            "https://www.googleapis.com/auth/tasks",
        ]

    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BLACKBOARD_URL", "https://myuni.blackboard.com")
        monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", "/custom/path/creds.json")
        monkeypatch.setenv("GOOGLE_TOKEN_PATH", "/custom/path/token.json")
        monkeypatch.setenv("SYNC_DOWNLOAD_DIR", "downloads")
        monkeypatch.setenv("LLM_BASE_URL", "http://custom-llm:11434")
        monkeypatch.setenv("LLM_API_KEY", "custom-key")
        monkeypatch.setenv("LLM_MODEL", "custom-model")
        monkeypatch.setenv("GOOGLE_CALENDAR_ID", "secondary")

        cfg = SyncConfig()
        assert cfg.blackboard_url == "https://myuni.blackboard.com"
        assert cfg.credentials_path == "/custom/path/creds.json"
        assert cfg.token_path == "/custom/path/token.json"
        assert cfg.download_dir == "downloads"
        assert cfg.llm_base_url == "http://custom-llm:11434"
        assert cfg.llm_api_key == "custom-key"
        assert cfg.llm_model == "custom-model"
        assert cfg.google_calendar_id == "secondary"

    def test_partial_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BLACKBOARD_URL", "https://override.blackboard.com")
        cfg = SyncConfig()
        assert cfg.blackboard_url == "https://override.blackboard.com"
        assert cfg.credentials_path == "credentials.json"
        assert cfg.token_path == "token.json"
