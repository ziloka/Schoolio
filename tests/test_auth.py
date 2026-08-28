from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest
from google.oauth2.credentials import Credentials

from schoolio.sync.auth import (
    _load_or_refresh_credentials,
    _save_token,
    get_google_services,
    is_authenticated,
)


class FakeCredentials:
    def __init__(self, valid: bool = True, expired: bool = False, refresh_token: str = "rtok") -> None:
        self.valid = valid
        self.expired = expired
        self.refresh_token = refresh_token
        self._saved = None

    def to_json(self) -> str:
        return json.dumps({"token": "fake", "valid": self.valid})

    def refresh(self, request):
        self.expired = False
        self.valid = True


class MockRequest:
    pass


def test_is_authenticated_no_token(tmp_path: pathlib.Path) -> None:
    config = type("cfg", (), {"token_path": str(tmp_path / "nonexistent.json"), "google_calendar_scopes": []})
    assert is_authenticated(config) is False


def test_is_authenticated_valid_token(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_data = {
        "token": "abc",
        "refresh_token": "rtok",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": [],
    }
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps(token_data))

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_info", lambda info, scopes: Credentials(**info)
    )

    assert is_authenticated(config) is True


def test_is_authenticated_expired_with_refresh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_data = {
        "token": "abc",
        "refresh_token": "rtok",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": [],
    }
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps(token_data))

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_info",
        lambda info, scopes: Credentials(**info, expiry="2000-01-01T00:00:00Z"),
    )

    assert is_authenticated(config) is True


def test_is_authenticated_corrupt_token(tmp_path: pathlib.Path) -> None:
    token_path = tmp_path / "token.json"
    token_path.write_text("not valid json")

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    assert is_authenticated(config) is False


def test_load_or_refresh_valid_token(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_data = {
        "token": "abc",
        "refresh_token": "rtok",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": [],
    }
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps(token_data))

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_info", lambda info, scopes: Credentials(**info)
    )

    result = _load_or_refresh_credentials(config)
    assert result.valid is True


def test_load_or_refresh_expired_token_refreshes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_data = {
        "token": "abc",
        "refresh_token": "rtok",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": [],
    }
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps(token_data))

    class RefreshableCreds(Credentials):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._refresh_called = False

        def refresh(self, request: Any) -> None:
            self._refresh_called = True
            self.expiry = None

    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_info",
        lambda info, scopes: RefreshableCreds(**info, expiry="2000-01-01T00:00:00Z"),
    )
    monkeypatch.setattr("google.auth.transport.requests.Request", MockRequest)

    def _save_token(path, creds):
        return None

    monkeypatch.setattr("schoolio.sync.auth._save_token", _save_token)

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    result = _load_or_refresh_credentials(config)
    assert result.valid is True


def test_load_or_refresh_no_token_no_credentials(tmp_path: pathlib.Path) -> None:
    config = type(
        "cfg",
        (),
        {
            "token_path": str(tmp_path / "nope.json"),
            "credentials_path": str(tmp_path / "nope_creds.json"),
            "google_calendar_scopes": [],
        },
    )
    with pytest.raises(FileNotFoundError, match="credentials.json not found"):
        _load_or_refresh_credentials(config)


def test_load_or_refresh_full_oauth_flow(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    creds_path = tmp_path / "creds.json"
    creds_path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "x",
                    "client_secret": "y",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }
        )
    )
    token_path = tmp_path / "token.json"

    config = type(
        "cfg",
        (),
        {
            "token_path": str(token_path),
            "credentials_path": str(creds_path),
            "google_calendar_scopes": ["https://www.googleapis.com/auth/calendar"],
        },
    )

    fake_flow = type("Flow", (), {"run_local_server": lambda self, port=0: FakeCredentials(valid=True)})()
    monkeypatch.setattr(
        "google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file", lambda path, scopes: fake_flow
    )

    result = _load_or_refresh_credentials(config)
    assert result.valid is True


def test_get_google_services(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_data = {
        "token": "abc",
        "refresh_token": "rtok",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": [],
    }
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps(token_data))

    config = type("cfg", (), {"token_path": str(token_path), "google_calendar_scopes": []})
    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_info", lambda info, scopes: Credentials(**info)
    )

    fake_calendar = object()
    fake_tasks = object()
    monkeypatch.setattr(
        "googleapiclient.discovery.build",
        lambda name, version, credentials: fake_calendar if name == "calendar" else fake_tasks,
    )

    cal, tasks = get_google_services(config)
    assert cal is fake_calendar
    assert tasks is fake_tasks


def test_save_token_creates_directory(tmp_path: pathlib.Path) -> None:
    nested = tmp_path / "subdir" / "nested"
    token_path = nested / "token.json"
    creds = FakeCredentials(valid=True)
    _save_token(str(token_path), creds)
    assert token_path.exists()
    data = json.loads(token_path.read_text())
    assert data["valid"] is True
