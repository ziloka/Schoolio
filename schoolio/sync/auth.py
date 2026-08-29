from __future__ import annotations

import json
import logging
import os

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import Resource, build

from schoolio.sync.config import SyncConfig

logger = logging.getLogger("schoolio.sync.auth")


GOOGLE_SETUP_INSTRUCTIONS = """
=== Google Cloud Setup Required ===

You need a Google Cloud project with Calendar + Tasks APIs enabled.

1. Go to https://console.cloud.google.com/apis/credentials
2. Create a new project (or select an existing one)
3. Enable both:
   - Google Calendar API
   - Google Tasks API
4. Create OAuth 2.0 Desktop credentials:
   - Application type: Desktop App
   - Name: Schoolio Sync
5. Download the JSON file and save it as 'credentials.json'
   in this project's root directory.
6. Place credentials.json in: {}

Then re-run this script.
==================================
"""


def get_google_services(config: SyncConfig) -> tuple[Resource, Resource]:
    creds = _load_or_refresh_credentials(config)
    calendar_service = build("calendar", "v3", credentials=creds)
    tasks_service = build("tasks", "v1", credentials=creds)
    return calendar_service, tasks_service


def _load_or_refresh_credentials(config: SyncConfig) -> Credentials:
    creds: Credentials | None = None

    if os.path.exists(config.token_path):
        try:
            with open(config.token_path) as f:
                creds = Credentials.from_authorized_user_info(json.load(f), config.google_calendar_scopes)
        except Exception as e:
            logger.warning("Failed to load token.json: %s", e)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _save_token(config.token_path, creds)
        return creds

    if creds and creds.valid:
        return creds

    if not os.path.exists(config.credentials_path):
        abs_path = os.path.abspath(config.credentials_path)
        print(GOOGLE_SETUP_INSTRUCTIONS.format(abs_path))
        raise FileNotFoundError(
            f"credentials.json not found at {abs_path}. Follow the instructions above to create it."
        )

    flow = InstalledAppFlow.from_client_secrets_file(config.credentials_path, config.google_calendar_scopes)
    creds = flow.run_local_server(port=0)

    _save_token(config.token_path, creds)
    return creds


def _save_token(token_path: str, creds: Credentials) -> None:
    os.makedirs(os.path.dirname(token_path) or ".", exist_ok=True)
    with open(token_path, "w") as f:
        f.write(creds.to_json())
    logger.info("Credentials saved to %s", token_path)


def is_authenticated(config: SyncConfig) -> bool:
    if os.path.exists(config.token_path):
        try:
            with open(config.token_path) as f:
                creds = Credentials.from_authorized_user_info(json.load(f), config.google_calendar_scopes)
            return bool(creds.valid or (creds.expired and creds.refresh_token))
        except Exception:
            return False
    return False
