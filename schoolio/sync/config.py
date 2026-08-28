import os
import sys
from dataclasses import dataclass, field


@dataclass
class SyncConfig:
    blackboard_url: str = field(
        default_factory=lambda: os.environ.get(
            "BLACKBOARD_URL"
        )
    )
    credentials_path: str = field(
        default_factory=lambda: os.environ.get(
            "GOOGLE_CREDENTIALS_PATH", "credentials.json"
        )
    )
    token_path: str = field(
        default_factory=lambda: os.environ.get(
            "GOOGLE_TOKEN_PATH", "token.json"
        )
    )
    download_dir: str = field(
        default_factory=lambda: os.environ.get(
            "SYNC_DOWNLOAD_DIR", "synced_syllabi"
        )
    )

    llm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_BASE_URL", "https://openrouter.ai/api/v1"
        )
    )
    llm_api_key: str = field(
        default_factory=lambda: os.environ.get("LLM_API_KEY", "")
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_MODEL", "google/gemini-3.7-flash"
        )
    )

    google_calendar_scopes: list[str] = field(
        default_factory=lambda: [
            "https://www.googleapis.com/auth/calendar",
            "https://www.googleapis.com/auth/tasks",
        ]
    )
    google_calendar_id: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CALENDAR_ID", "primary")
    )

    def validate(self, *, needs_llm=True, needs_blackboard=False, needs_google=False):
        issues = []
        if needs_llm and not self.llm_api_key:
            issues.append(
                "LLM_API_KEY is not set. Add it to your .env file "
                "(see .env.example for instructions)."
            )
        if needs_blackboard and not self.blackboard_url:
            issues.append(
                "BLACKBOARD_URL is not set. Add it to your .env file "
                "(see .env.example for the format)."
            )
        if needs_google and not os.path.exists(self.credentials_path):
            issues.append(
                f"Google credentials file not found at {self.credentials_path}. "
                "See the README.md for Google Cloud setup instructions."
            )
        if issues:
            for issue in issues:
                print(f"  ERROR: {issue}", file=sys.stderr)
            sys.exit(1)