from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from schoolio.schedule_detection import GradedItem
from schoolio.sync.config import SyncConfig


def make_config(**overrides: Any) -> SyncConfig:
    kwargs = dict(
        blackboard_url="https://test.blackboard.com/ultra/",
        credentials_path="/tmp/test_creds.json",
        token_path="/tmp/test_token.json",
        download_dir="/tmp/test_sync",
        llm_base_url="http://test-llm:11434/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        google_calendar_id="primary",
    )
    kwargs.update(overrides)
    return SyncConfig(**kwargs)


def make_item(name: str = "Homework 1", due_date: str = "10/15", item_type: str = "assignment") -> GradedItem:
    return GradedItem(name=name, due_date=due_date, type=item_type)
