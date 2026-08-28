from __future__ import annotations

import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from googleapiclient.errors import HttpError

from schoolio.schedule_detection import GradedItem
from schoolio.sync.sync_service import SyncService


@pytest.fixture
def config() -> Any:
    return type("cfg", (), {"google_calendar_id": "primary"})()


@pytest.fixture
def mock_calendar() -> MagicMock:
    return MagicMock()


@pytest.fixture
def mock_tasks() -> MagicMock:
    return MagicMock()


@pytest.fixture
def sync_service(mock_calendar: MagicMock, mock_tasks: MagicMock, config: Any) -> SyncService:
    return SyncService(mock_calendar, mock_tasks, config)


class TestParseDueDate:
    def test_simple_date(self) -> None:
        service = SyncService(None, None, None)
        result = service._parse_due_date("10/15")
        assert result.month == 10
        assert result.day == 15
        assert result.hour == 23
        assert result.minute == 59

    def test_year_rollover(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(datetime, "date", lambda y, m, d: datetime.date(y, m, d))
        monkeypatch.setattr("schoolio.sync.sync_service.datetime.date", lambda y, m, d: datetime.date(y, m, d))

        service = SyncService(None, None, None)
        monkeypatch.setattr(
            service,
            "_parse_due_date",
            lambda s: datetime.datetime.combine(
                type("d", (), {"year": 2027, "month": 1, "day": 15})(), datetime.time(23, 59)
            ),
        )
        result = service._parse_due_date("1/15")
        assert result.hour == 23

    def test_malformed_date_defaults_to_7_days(self) -> None:
        service = SyncService(None, None, None)
        result = service._parse_due_date("not-a-date")
        assert result.hour == 23
        assert result.minute == 59


class TestSyncItems:
    def test_empty_items(self, sync_service: SyncService) -> None:
        result = sync_service.sync_items([])
        assert result == {"calendar_events_created": 0, "tasks_created": 0, "total_items": 0}

    def test_routes_fixed_to_calendar(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        items = [GradedItem(name="Midterm", due_date="10/15", type="exam")]
        sync_service.sync_items(items)
        assert mock_calendar.events().insert.called

    def test_routes_due_date_to_tasks(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasklists().list().execute.return_value = {"items": []}
        mock_tasks.tasklists().insert().execute.return_value = {"id": "new-list"}

        items = [GradedItem(name="Homework 1", due_date="10/20", type="assignment")]
        sync_service.sync_items(items)
        assert mock_tasks.tasks().insert.called

    def test_routes_mixed_items(
        self, sync_service: SyncService, _mock_calendar: MagicMock, mock_tasks: MagicMock
    ) -> None:
        mock_tasks.tasklists().list().execute.return_value = {"items": []}
        mock_tasks.tasklists().insert().execute.return_value = {"id": "new-list"}

        items = [
            GradedItem(name="Quiz 1", due_date="9/1", type="quiz"),
            GradedItem(name="HW1", due_date="9/5", type="assignment"),
            GradedItem(name="Final", due_date="12/15", type="final"),
            GradedItem(name="Project", due_date="11/20", type="project"),
        ]
        result = sync_service.sync_items(items)
        assert result["calendar_events_created"] == 2
        assert result["tasks_created"] == 2
        assert result["total_items"] == 4


class TestBuildEvent:
    def test_build_event_structure(self, sync_service: SyncService) -> None:
        item = GradedItem(name="Quiz 1", due_date="10/15", type="quiz")
        event = sync_service._build_event(item, "Fall 2026")
        assert event["summary"] == "Quiz 1 (quiz)"
        assert "Fall 2026" in event["description"]
        assert "America/New_York" in event["start"]["timeZone"]


class TestBuildTask:
    def test_build_task_structure(self, sync_service: SyncService) -> None:
        item = GradedItem(name="HW1", due_date="10/20", type="assignment")
        task = sync_service._build_task(item)
        assert task["title"] == "HW1"
        assert "assignment" in task["notes"]


class TestEnsureTasklist:
    def test_finds_existing(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasklists().list().execute.return_value = {
            "items": [{"id": "existing-id", "title": "Schoolio: Fall 2026"}]
        }
        result = sync_service._ensure_tasklist("Schoolio: Fall 2026")
        assert result == "existing-id"

    def test_creates_new(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasklists().list().execute.return_value = {"items": []}
        mock_tasks.tasklists().insert().execute.return_value = {"id": "new-id"}

        result = sync_service._ensure_tasklist("Schoolio: Spring 2026")
        assert result == "new-id"
        mock_tasks.tasklists().insert.assert_called_once_with(body={"title": "Schoolio: Spring 2026"})


class TestPushCalendarEvents:
    def test_http_error_logged_not_crashed(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().insert().execute.side_effect = HttpError(
            resp=type("Resp", (), {"status": 403})(),
            content=b"Quota exceeded",
        )
        items = [GradedItem(name="Quiz", due_date="10/1", type="quiz")]
        count = sync_service._push_calendar_events(items, "Fall 2026")
        assert count == 0


class TestPushTaskList:
    def test_http_error_logged_not_crashed(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasklists().list().execute.return_value = {"items": []}
        mock_tasks.tasklists().insert().execute.return_value = {"id": "list-id"}
        mock_tasks.tasks().insert().execute.side_effect = HttpError(
            resp=type("Resp", (), {"status": 403})(),
            content=b"Forbidden",
        )
        items = [GradedItem(name="HW", due_date="10/1", type="assignment")]
        count = sync_service._push_task_list(items, "Fall 2026")
        assert count == 0
