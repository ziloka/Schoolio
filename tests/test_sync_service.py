from __future__ import annotations

import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from googleapiclient.errors import HttpError

from schoolio.schedule_detection import GradedItem
from schoolio.sync.sync_service import SyncService


@pytest.fixture
def config() -> Any:
    return type("cfg", (), {"google_calendar_id": "primary"})()


@pytest.fixture
def mock_calendar() -> MagicMock:
    m = MagicMock()
    m.calendarList().list.return_value.execute.return_value = {"items": []}
    m.calendars().insert.return_value.execute.return_value = {"id": "cal-id"}
    return m


@pytest.fixture
def mock_tasks() -> MagicMock:
    m = MagicMock()
    m.tasklists().list.return_value.execute.return_value = {"items": []}
    m.tasklists().insert.return_value.execute.return_value = {"id": "tasklist-id"}
    return m


@pytest.fixture
def sync_service(mock_calendar: MagicMock, mock_tasks: MagicMock, config: Any) -> SyncService:
    return SyncService(mock_calendar, mock_tasks, config)


class TestParseDueDate:
    def test_simple_date(self, sync_service: SyncService) -> None:
        result = sync_service._parse_due_date("10/15")
        assert result.month == 10
        assert result.day == 15
        assert result.hour == 23
        assert result.minute == 59

    def test_malformed_date_defaults_to_7_days(self, sync_service: SyncService) -> None:
        result = sync_service._parse_due_date("not-a-date")
        assert result.hour == 23
        assert result.minute == 59


class TestSyncItems:
    def test_empty_items(self, sync_service: SyncService) -> None:
        result = sync_service.sync_items([])
        assert result == {
            "calendar_events": {"created": 0, "updated": 0, "deleted": 0, "skipped": 0},
            "tasks": {"created": 0, "updated": 0, "deleted": 0, "skipped": 0},
            "total_items": 0,
        }

    def test_routes_fixed_to_calendar(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {"items": []}
        items = [GradedItem(name="Midterm", due_date="10/15", type="exam")]
        sync_service.sync_items(items)
        assert mock_calendar.events().insert.called

    def test_routes_due_date_to_tasks(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {"items": []}

        items = [GradedItem(name="Homework 1", due_date="10/20", type="assignment")]
        sync_service.sync_items(items)
        assert mock_tasks.tasks().insert.called

    def test_routes_mixed_items(
        self, sync_service: SyncService, mock_calendar: MagicMock, mock_tasks: MagicMock
    ) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {"items": []}
        mock_tasks.tasks().list.return_value.execute.return_value = {"items": []}

        items = [
            GradedItem(name="Quiz 1", due_date="9/1", type="quiz"),
            GradedItem(name="HW1", due_date="9/5", type="assignment"),
            GradedItem(name="Final", due_date="12/15", type="final"),
            GradedItem(name="Project", due_date="11/20", type="project"),
        ]
        result = sync_service.sync_items(items)
        assert result["calendar_events"]["created"] == 2
        assert result["tasks"]["created"] == 2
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
        mock_tasks.tasklists().list.return_value.execute.return_value = {
            "items": [{"id": "existing-id", "title": "Schoolio: Fall 2026"}]
        }
        result = sync_service._ensure_tasklist("Schoolio: Fall 2026")
        assert result == "existing-id"

    def test_creates_new(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        tasklists_mock = mock_tasks.tasklists()
        tasklists_mock.list.return_value.execute.return_value = {"items": []}
        tasklists_mock.insert.return_value.execute.return_value = {"id": "new-id"}

        result = sync_service._ensure_tasklist("Schoolio: Spring 2026")
        assert result == "new-id"
        tasklists_mock.insert.assert_called_once_with(body={"title": "Schoolio: Spring 2026"})


class TestPushCalendarEvents:
    def test_http_error_logged_not_crashed(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {"items": []}
        mock_calendar.events().insert.return_value.execute.side_effect = HttpError(
            resp=MagicMock(status=403, reason="Quota exceeded"),
            content=b"Quota exceeded",
        )
        items = [GradedItem(name="Quiz", due_date="10/1", type="quiz")]
        result = sync_service._push_calendar_events(items, "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 0, "skipped": 0}


class TestPushTaskList:
    def test_http_error_logged_not_crashed(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {"items": []}
        mock_tasks.tasks().insert.return_value.execute.side_effect = HttpError(
            resp=MagicMock(status=403, reason="Forbidden"),
            content=b"Forbidden",
        )
        items = [GradedItem(name="HW", due_date="10/1", type="assignment")]
        result = sync_service._push_task_list(items, "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 0, "skipped": 0}


class TestListAllEvents:
    def test_pagination(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.side_effect = [
            {
                "items": [
                    {"summary": "Event 1", "id": "e1"},
                    {"summary": "Event 2", "id": "e2"},
                ],
                "nextPageToken": "token1",
            },
            {
                "items": [
                    {"summary": "Event 3", "id": "e3"},
                ],
            },
        ]
        result = sync_service._list_all_events()
        assert len(result) == 3
        assert "Event 1" in result
        assert "Event 2" in result
        assert "Event 3" in result
        assert mock_calendar.events().list.call_count == 2

    def test_http_error_returns_empty(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.side_effect = HttpError(
            resp=MagicMock(status=403, reason="Forbidden"),
            content=b"",
        )
        result = sync_service._list_all_events()
        assert result == {}


class TestListAllTasks:
    def test_pagination(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.side_effect = [
            {
                "items": [
                    {"title": "Task 1", "status": "needsAction", "id": "t1"},
                    {"title": "Task 2", "status": "needsAction", "id": "t2"},
                ],
                "nextPageToken": "token1",
            },
            {
                "items": [
                    {"title": "Task 3", "status": "needsAction", "id": "t3"},
                ],
            },
        ]
        result = sync_service._list_all_tasks("tasklist-id")
        assert len(result) == 3
        assert "Task 1" in result
        assert "Task 2" in result
        assert "Task 3" in result
        assert mock_tasks.tasks().list.call_count == 2

    def test_completed_tasks_excluded(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {
            "items": [
                {"title": "Active Task", "status": "needsAction", "id": "t1", "due": "2026-10-15T23:59:00.000Z"},
                {"title": "Done Task", "status": "completed", "id": "t2", "due": "2026-10-10T23:59:00.000Z"},
            ]
        }
        result = sync_service._list_all_tasks("tasklist-id")
        assert "Active Task" in result
        assert "Done Task" not in result
        assert len(result) == 1

    def test_http_error_returns_empty(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.side_effect = HttpError(
            resp=MagicMock(status=403, reason="Forbidden"),
            content=b"",
        )
        result = sync_service._list_all_tasks("tasklist-id")
        assert result == {}


class TestPushCalendarEventsUpsert:
    def test_skips_identical_event(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {
            "items": [
                {
                    "summary": "Quiz 1 (quiz)",
                    "start": {"dateTime": "2026-10-15T23:59:00"},
                    "id": "existing-event-id",
                }
            ]
        }
        items = [GradedItem(name="Quiz 1", due_date="10/15", type="quiz")]
        result = sync_service._push_calendar_events(items, "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 0, "skipped": 1}
        mock_calendar.events().update.assert_not_called()
        mock_calendar.events().insert.assert_not_called()
        mock_calendar.events().delete.assert_not_called()

    def test_updates_changed_event(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {
            "items": [
                {
                    "summary": "Quiz 1 (quiz)",
                    "start": {"dateTime": "2026-10-14T23:59:00"},
                    "id": "existing-event-id",
                }
            ]
        }
        mock_calendar.events().update.return_value.execute.return_value = {}
        items = [GradedItem(name="Quiz 1", due_date="10/15", type="quiz")]
        result = sync_service._push_calendar_events(items, "Fall 2026")
        assert result == {"created": 0, "updated": 1, "deleted": 0, "skipped": 0}
        mock_calendar.events().update.assert_called_once()

    def test_deletes_stale_event(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {
            "items": [
                {
                    "summary": "Stale Event (quiz)",
                    "start": {"dateTime": "2026-10-15T23:59:00"},
                    "id": "stale-event-id",
                }
            ]
        }
        mock_calendar.events().delete.return_value.execute.return_value = {}
        result = sync_service._push_calendar_events([], "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 1, "skipped": 0}
        mock_calendar.events().delete.assert_called_once()

    def test_mix_new_update_skip_delete(self, sync_service: SyncService, mock_calendar: MagicMock) -> None:
        mock_calendar.events().list.return_value.execute.return_value = {
            "items": [
                {
                    "summary": "Skip Me (quiz)",
                    "start": {"dateTime": "2026-10-15T23:59:00"},
                    "id": "skip-id",
                },
                {
                    "summary": "Update Me (quiz)",
                    "start": {"dateTime": "2026-10-19T23:59:00"},
                    "id": "update-id",
                },
                {
                    "summary": "Delete Me (quiz)",
                    "start": {"dateTime": "2026-10-25T23:59:00"},
                    "id": "delete-id",
                },
            ]
        }
        mock_calendar.events().insert.return_value.execute.return_value = {}
        mock_calendar.events().update.return_value.execute.return_value = {}
        mock_calendar.events().delete.return_value.execute.return_value = {}

        items = [
            GradedItem(name="New Item", due_date="10/20", type="quiz"),
            GradedItem(name="Skip Me", due_date="10/15", type="quiz"),
            GradedItem(name="Update Me", due_date="10/20", type="quiz"),
        ]
        result = sync_service._push_calendar_events(items, "Fall 2026")
        assert result == {"created": 1, "updated": 1, "deleted": 1, "skipped": 1}
        mock_calendar.events().insert.assert_called_once()
        mock_calendar.events().update.assert_called_once()
        mock_calendar.events().delete.assert_called_once()


class TestPushTaskListUpsert:
    def test_skips_identical_task(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {
            "items": [
                {
                    "title": "HW",
                    "due": "2026-10-20T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "existing-task-id",
                }
            ]
        }
        items = [GradedItem(name="HW", due_date="10/20", type="assignment")]
        result = sync_service._push_task_list(items, "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 0, "skipped": 1}
        mock_tasks.tasks().update.assert_not_called()
        mock_tasks.tasks().insert.assert_not_called()
        mock_tasks.tasks().delete.assert_not_called()

    def test_updates_changed_task(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {
            "items": [
                {
                    "title": "HW",
                    "due": "2026-10-19T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "existing-task-id",
                }
            ]
        }
        mock_tasks.tasks().update.return_value.execute.return_value = {}
        items = [GradedItem(name="HW", due_date="10/20", type="assignment")]
        result = sync_service._push_task_list(items, "Fall 2026")
        assert result == {"created": 0, "updated": 1, "deleted": 0, "skipped": 0}
        mock_tasks.tasks().update.assert_called_once()

    def test_deletes_stale_task(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {
            "items": [
                {
                    "title": "Stale HW",
                    "due": "2026-10-20T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "stale-task-id",
                }
            ]
        }
        mock_tasks.tasks().delete.return_value.execute.return_value = {}
        items: list[GradedItem] = []
        result = sync_service._push_task_list(items, "Fall 2026")
        assert result == {"created": 0, "updated": 0, "deleted": 1, "skipped": 0}
        mock_tasks.tasks().delete.assert_called_once()

    def test_mix_new_update_skip_delete(self, sync_service: SyncService, mock_tasks: MagicMock) -> None:
        mock_tasks.tasks().list.return_value.execute.return_value = {
            "items": [
                {
                    "title": "Skip Me",
                    "due": "2026-10-15T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "skip-id",
                },
                {
                    "title": "Update Me",
                    "due": "2026-10-19T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "update-id",
                },
                {
                    "title": "Delete Me",
                    "due": "2026-10-25T23:59:00.000Z",
                    "status": "needsAction",
                    "id": "delete-id",
                },
            ]
        }
        mock_tasks.tasks().insert.return_value.execute.return_value = {}
        mock_tasks.tasks().update.return_value.execute.return_value = {}
        mock_tasks.tasks().delete.return_value.execute.return_value = {}

        items = [
            GradedItem(name="New Item", due_date="10/20", type="assignment"),
            GradedItem(name="Skip Me", due_date="10/15", type="assignment"),
            GradedItem(name="Update Me", due_date="10/20", type="assignment"),
        ]
        result = sync_service._push_task_list(items, "Fall 2026")
        assert result == {"created": 1, "updated": 1, "deleted": 1, "skipped": 1}
        mock_tasks.tasks().insert.assert_called_once()
        mock_tasks.tasks().update.assert_called_once()
        mock_tasks.tasks().delete.assert_called_once()