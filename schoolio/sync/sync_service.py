from __future__ import annotations

import datetime
import logging

from googleapiclient.discovery import Resource
from googleapiclient.errors import HttpError

from schoolio.schedule_detection import GradedItem
from schoolio.sync.config import SyncConfig
from schoolio.sync.parser import classify_item_type

logger = logging.getLogger("schoolio.sync.sync_service")

CALENDAR_NAME = "Schoolio"
CALENDAR_DESCRIPTION = "Automated by Schoolio — safe to delete this entire calendar"


class SyncService:
    def __init__(self, calendar_service: Resource, tasks_service: Resource, config: SyncConfig) -> None:
        self.calendar = calendar_service
        self.tasks = tasks_service
        self.config = config
        self.calendar_id = self._find_or_create_calendar()

    def _find_or_create_calendar(self) -> str:
        try:
            page_token = None
            while True:
                result = self.calendar.calendarList().list(pageToken=page_token).execute()
                for cal in result.get("items", []):
                    if cal["summary"] == CALENDAR_NAME:
                        logger.info("Using existing Schoolio calendar: %s", cal["id"])
                        return cal["id"]
                page_token = result.get("nextPageToken")
                if not page_token:
                    break
            new_cal = self.calendar.calendars().insert(
                body={"summary": CALENDAR_NAME, "description": CALENDAR_DESCRIPTION}
            ).execute()
            logger.info("Created Schoolio calendar: %s", new_cal["id"])
            return new_cal["id"]
        except HttpError as e:
            logger.warning("Failed to find/create Schoolio calendar, falling back to primary: %s", e)
            return self.config.google_calendar_id
            return self.config.google_calendar_id

    def sync_items(self, items: list[GradedItem], semester_label: str = "Current Semester") -> dict[str, int]:
        calendar_events = []
        task_items = []

        for item in items:
            category = classify_item_type(item.type)
            if category == "fixed":
                calendar_events.append(item)
            else:
                task_items.append(item)

        calendar_count = self._push_calendar_events(calendar_events, semester_label)
        tasks_count = self._push_task_list(task_items, semester_label)

        return {
            "calendar_events_created": calendar_count,
            "tasks_created": tasks_count,
            "total_items": len(items),
        }

    def _push_calendar_events(self, items: list[GradedItem], semester_label: str) -> int:
        created = 0
        for item in items:
            try:
                event = self._build_event(item, semester_label)
                self.calendar.events().insert(calendarId=self.calendar_id, body=event).execute()
                created += 1
                logger.info("Calendar event created: %s (%s)", item.name, item.due_date)
            except HttpError as e:
                logger.warning("Failed to create calendar event %s: %s", item.name, e)
        return created

    def _build_event(self, item: GradedItem, semester_label: str) -> dict:
        start_dt = self._parse_due_date(item.due_date)
        end_dt = start_dt + datetime.timedelta(hours=1)
        prefix = f"[{item.course_code}] " if item.course_code else ""
        return {
            "summary": f"{prefix}{item.name} ({item.type})",
            "description": f"Course: {item.course_code or 'N/A'}\nItem: {item.name}\nType: {item.type}\nSemester: {semester_label}",
            "start": {
                "dateTime": start_dt.isoformat(),
                "timeZone": "America/New_York",
            },
            "end": {
                "dateTime": end_dt.isoformat(),
                "timeZone": "America/New_York",
            },
        }

    def _push_task_list(self, items: list[GradedItem], semester_label: str) -> int:
        tasklist_title = f"Schoolio: {semester_label}"
        tasklist_id = self._ensure_tasklist(tasklist_title)

        created = 0
        for item in items:
            try:
                task_body = self._build_task(item)
                self.tasks.tasks().insert(tasklist=tasklist_id, body=task_body).execute()
                created += 1
                logger.info("Task created: %s (%s)", item.name, item.due_date)
            except HttpError as e:
                logger.warning("Failed to create task %s: %s", item.name, e)
        return created

    def _build_task(self, item: GradedItem) -> dict:
        due = self._parse_due_date(item.due_date)
        prefix = f"{item.course_code} - " if item.course_code else ""
        return {
            "title": f"{prefix}{item.name}",
            "notes": f"Type: {item.type}",
            "due": due.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        }

    def _ensure_tasklist(self, title: str) -> str:
        page_token = None
        while True:
            result = self.tasks.tasklists().list(pageToken=page_token).execute()
            for tl in result.get("items", []):
                if tl["title"] == title:
                    return tl["id"]
            page_token = result.get("nextPageToken")
            if not page_token:
                break
        created = self.tasks.tasklists().insert(body={"title": title}).execute()
        logger.info("Created task list: %s", title)
        return created["id"]

    def _parse_due_date(self, due_date_str: str) -> datetime.datetime:
        today = datetime.date.today()
        parts = due_date_str.split("/")
        if len(parts) >= 2:
            month, day = int(parts[0]), int(parts[1])
            year = today.year
            try:
                parsed = datetime.date(year, month, day)
            except ValueError:
                month, day = 1, 1
                parsed = datetime.date(year, month, day)
            if parsed < today and month < today.month:
                parsed = datetime.date(year + 1, month, day)
            return datetime.datetime.combine(parsed, datetime.time(23, 59))
        return datetime.datetime.combine(today + datetime.timedelta(days=7), datetime.time(23, 59))
