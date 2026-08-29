from __future__ import annotations

import datetime
import logging

from googleapiclient.discovery import Resource
from googleapiclient.errors import HttpError

from schoolio.schedule_detection import GradedItem
from schoolio.sync.config import SyncConfig
from schoolio.sync.models import CalendarEventBody, CalendarEventTime, SyncCounts, SyncResult, TaskBody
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
                        return str(cal["id"])
                page_token = result.get("nextPageToken")
                if not page_token:
                    break
            new_cal = self.calendar.calendars().insert(
                body={"summary": CALENDAR_NAME, "description": CALENDAR_DESCRIPTION}
            ).execute()
            logger.info("Created Schoolio calendar: %s", new_cal["id"])
            return str(new_cal["id"])
        except HttpError as e:
            logger.warning("Failed to find/create Schoolio calendar, falling back to primary: %s", e)
            return self.config.google_calendar_id

    def sync_items(self, items: list[GradedItem], semester_label: str = "Current Semester") -> SyncResult:
        calendar_events = []
        task_items = []

        for item in items:
            category = classify_item_type(item.type)
            if category == "fixed":
                calendar_events.append(item)
            else:
                task_items.append(item)

        cal_result = self._push_calendar_events(calendar_events, semester_label)
        tasks_result = self._push_task_list(task_items, semester_label)

        return SyncResult(
            calendar_events=cal_result,
            tasks=tasks_result,
            total_items=len(items),
        )

    def _list_all_events(self) -> dict[str, dict]:
        """Fetch all events from the Schoolio calendar, return {summary: event_body}."""
        existing: dict[str, dict] = {}
        page_token = None
        while True:
            try:
                result = self.calendar.events().list(
                    calendarId=self.calendar_id,
                    singleEvents=True,
                    pageToken=page_token,
                ).execute()
                for event in result.get("items", []):
                    summary = event.get("summary", "")
                    if summary:
                        existing[summary] = event
                page_token = result.get("nextPageToken")
                if not page_token:
                    break
            except HttpError as e:
                logger.warning("Failed to list calendar events: %s", e)
                break
        return existing

    def _push_calendar_events(self, items: list[GradedItem], semester_label: str) -> SyncCounts:
        existing = self._list_all_events()
        new_titles: set[str] = set()
        created = 0
        updated = 0
        skipped = 0

        for item in items:
            event_body = self._build_event(item, semester_label)
            title = event_body.summary
            new_titles.add(title)

            if title in existing:
                old_start = existing[title].get("start", {}).get("dateTime", "")
                new_start = event_body.start.dateTime
                if old_start == new_start:
                    skipped += 1
                    continue
                try:
                    self.calendar.events().update(
                        calendarId=self.calendar_id,
                        eventId=existing[title]["id"],
                        body=event_body.model_dump(),
                    ).execute()
                    updated += 1
                    logger.info("Calendar event updated: %s", title)
                except HttpError as e:
                    logger.warning("Failed to update calendar event %s: %s", title, e)
            else:
                try:
                    self.calendar.events().insert(
                        calendarId=self.calendar_id, body=event_body.model_dump()
                    ).execute()
                    created += 1
                    logger.info("Calendar event created: %s", title)
                except HttpError as e:
                    logger.warning("Failed to create calendar event %s: %s", title, e)

        deleted = 0
        for title, event in existing.items():
            if title not in new_titles:
                try:
                    self.calendar.events().delete(
                        calendarId=self.calendar_id,
                        eventId=event["id"],
                    ).execute()
                    deleted += 1
                    logger.info("Calendar event deleted: %s", title)
                except HttpError as e:
                    logger.warning("Failed to delete calendar event %s: %s", title, e)

        return SyncCounts(created=created, updated=updated, deleted=deleted, skipped=skipped)

    def _build_event(self, item: GradedItem, semester_label: str) -> CalendarEventBody:
        start_dt = self._parse_due_date(item.due_date)
        end_dt = start_dt + datetime.timedelta(hours=1)
        prefix = f"[{item.course_code}] " if item.course_code else ""
        return CalendarEventBody(
            summary=f"{prefix}{item.name} ({item.type})",
            description=(
                f"Course: {item.course_code or 'N/A'}\n"
                f"Item: {item.name}\n"
                f"Type: {item.type}\n"
                f"Semester: {semester_label}"
            ),
            start=CalendarEventTime(dateTime=start_dt.isoformat(), timeZone="America/New_York"),
            end=CalendarEventTime(dateTime=end_dt.isoformat(), timeZone="America/New_York"),
        )

    def _list_all_tasks(self, tasklist_id: str) -> dict[str, dict]:
        """Fetch all tasks from a task list, return {title: task_body}."""
        existing: dict[str, dict] = {}
        page_token = None
        while True:
            try:
                result = self.tasks.tasks().list(
                    tasklist=tasklist_id,
                    pageToken=page_token,
                ).execute()
                for task in result.get("items", []):
                    title = task.get("title", "")
                    if title and task.get("status") != "completed":
                        existing[title] = task
                page_token = result.get("nextPageToken")
                if not page_token:
                    break
            except HttpError as e:
                logger.warning("Failed to list tasks: %s", e)
                break
        return existing

    def _push_task_list(self, items: list[GradedItem], semester_label: str) -> SyncCounts:
        tasklist_title = f"Schoolio: {semester_label}"
        tasklist_id = self._ensure_tasklist(tasklist_title)

        existing = self._list_all_tasks(tasklist_id)
        new_titles: set[str] = set()
        created = 0
        updated = 0
        skipped = 0

        for item in items:
            task_body = self._build_task(item)
            title = task_body.title
            new_titles.add(title)

            if title in existing:
                old_due = existing[title].get("due", "")
                new_due = task_body.due
                if old_due == new_due:
                    skipped += 1
                    continue
                try:
                    self.tasks.tasks().update(
                        tasklist=tasklist_id,
                        task=existing[title]["id"],
                        body=task_body.model_dump(),
                    ).execute()
                    updated += 1
                    logger.info("Task updated: %s", title)
                except HttpError as e:
                    logger.warning("Failed to update task %s: %s", title, e)
            else:
                try:
                    self.tasks.tasks().insert(
                        tasklist=tasklist_id, body=task_body.model_dump()
                    ).execute()
                    created += 1
                    logger.info("Task created: %s", title)
                except HttpError as e:
                    logger.warning("Failed to create task %s: %s", title, e)

        deleted = 0
        for title, task in existing.items():
            if title not in new_titles:
                try:
                    self.tasks.tasks().delete(tasklist=tasklist_id, task=task["id"]).execute()
                    deleted += 1
                    logger.info("Task deleted: %s", title)
                except HttpError as e:
                    logger.warning("Failed to delete task %s: %s", title, e)

        return SyncCounts(created=created, updated=updated, deleted=deleted, skipped=skipped)

    def _build_task(self, item: GradedItem) -> TaskBody:
        due = self._parse_due_date(item.due_date)
        prefix = f"{item.course_code} - " if item.course_code else ""
        return TaskBody(
            title=f"{prefix}{item.name}",
            notes=f"Type: {item.type}",
            due=due.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        )

    def _ensure_tasklist(self, title: str) -> str:
        page_token = None
        while True:
            result = self.tasks.tasklists().list(pageToken=page_token).execute()
            for tl in result.get("items", []):
                if tl["title"] == title:
                    return str(tl["id"])
            page_token = result.get("nextPageToken")
            if not page_token:
                break
        created = self.tasks.tasklists().insert(body={"title": title}).execute()
        logger.info("Created task list: %s", title)
        return str(created["id"])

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
