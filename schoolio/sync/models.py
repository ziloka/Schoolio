from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CalendarEventTime(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    dateTime: str  # noqa: N815
    timeZone: str = "America/New_York"  # noqa: N815


class CalendarEventBody(BaseModel):
    summary: str
    description: str
    start: CalendarEventTime
    end: CalendarEventTime


class TaskBody(BaseModel):
    title: str
    notes: str
    due: str


class SyncCounts(BaseModel):
    created: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0


class SyncResult(BaseModel):
    calendar_events: SyncCounts
    tasks: SyncCounts
    total_items: int
