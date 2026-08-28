from __future__ import annotations

import datetime
import json
import pathlib

import pytest

from schoolio.sync.main import _detect_semester, main


class TestDetectSemester:
    def test_spring(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 3, 15))}),
        )
        assert _detect_semester(None) == "Spring 2026"

    def test_summer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 6, 1))}),
        )
        assert _detect_semester(None) == "Summer 2026"

    def test_fall(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 9, 15))}),
        )
        assert _detect_semester(None) == "Fall 2026"

    def test_spring_boundary_may(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 5, 31))}),
        )
        assert _detect_semester(None) == "Spring 2026"

    def test_summer_boundary_june(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 6, 1))}),
        )
        assert _detect_semester(None) == "Summer 2026"

    def test_summer_boundary_july(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 7, 31))}),
        )
        assert _detect_semester(None) == "Summer 2026"

    def test_fall_boundary_august(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "schoolio.sync.main.datetime.datetime",
            type("dt", (), {"now": staticmethod(lambda: datetime.datetime(2026, 8, 1))}),
        )
        assert _detect_semester(None) == "Fall 2026"


class TestMain:
    def test_skip_scrape_skip_parse(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [{"name": "HW1", "due_date": "10/15", "type": "assignment"}]

        download_dir = tmp_path / "synced_syllabi"
        download_dir.mkdir()
        (download_dir / "items.json").write_text(json.dumps(items))

        monkeypatch.setenv("SYNC_DOWNLOAD_DIR", str(download_dir))

        fake_calendar = type(
            "Cal",
            (),
            {
                "events": lambda self: type(
                    "E", (), {"insert": lambda **kw: type("R", (), {"execute": lambda: None})()}
                )()
            },
        )()
        fake_tasks = type(
            "T",
            (),
            {
                "tasklists": lambda self: type(
                    "TL",
                    (),
                    {
                        "list": lambda **kw: type("R", (), {"execute": lambda: {"items": []}})(),
                        "insert": lambda **kw: type("R", (), {"execute": lambda: {"id": "list-id"}})(),
                    },
                )(),
                "tasks": lambda self: type(
                    "TK", (), {"insert": lambda **kw: type("R", (), {"execute": lambda: None})()}
                )(),
            },
        )()

        monkeypatch.setattr("schoolio.sync.main.scrape_blackboard", lambda config: [])
        monkeypatch.setattr(
            "schoolio.sync.main.parse_syllabi",
            lambda paths, config: [
                type(
                    "GI",
                    (object,),
                    {
                        "name": "HW1",
                        "due_date": "10/15",
                        "type": "assignment",
                        "model_dump": lambda: {"name": "HW1", "due_date": "10/15", "type": "assignment"},
                    },
                )()
            ],
        )
        monkeypatch.setattr("schoolio.sync.main.get_google_services", lambda config: (fake_calendar, fake_tasks))
        monkeypatch.setattr("schoolio.sync.main.is_authenticated", lambda config: True)

        from schoolio.sync.main import main

        with pytest.raises(SystemExit) as exc:
            monkeypatch.setattr("sys.argv", ["main.py", "--skip-scrape", "--skip-parse", "--semester", "Fall 2026"])
            main()
        assert exc.value.code == 0

    def test_skip_scrape_no_pdfs_aborts(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        download_dir = tmp_path / "synced_syllabi"
        download_dir.mkdir()

        monkeypatch.setenv("SYNC_DOWNLOAD_DIR", str(download_dir))
        monkeypatch.setattr("schoolio.sync.main.scrape_blackboard", lambda config: [])

        with pytest.raises(SystemExit) as exc:
            monkeypatch.setattr("sys.argv", ["main.py", "--skip-scrape"])
            main()
        assert exc.value.code == 1
