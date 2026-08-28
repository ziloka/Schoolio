from unittest.mock import MagicMock, patch

import pytest

from schoolio.sync.scraper import (
    _extract_course_links,
    _find_syllabus_links,
    _is_same_origin,
    _process_course,
    _wait_for_dashboard,
    scrape_blackboard,
)


class TestIsSameOrigin:
    def test_same_origin(self):
        assert _is_same_origin("https://blackboard.com/ultra", "https://blackboard.com/course/1") is True

    def test_different_origin(self):
        assert _is_same_origin("https://blackboard.com/ultra", "https://evil.com/phish") is False

    def test_relative_url(self):
        assert _is_same_origin("https://blackboard.com/ultra", "/course/1") is True

    def test_empty_href(self):
        assert _is_same_origin("https://blackboard.com", "") is True


class TestFindSyllabusLinks:
    def test_finds_matching_selector(self):
        fake_elements = [MagicMock(), MagicMock()]
        page = MagicMock()
        page.query_selector_all.side_effect = lambda sel: fake_elements if "Syllabus" in sel else []

        result = _find_syllabus_links(page)
        assert len(result) == 2

    def test_no_matching_selector_returns_empty(self):
        page = MagicMock()
        page.query_selector_all.return_value = []

        result = _find_syllabus_links(page)
        assert result == []


class TestExtractCourseLinks:
    def test_finds_links(self):
        el1 = MagicMock()
        el1.get_attribute.return_value = "/courses/1"
        el1.inner_text.return_value = "Course 1"

        el2 = MagicMock()
        el2.get_attribute.return_value = "https://blackboard.com/courses/2"
        el2.inner_text.return_value = "Course 2"

        page = MagicMock()
        page.url = "https://blackboard.com/ultra"
        page.query_selector_all.side_effect = lambda sel: [el1, el2] if "course" in sel else []

        result = _extract_course_links(page)
        assert len(result) == 2
        assert result[0][0] == "Course 1"
        assert result[1][0] == "Course 2"

    def test_no_links_returns_empty(self):
        page = MagicMock()
        page.query_selector_all.return_value = []
        page.url = "https://blackboard.com"

        result = _extract_course_links(page)
        assert result == []

    def test_skips_links_without_href(self):
        el = MagicMock()
        el.get_attribute.return_value = None
        el.inner_text.return_value = "Broken"

        page = MagicMock()
        page.url = "https://blackboard.com"
        page.query_selector_all.side_effect = lambda sel: [el] if "course" in sel else []

        result = _extract_course_links(page)
        assert result == []


class TestWaitForDashboard:
    def test_found_selector(self):
        page = MagicMock()
        page.wait_for_selector.return_value = MagicMock()

        _wait_for_dashboard(page)
        page.wait_for_selector.assert_called()

    def test_no_selector_found_logs_warning(self):
        page = MagicMock()
        page.wait_for_selector.side_effect = Exception("timeout")

        with patch("schoolio.sync.scraper.logger") as mock_logger:
            _wait_for_dashboard(page)
            mock_logger.warning.assert_called_once()


class TestProcessCourse:
    def test_no_syllabus_links(self, tmp_path):
        page = MagicMock()
        page.query_selector_all.return_value = []
        config = type("cfg", (), {"download_dir": str(tmp_path)})

        result = _process_course(page, config, "https://blackboard.com/course/1")
        assert result == []

    def test_downloads_syllabus(self, tmp_path):
        fake_download = MagicMock()
        fake_download.suggested_filename = "syllabus.pdf"
        page = MagicMock()
        page.expect_download.return_value.__enter__.return_value = fake_download

        syllabus_link = MagicMock()
        syllabus_link.get_attribute.return_value = "/syllabus.pdf"
        page.query_selector_all.return_value = [syllabus_link]

        config = type("cfg", (), {"download_dir": str(tmp_path)})

        result = _process_course(page, config, "https://blackboard.com/course/1")
        assert len(result) == 1
        assert result[0].endswith("syllabus.pdf")
        fake_download.save_as.assert_called_once()


class TestScrapeBlackboard:
    def test_scrape_returns_downloaded_paths(self, tmp_path, monkeypatch):
        config = type("cfg", (), {"download_dir": str(tmp_path), "blackboard_url": "https://bb.com/ultra"})

        fake_playwright = MagicMock()
        fake_browser = MagicMock()
        fake_context = MagicMock()
        fake_page = MagicMock()

        fake_playwright.chromium.launch.return_value = fake_browser
        fake_browser.new_context.return_value = fake_context
        fake_context.new_page.return_value = fake_page

        fake_page.url = "https://bb.com/ultra"

        fake_download = MagicMock()
        fake_download.suggested_filename = "syllabus.pdf"

        def fake_expect_download():
            class Ctx:
                def __enter__(self2):
                    return fake_download
                def __exit__(self2, *a):
                    pass
            return Ctx()

        fake_page.expect_download = fake_expect_download

        course_link = MagicMock()
        course_link.get_attribute.return_value = "/courses/1"
        course_link.inner_text.return_value = "Math 101"

        syllabus_link = MagicMock()
        syllabus_link.get_attribute.return_value = "/syllabus.pdf"

        def qsa(sel):
            if "course" in sel:
                return [course_link]
            if "Syllabus" in sel:
                return [syllabus_link]
            return []

        def wait_for(sel, **kw):
            return MagicMock()

        fake_page.query_selector_all = qsa
        fake_page.wait_for_selector = wait_for

        with patch("schoolio.sync.scraper.sync_playwright") as mock_sp:
            mock_sp.return_value.__enter__.return_value = fake_playwright
            with patch("builtins.input", return_value=""):
                result = scrape_blackboard(config)

        assert len(result) >= 1
        fake_browser.close.assert_called_once()