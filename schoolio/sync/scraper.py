from __future__ import annotations

import json
import logging
import os
import re
import time
from urllib.parse import urljoin

from playwright.sync_api import Download, ElementHandle, Page, sync_playwright

from schoolio.sync.config import SyncConfig

logger = logging.getLogger("schoolio.sync.scraper")

STATE_FILE = "blackboard_state.json"

SCHEDULE_SELECTORS = [
    "a:has-text('Schedule')",
    "a:has-text('schedule')",
    "a:has-text('Course Schedule')",
    "a:has-text('course schedule')",
    "a[href*='schedule']",
    "li:has-text('Schedule') a",
]

SYLLABUS_SELECTORS = [
    "a:has-text('Syllabus')",
    "a:has-text('syllabus')",
    "a[href$='.pdf']",
    "a[href*='download']",
    "span[title='Syllabus']",
    "li:has-text('Syllabus') a",
]


def _load_state() -> dict:
    try:
        with open(STATE_FILE) as f:
            data: dict = json.load(f)
            return data
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def scrape_blackboard(config: SyncConfig) -> list[str]:
    os.makedirs(config.download_dir, exist_ok=True)
    downloaded_files = []
    state = _load_state()

    if not config.blackboard_url:
        raise ValueError("BLACKBOARD_URL is not set. Add it to your .env file (see .env.example for the format).")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(
            accept_downloads=True,
            viewport={"width": 1280, "height": 900},
            storage_state=state.get("storage_state", None),
        )
        page = context.new_page()

        page.goto(config.blackboard_url, wait_until="domcontentloaded")

        if not state.get("storage_state"):
            print("\n" + "=" * 70)
            print("  LOG IN TO BLACKBOARD")
            print("  Complete SSO and Duo in the browser.")
            print("=" * 70)
            input("  Press ENTER once you see your courses: ")
            state["storage_state"] = context.storage_state()
            _save_state(state)
        else:
            print("  Session restored. You should see your courses.")

        state["dashboard_url"] = page.url
        _save_state(state)

        if "course_urls" not in state:
            print("\n" + "=" * 70)
            print("  CLICK A COURSE")
            print("  In the browser, click on any course name to open it.")
            print("  (If you see a 'Courses' link first, click that too.)")
            print("=" * 70)
            input("  Press ENTER after you land on a course page: ")

            time.sleep(1)
            example_url = page.url
            logger.info("Course page URL: %s", example_url)

            dashboard_url = state["dashboard_url"]
            page.goto(dashboard_url, wait_until="domcontentloaded")
            time.sleep(1)

            course_urls = _find_courses(page, example_url)
            if not course_urls:
                print("\n  Could not find other courses automatically.")
                print("  Let me try a different approach.")
                course_urls = _try_find_all_courses(page)

            state["course_urls"] = course_urls
            _save_state(state)
            print(f"  Found {len(course_urls)} course(s).")
        else:
            course_urls = state["course_urls"]
            print(f"  Loaded {len(course_urls)} course(s) from previous run.")

        if course_urls:
            for idx, (name, url) in enumerate(course_urls):
                already_done = any(name in f for f in state.get("completed_courses", []))
                if already_done:
                    print(f"  [{idx + 1}/{len(course_urls)}] {name} — already done, skipping")
                    continue

                print(f"\n  [{idx + 1}/{len(course_urls)}] {name}")
                page.goto(url, wait_until="domcontentloaded")
                time.sleep(2)

                files = _process_content(page, config, "syllabus", SYLLABUS_SELECTORS)
                downloaded_files.extend(files)

                files = _process_content(page, config, "schedule", SCHEDULE_SELECTORS, manual_allowed=False)
                downloaded_files.extend(files)

                completed = state.get("completed_courses", [])
                completed.append(name)
                state["completed_courses"] = completed
                _save_state(state)
        else:
            print("\n" + "=" * 70)
            print("  MANUAL MODE")
            print("  Could not auto-detect course links. You'll handle")
            print("  each course one at a time in the browser.")
            print("=" * 70)
            num = input("  How many courses do you want to process? ").strip()
            try:
                num_courses = int(num)
            except ValueError:
                num_courses = 0
            for i in range(num_courses):
                print(f"\n  COURSE {i + 1} OF {num_courses}")
                print("  Navigate to a course's page in the browser.")
                print("  The script will watch for downloads.")
                input("  Press ENTER when you're on the course page: ")
                files = _process_content(page, config, "syllabus", SYLLABUS_SELECTORS)
                downloaded_files.extend(files)
                files = _process_content(page, config, "schedule", SCHEDULE_SELECTORS, manual_allowed=False)
                downloaded_files.extend(files)

        browser.close()

    print(f"\n  Downloaded {len(downloaded_files)} file(s).")
    return downloaded_files


def _find_courses(page: Page, example_url: str) -> list[tuple[str, str]]:
    course_id = _extract_course_id(example_url)
    if not course_id:
        return []

    links = page.eval_on_selector_all(
        "a",
        """els => els.map(el => ({
            href: el.getAttribute('href'),
            text: el.innerText.trim()
        })).filter(l => l.href && l.text)""",
    )

    candidates = []
    seen = set()
    for link in links:
        abs_href = urljoin(page.url, link["href"])
        if course_id in abs_href and link["text"] not in seen:
            candidates.append((link["text"], abs_href))
            seen.add(link["text"])

    return candidates


def _try_find_all_courses(page: Page) -> list[tuple[str, str]]:
    all_links = page.eval_on_selector_all(
        "a",
        """els => els.map(el => ({
            href: el.getAttribute('href'),
            text: el.innerText.trim()
        })).filter(l => l.href && l.text)""",
    )

    same_origin = []
    seen = set()
    for link in all_links:
        abs_href = urljoin(page.url, link["href"])
        if link["text"] not in seen:
            same_origin.append((link["text"], abs_href))
            seen.add(link["text"])

    print(f"\n  Found {len(same_origin)} links on the page.")
    print("  Type the name of one course from the list above,")
    print("  or press ENTER to skip and handle each course manually.")
    names = [n for n, _ in same_origin[:30]]
    sample = names[:10]
    print(f"  Sample: {', '.join(sample)}{'...' if len(names) > 10 else ''}")
    match = input("  Course name (or blank to skip): ").strip()
    if match:
        filtered = [(n, u) for n, u in same_origin if match.lower() in n.lower()]
        if filtered:
            print(f"  Matched {len(filtered)} course(s).")
            return filtered

    return []


def _extract_course_id(url: str) -> str | None:
    for pattern in [
        r"course[Ii][dD]=([^&/?#]+)",
        r"courseId/([^&/?#]+)",
        r"ultra/course/([^&/?#]+)",
        r"courses/([^&/?#]+)",
    ]:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def _process_content(
    page: Page, config: SyncConfig, label: str, selectors: list[str], manual_allowed: bool = True
) -> list[str]:
    link = _find_first_link(page, selectors)
    files = []
    label_cap = label.capitalize()

    if link:
        href = link.get_attribute("href")
        if href:
            try:
                abs_href = urljoin(page.url, href)
                with page.expect_download(timeout=15000) as dl_info:
                    page.goto(abs_href, wait_until="domcontentloaded")
                dl = dl_info.value
                path = os.path.join(
                    config.download_dir,
                    os.path.basename(dl.suggested_filename),
                )
                dl.save_as(path)
                files.append(path)
                print(f"    Downloaded {label}: {path}")
            except Exception as e:
                logger.warning("Auto-download failed for %s: %s", label, e)
                print(f"    Could not auto-download {label}. Try manually.")
        else:
            print(f"    {label_cap} link has no href.")
    else:
        print(f"    No {label} link found automatically.")

    need_manual = manual_allowed and (link is None or not link.get_attribute("href"))
    if need_manual:
        print(f"    If you see the {label} on this page,")
        print("    click to download it now. The script will capture it.")
        manual_dl = _wait_for_download(page, timeout_sec=60)
        if manual_dl:
            path = os.path.join(
                config.download_dir,
                os.path.basename(manual_dl.suggested_filename),
            )
            manual_dl.save_as(path)
            files.append(path)
            print(f"    Captured manual {label} download: {path}")

    return files


def _find_first_link(page: Page, selectors: list[str]) -> ElementHandle | None:
    for selector in selectors:
        el = page.query_selector(selector)
        if el:
            return el
    return None


def _wait_for_download(page: Page, timeout_sec: int = 60) -> Download | None:
    download: Download | None = None

    def on_download(dl: Download) -> None:
        nonlocal download
        download = dl

    page.on("download", on_download)
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if download is not None:
            return download
        time.sleep(0.5)
    return None
