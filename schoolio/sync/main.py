from __future__ import annotations

import argparse
import json
import logging
import sys

from dotenv import load_dotenv

from schoolio.schedule_detection import GradedItem
from schoolio.sync.auth import get_google_services, is_authenticated
from schoolio.sync.config import SyncConfig
from schoolio.sync.parser import parse_syllabi
from schoolio.sync.scraper import scrape_blackboard
from schoolio.sync.sync_service import SyncService

load_dotenv()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Schoolio Sync: scrape Blackboard -> parse -> push to Google Calendar & Tasks"
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip Blackboard scraping; use existing files in download dir",
    )
    parser.add_argument(
        "--skip-parse",
        action="store_true",
        help="Skip file parsing; use existing items.json",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--semester",
        default=None,
        help="Semester label (e.g. 'Spring 2026'). Auto-detected from items if not set.",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip Google Calendar/Tasks sync; only scrape and/or parse",
    )
    parser.add_argument(
        "--aggressive",
        action="store_true",
        help="Run a second LLM pass to catch missed items (slower, may find more items)",
    )
    args = parser.parse_args()

    _setup_logging(args.verbose)
    config = SyncConfig()

    needs_llm = not args.skip_parse
    needs_blackboard = not args.skip_scrape
    needs_google = not args.skip_sync
    config.validate(needs_llm=needs_llm, needs_blackboard=needs_blackboard, needs_google=needs_google)

    print("=== Schoolio Sync ===")

    if not args.skip_scrape:
        print("\n[1/3] Scraping Blackboard syllabus PDFs...")
        file_paths = scrape_blackboard(config)
        if not file_paths:
            print("  No PDFs downloaded. Aborting.")
            sys.exit(1)
        print(f"  Downloaded {len(file_paths)} file(s) to {config.download_dir}/")
    else:
        import glob
        import os

        supported_extensions = ("*.pdf", "*.xlsx", "*.xls", "*.docx", "*.txt", "*.csv")
        file_paths = []
        for ext in supported_extensions:
            file_paths.extend(glob.glob(os.path.join(config.download_dir, ext)))
        print(f"\n[1/3] Skipping scrape, using {len(file_paths)} existing file(s) in {config.download_dir}/")

    if not args.skip_parse:
        print(f"\n[2/3] Parsing {len(file_paths)} file(s)...")
        items: list[GradedItem] = parse_syllabi(file_paths, config, aggressive=args.aggressive)
        if not items:
            print("  No graded items extracted. Aborting.")
            sys.exit(1)
        print(f"  Extracted {len(items)} graded items")

        items_out = config.download_dir + "/items.json"
        with open(items_out, "w") as f:
            json.dump([item.model_dump() for item in items], f, indent=2)
        print(f"  Items saved to {items_out}")
    else:
        items_path = config.download_dir + "/items.json"
        print(f"\n[2/3] Skipping parse, loading items from {items_path}")

        with open(items_path) as f:
            raw_items = json.load(f)
        items = [GradedItem(**i) for i in raw_items]

    if args.skip_sync:
        print("\n  Skipping sync (--skip-sync). Done.")
        return

    print("\n[3/3] Syncing to Google Calendar & Tasks...")
    if not is_authenticated(config):
        print("  No valid Google token found. Starting OAuth flow...")

    calendar_service, tasks_service = get_google_services(config)
    sync_service = SyncService(calendar_service, tasks_service, config)

    semester = args.semester or _detect_semester(items)
    result = sync_service.sync_items(items, semester_label=semester)

    print("\n=== Sync complete ===")
    print(f"  Calendar events created: {result['calendar_events_created']}")
    print(f"  Tasks created:           {result['tasks_created']}")
    print(f"  Total items processed:   {result['total_items']}")


def _detect_semester(_items: list[GradedItem] | None) -> str:
    import datetime

    now = datetime.datetime.now()
    year = now.year
    month = now.month
    if month <= 5:
        season = "Spring"
    elif month <= 7:
        season = "Summer"
    else:
        season = "Fall"
    return f"{season} {year}"


if __name__ == "__main__":
    main()
