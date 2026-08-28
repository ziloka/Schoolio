import re
from datetime import datetime
from typing import Any


class SyllabusVerifier:
    """Verifies that generated syllabus text matches ground truth labels."""

    def __init__(self, strict_mode: bool = False):
        self.strict_mode = strict_mode

    def verify(self, document: str, labels: dict) -> tuple[bool, list[str]]:
        """
        Returns (is_valid, list_of_issues).
        is_valid = True if document passes verification.
        """
        issues = []
        doc_lower = document.lower()

        # Check course info
        course_name = labels["course_info"]["name"].lower()
        # Extract course code (e.g., "HIST 471" from "HIST 471: Caribbean Migration")
        course_code_match = re.match(r"([a-z]+\s*\d+)", course_name)
        if course_code_match:
            course_code = course_code_match.group(1).replace(" ", "")
            if course_code not in doc_lower.replace(" ", ""):
                issues.append(f"Course code '{course_code}' not found in document")

        # Check each assignment
        for assignment in labels["assignments"]:
            assignment_issues = self._verify_assignment(document, assignment, labels)
            issues.extend(assignment_issues)

        is_valid = len(issues) == 0
        return is_valid, issues

    def _verify_assignment(self, document: str, assignment: dict, labels: dict) -> list[str]:
        """Verify a single assignment appears in the document."""
        issues = []
        name = assignment["name"]
        due_date = assignment["due_date"]

        # Check assignment name (fuzzy match)
        name_found = self._fuzzy_name_match(name, document)
        if not name_found:
            issues.append(f"Assignment name not found: '{name}'")

        # Check date appears (in some format)
        if due_date:
            date_found = self._date_appears(due_date, document, labels)
            if not date_found:
                issues.append(f"Date not found for '{name}': expected {due_date}")

        return issues

    def _fuzzy_name_match(self, name: str, document: str) -> bool:
        """Check if assignment name appears (allowing for minor variations)."""
        doc_lower = document.lower()
        name_lower = name.lower()

        # Direct substring match
        if name_lower in doc_lower:
            return True

        # Try key phrases (split on common delimiters)
        key_phrases = re.split(r"[–\-—:]", name_lower)
        key_phrases = [p.strip() for p in key_phrases if len(p.strip()) > 3]

        for phrase in key_phrases:
            if phrase in doc_lower:
                return True

        # Try individual significant words (nouns, not common words)
        stopwords = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "by"}
        words = [w for w in re.findall(r"\w+", name_lower) if w not in stopwords and len(w) > 3]
        matches = sum(1 for w in words if w in doc_lower)

        return bool(words and matches / len(words) >= 0.6)

    def _date_appears(self, iso_date: str, document: str, labels: dict) -> bool:
        """Check if the date appears in any reasonable format."""
        if not iso_date:
            return True  # Null dates are OK

        try:
            dt = datetime.fromisoformat(iso_date)
        except ValueError:
            return True  # Can't parse, skip check

        doc_lower = document.lower()

        # Common date formats to check
        formats_to_check = [
            dt.strftime("%m/%d"),  # 09/14
            dt.strftime("%-m/%-d"),  # 9/14
            dt.strftime("%B %d"),  # September 14
            dt.strftime("%b %d"),  # Sep 14
            dt.strftime("%B %-d"),  # September 14 (no leading zero)
            dt.strftime("%b %-d"),  # Sep 14
            dt.strftime("%-d %B"),  # 14 September
            dt.strftime("%-d %b"),  # 14 Sep
            dt.strftime("%d %B"),  # 14 September
            dt.strftime("%d %b"),  # 14 Sep
            str(dt.day),  # Just the day number
        ]

        for fmt in formats_to_check:
            if fmt.lower() in doc_lower:
                return True

        # Check for week numbers if semester_start is available
        semester_start = labels["course_info"].get("semester_start")
        if semester_start:
            try:
                start_dt = datetime.fromisoformat(semester_start)
                week_num = ((dt - start_dt).days // 7) + 1
                if f"week {week_num}" in doc_lower or f"wk{week_num}" in doc_lower or f"wk {week_num}" in doc_lower:
                    return True
            except ValueError:
                pass

        return False

    def batch_verify(self, dataset: list[dict], _acceptance_threshold: float = 0.7) -> dict:
        """
        Verify a batch of examples.
        Returns stats and filtered dataset.
        """
        results: dict[str, Any] = {
            "total": len(dataset),
            "passed": 0,
            "failed": 0,
            "acceptance_rate": 0.0,
            "common_issues": {},
            "passed_examples": [],
            "failed_examples": [],
        }

        for example in dataset:
            is_valid, issues = self.verify(example["document"], example["labels"])

            if is_valid:
                results["passed"] += 1
                results["passed_examples"].append(example)
            else:
                results["failed"] += 1
                results["failed_examples"].append({"example": example, "issues": issues})

                # Track common issues
                for issue in issues:
                    issue_type = issue.split(":")[0]
                    results["common_issues"][issue_type] = results["common_issues"].get(issue_type, 0) + 1

        results["acceptance_rate"] = results["passed"] / results["total"] if results["total"] > 0 else 0

        return results


# Usage example
if __name__ == "__main__":
    verifier = SyllabusVerifier()

    # Test with Variant 3 (prose, heavy noise)
    test_doc = """HIST 471                                                    Page 3 of 5
Caribbean Migration                                         Fall 2021
Throughout the semester you will complete four written assignments. Your first 
assignment covers Caribbean Map Identifications and should be submitted by 
Tuesday, 14 September..."""

    test_labels = {
        "course_info": {
            "name": "HIST 471: Caribbean Migration",
            "semester": "Fall 2021",
            "semester_start": "2021-08-24",
        },
        "assignments": [
            {
                "name": "Assignment 1 – Caribbean Map Identifications",
                "due_date": "2021-09-14",
                "due_date_raw": "Tuesday, 14 September",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Assignment 2 – 19th Century Caribbean Labour Migrations",
                "due_date": "2021-09-30",
                "due_date_raw": "Thursday, 30 September",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Research Paper Topic Presentation",
                "due_date": "2021-10-05",
                "due_date_raw": "Tuesday, 5 and Thursday, 7 October 2021",
                "type": "project",
                "notes": "5 minutes or less",
            },
            {
                "name": "Assignment 3 – 20th Century Caribbean Labour Migrations",
                "due_date": "2021-10-28",
                "due_date_raw": "Thursday, 28 October 2021",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Assignment 4 – A Review",
                "due_date": "2021-11-16",
                "due_date_raw": "Tuesday, 16 November 2021",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Research Paper",
                "due_date": "2021-12-08",
                "due_date_raw": "Wednesday, 8 December 2021",
                "type": "essay",
                "notes": "Submit on Moodle",
            },
        ],
    }

    is_valid, issues = verifier.verify(test_doc, test_labels)
    print(f"Valid: {is_valid}")
    print(f"Issues: {issues}")
