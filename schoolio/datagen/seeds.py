"""
Seed examples for synthetic syllabus generation.
Each entry is a ground-truth course with assignments used to generate document variants.
"""

SEED_EXAMPLES: list[dict] = [
    # Example 1: Clean Table (Easy)
    {
        "course_info": {
            "name": "PSYCH 201: Cognitive Psychology",
            "semester": "Fall 2024",
            "semester_start": "2024-08-26",
        },
        "assignments": [
            {
                "name": "Reaction Paper 1",
                "due_date": "2024-09-15",
                "due_date_raw": "September 15",
                "type": "essay",
                "notes": None,
            },
            {
                "name": "Midterm Exam",
                "due_date": "2024-10-20",
                "due_date_raw": "October 20",
                "type": "exam",
                "notes": "Covers chapters 1-6",
            },
        ],
    },
    # Example 2: Week Numbers (Medium)
    {
        "course_info": {"name": "BIO 150: Intro to Biology", "semester": "Spring 2024", "semester_start": "2024-01-08"},
        "assignments": [
            {"name": "Lab Report 1", "due_date": "2024-01-22", "due_date_raw": "Week 3", "type": "lab", "notes": None},
            {"name": "Quiz 1", "due_date": "2024-02-05", "due_date_raw": "Week 5", "type": "quiz", "notes": None},
        ],
    },
    # Example 3: Prose Format (Hard)
    {
        "course_info": {
            "name": "ENGL 220: American Literature",
            "semester": "Fall 2024",
            "semester_start": "2024-08-26",
        },
        "assignments": [
            {
                "name": "Close Reading Essay",
                "due_date": "2024-09-30",
                "due_date_raw": "September 30th",
                "type": "essay",
                "notes": "3-5 pages, MLA format",
            },
            {
                "name": "Group Presentation",
                "due_date": "2024-11-15",
                "due_date_raw": "November 15th",
                "type": "project",
                "notes": "Sign up for slots by Oct 1",
            },
        ],
    },
    # Example 4: Implicit Type (Medium)
    {
        "course_info": {"name": "HIST 101: World History", "semester": "Spring 2024", "semester_start": "2024-01-10"},
        "assignments": [
            {
                "name": "Chapter 3-4",
                "due_date": "2024-01-24",
                "due_date_raw": "Jan 24",
                "type": "reading",
                "notes": None,
            },
            {
                "name": "Primary Source Analysis",
                "due_date": "2024-02-14",
                "due_date_raw": "Feb 14",
                "type": "essay",
                "notes": None,
            },
        ],
    },
    # Example 5: Missing Fields / Null Handling (Critical)
    {
        "course_info": {"name": "CS 301: Algorithms", "semester": "Fall 2024", "semester_start": "2024-08-28"},
        "assignments": [
            {"name": "Homework 1", "due_date": "2024-09-10", "due_date_raw": "9/10", "type": "homework", "notes": None},
            {
                "name": "TBD",
                "due_date": None,
                "due_date_raw": "TBD",
                "type": "project",
                "notes": "Details announced in class",
            },
        ],
    },
    # Example 6: Date Column on Right
    {
        "course_info": {"name": "ECON 102: Macroeconomics", "semester": "Spring 2024", "semester_start": "2024-01-16"},
        "assignments": [
            {
                "name": "Problem Set 1",
                "due_date": "2024-02-02",
                "due_date_raw": "2/2",
                "type": "homework",
                "notes": None,
            },
            {"name": "Midterm", "due_date": "2024-03-08", "due_date_raw": "3/8", "type": "exam", "notes": None},
        ],
    },
    # Example 7: Course Name Only in Header
    {
        "course_info": {"name": "PHIL 101: Ethics", "semester": "Fall 2024", "semester_start": "2024-08-26"},
        "assignments": [
            {
                "name": "Response Paper 1",
                "due_date": "2024-09-20",
                "due_date_raw": "Sept 20",
                "type": "essay",
                "notes": None,
            },
            {
                "name": "Final Exam",
                "due_date": "2024-12-15",
                "due_date_raw": "Dec 15",
                "type": "exam",
                "notes": "Cumulative",
            },
        ],
    },
    # Example 8: No Spacing / Run-Together Text
    {
        "course_info": {
            "name": "CHEM 201: Organic Chemistry",
            "semester": "Spring 2024",
            "semester_start": "2024-01-08",
        },
        "assignments": [
            {"name": "Lab Report 1", "due_date": "2024-01-29", "due_date_raw": "1/29", "type": "lab", "notes": None},
            {"name": "Exam 1", "due_date": "2024-02-19", "due_date_raw": "2/19", "type": "exam", "notes": None},
        ],
    },
    # Example 9: Noisy Text with Artifacts
    {
        "course_info": {
            "name": "SOC 150: Introduction to Sociology",
            "semester": "Fall 2024",
            "semester_start": "2024-08-28",
        },
        "assignments": [
            {
                "name": "Observation Essay",
                "due_date": "2024-10-01",
                "due_date_raw": "October 1",
                "type": "essay",
                "notes": None,
            },
            {
                "name": "Group Project",
                "due_date": "2024-11-20",
                "due_date_raw": "November 20",
                "type": "project",
                "notes": "Presentation in class",
            },
        ],
    },
    # Example 10: No Date Column, Inline Dates
    {
        "course_info": {
            "name": "ART 110: Drawing Fundamentals",
            "semester": "Spring 2024",
            "semester_start": "2024-01-10",
        },
        "assignments": [
            {
                "name": "Sketchbook Check 1",
                "due_date": "2024-02-05",
                "due_date_raw": "February 5",
                "type": "homework",
                "notes": "Bring to class",
            },
            {
                "name": "Still Life Portfolio",
                "due_date": "2024-03-18",
                "due_date_raw": "March 18",
                "type": "project",
                "notes": "5 drawings minimum",
            },
            {
                "name": "Final Critique",
                "due_date": "2024-05-01",
                "due_date_raw": "May 1",
                "type": "project",
                "notes": None,
            },
        ],
    },
    # Example 11: Multi-Column Table, Compound Entries (from Math 221)
    {
        "course_info": {
            "name": "Math 221: Intro to Linear Algebra",
            "semester": "Spring 2026",
            "semester_start": "2026-01-27",
        },
        "assignments": [
            {
                "name": "Reading Quiz #1 (Syllabus)",
                "due_date": "2026-01-27",
                "due_date_raw": "Tue 1/27",
                "type": "quiz",
                "notes": None,
            },
            {
                "name": "Reading Quiz #2 (1.1 - 1.2)",
                "due_date": "2026-01-29",
                "due_date_raw": "Thu 1/29",
                "type": "quiz",
                "notes": None,
            },
            {
                "name": "HW #1 (1.1 - 1.2)",
                "due_date": "2026-02-05",
                "due_date_raw": "Thu 2/5",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Quiz #1 (1.1 - 1.4)",
                "due_date": "2026-02-10",
                "due_date_raw": "Tue 2/10",
                "type": "quiz",
                "notes": None,
            },
            {
                "name": "Exam #1 (Ch. 1)",
                "due_date": "2026-02-24",
                "due_date_raw": "Tue 2/24",
                "type": "exam",
                "notes": None,
            },
        ],
    },
    # Example 12: Template Placeholder Noise (from ISE101)
    {
        "course_info": {
            "name": "ISE101: Implementing & Troubleshooting Operating Systems",
            "semester": "Term 137",
            "semester_start": "2013-07-09",
        },
        "assignments": [
            {
                "name": "Chapter 1 Homework",
                "due_date": "2013-07-16",
                "due_date_raw": "By the end of the next week",
                "type": "homework",
                "notes": None,
            },
            {
                "name": "Chapter 1 Quiz",
                "due_date": "2013-07-16",
                "due_date_raw": "By the end of the next week",
                "type": "quiz",
                "notes": None,
            },
            {
                "name": "Final Exam",
                "due_date": "2013-09-10",
                "due_date_raw": "10 September 2013",
                "type": "exam",
                "notes": "Oral presentation required",
            },
        ],
    },
    # Example 13: Inline Prose Dates, No Year (from HIST 471)
    {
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
    },
]
