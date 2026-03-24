from dataclasses import dataclass
from enum import Enum


class FormatType(Enum):
    CLEAN_TABLE = "clean_table"
    MESSY_TABLE = "messy_table"
    BULLETED_LIST = "bulleted_list"
    PROSE_PARAGRAPHS = "prose_paragraphs"
    MIXED = "mixed"


class DateStyle(Enum):
    NUMERIC_SLASH = "MM/DD (e.g., 09/14)"
    MONTH_DAY = "Month DD (e.g., September 14)"
    DAY_MONTH = "DD Month (e.g., 14 September)"
    WEEK_NUMBER = "Week N (e.g., Week 3)"
    INFORMAL = "informal (e.g., Tues Sept 14th, next Thursday)"


class NoiseLevel(Enum):
    NONE = "none"
    LIGHT = "light (headers, footers, page numbers)"
    HEAVY = "heavy (placeholders, artifacts, formatting issues)"


class StructureType(Enum):
    SCHEDULE_ONLY = "schedule_section_only"
    FULL_EXCERPT = "full_syllabus_excerpt"
    EMBEDDED_PROSE = "embedded_in_prose"


@dataclass
class GenerationConfig:
    format_type: FormatType
    date_style: DateStyle
    noise_level: NoiseLevel
    structure_type: StructureType

    @property
    def difficulty(self) -> str:
        score = 0
        if self.format_type in [FormatType.MESSY_TABLE, FormatType.PROSE_PARAGRAPHS, FormatType.MIXED]:
            score += 1
        if self.noise_level == NoiseLevel.HEAVY:
            score += 1
        if self.date_style in [DateStyle.WEEK_NUMBER, DateStyle.INFORMAL]:
            score += 1
        if self.structure_type == StructureType.EMBEDDED_PROSE:
            score += 1

        if score <= 1:
            return "easy"
        elif score <= 2:
            return "medium"
        else:
            return "hard"
