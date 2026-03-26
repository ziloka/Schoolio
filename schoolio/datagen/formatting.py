import json
from datetime import datetime
from typing import Dict

from schoolio.datagen.config import GenerationConfig


SYSTEM_PROMPT = (
    "You are a precise data extractor. "
    "Extract every graded item from the provided course schedule text using the extract_graded_items tool. "
    "Do not skip any item. Do not add items that are not in the text."
)


def build_generation_prompt(seed_json: Dict, config: GenerationConfig) -> str:
    return f"""You are generating realistic academic syllabus text for a synthetic training dataset.

GROUND TRUTH DATA (do not modify these assignments):
{json.dumps(seed_json, indent=2)}

CRITICAL RULES:
1. Include EXACTLY these assignments - no additions, no omissions
2. Assignment names can be paraphrased slightly but must be recognizable
3. Dates must appear in the document (in the specified style)
4. Notes/details should be included when present
5. Output ONLY the syllabus text - no JSON, no explanations, no markdown code blocks

GENERATION PARAMETERS:
- Document format: {config.format_type.value}
- Date formatting style: {config.date_style.value}
- Noise level: {config.noise_level.value}
- Document structure: {config.structure_type.value}

ADDITIONAL GUIDANCE BY FORMAT:

For "clean_table": Use clear columns with consistent spacing. Headers like "Assignment", "Due Date", "Details".

For "messy_table": Inconsistent spacing, abbreviated headers, some merged cells, alignment issues typical of PDF parsing.

For "bulleted_list": Use bullet points (•, -, *) with inline dates. Vary the bullet style.

For "prose_paragraphs": Write natural flowing paragraphs describing assignments. Embed dates naturally in sentences.

For "mixed": Combine elements - maybe a table for some assignments and prose for others, or a list with explanatory paragraphs.

NOISE GUIDANCE:

For "light": Add realistic headers/footers like page numbers, course code in corner, "Last updated" date.

For "heavy": Include artifacts like:
- Template placeholders ("[Click here to enter text]", "TBD", "See Canvas")
- Repeated headers/footers on each "page"
- Line separators (----, ====, *****)
- Inconsistent formatting within the same document
- Some run-together text or missing spaces (simulating PDF parsing issues)

OUTPUT:
Generate the syllabus text now. Remember: output ONLY the document text, nothing else."""


def format_due_date(iso_date: str) -> str:
    """Convert ISO date to M/DD format (no leading zeros)."""
    dt = datetime.fromisoformat(iso_date)
    return f"{dt.month}/{dt.day}"


def build_example(document: str, seed: Dict, config: GenerationConfig, index: int) -> Dict:
    """Build a training example in messages format."""
    items = [
        {
            "name": a["name"],
            "due_date": format_due_date(a["due_date"]),
            "type": a["type"],
        }
        for a in seed["assignments"]
        if a["due_date"] is not None
    ]

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"### Schedule Text:\n{document}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "extract_graded_items",
                            "arguments": {"items": items},
                        },
                    }
                ],
            },
        ],
        "source": "synthetic",
        "scenario": {
            "index": index,
            "seed_course": seed["course_info"]["name"],
            "semester": seed["course_info"]["semester"],
            "n_items": len(items),
            "difficulty": config.difficulty,
            "format_type": config.format_type.value,
            "date_style": config.date_style.value,
            "noise_level": config.noise_level.value,
            "structure_type": config.structure_type.value,
        },
    }
