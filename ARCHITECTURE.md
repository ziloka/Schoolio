# granite-docling-ollama.py — Architecture & Approach

This document explains the multi-step pipeline in `granite-docling-ollama.py` for extracting assignment/schedule data from syllabus PDFs.

## Pipeline Overview

```
PDF → Step 1: Find Schedule Pages → Step 1.5: YOLO Table Crop → Step 2: VLM → OTSL → Step 3: LLM → JSON
```

Input: PDF files in `input_pdfs/`
Output: JSON assignment lists + OTSL markup in `out/`

## Step 1: Schedule Page Detection

**Goal:** Identify which pages in the PDF contain the course schedule/calendar.

**How it works:**
1. Extract text from each page using PyMuPDF (`fitz`)
2. Search for schedule keywords: "schedule", "course calendar", "class calendar", "tentative calendar", "course outline"
3. Search for date patterns using regex (named months like "Feb 24" and numeric like "1/27")
4. A page becomes a **schedule start** if it has both a keyword match AND dates
5. Subsequent pages are **schedule continuation** if they have >= `MIN_CONTINUATION_DATES` (default 3) dates
6. The run ends when a page has fewer dates than the threshold

**Key decision:** The keyword y-position is recorded for schedule start pages. This is used in Step 1.5 to only crop tables that appear *below* the keyword on the page (filtering out unrelated tables above).

**Known issues:**
- The date regex can still match some false positives (though it now validates month 1-12, day 1-31, and rejects decimals/phone numbers)
- Pages with many dates in non-schedule content (policies, office hours) can be included as continuations if they have >= 3 dates
- The keyword "schedule" appears in contexts like "office hours schedule" — no disambiguation is done

**Config:**
- `SCHEDULE_KEYWORDS` — list of keywords to search for
- `MIN_CONTINUATION_DATES` — minimum dates for a continuation page (default 3)

## Step 1.5: YOLO Table Cropping

**Goal:** Crop the page image down to just the table region, so the VLM gets a clean focused input.

**How it works:**
1. Render the PDF page at 200 DPI using PyMuPDF
2. Resize the image to fit within 1280px max dimension (YOLO's training resolution)
3. Run YOLO11n document layout model to detect objects (tables, text blocks, figures, etc.)
4. Filter detections: only keep objects classified as `Table` with confidence >= `TABLE_CONFIDENCE` (0.2)
5. On schedule start pages, reject tables whose top edge is above the keyword y-position
6. Merge all kept table boxes into one bounding region with 20px padding
7. Crop the **original full-resolution** image (not the resized one) using scaled-back coordinates
8. If no tables detected, fall back to the full page image

**Key decisions:**
- YOLO runs on **CPU intentionally** — the model is tiny (6.3 GFLOPs, 6 MB) and CUDA triggers cuBLAS errors on some GPUs (notably RTX 4050 Laptop). CPU inference is fast enough and keeps GPU VRAM free for Ollama.
- The image is manually resized before YOLO inference because YOLO was trained at 1280x1280 and odd input dimensions can cause cuBLAS issues.
- Coordinates are scaled back to original image space after inference so cropping happens at full resolution.

**Known issues:**
- **Borderless tables are not detected** — YOLO was trained primarily on tables with visible gridlines. Schedule tables without borders (just text in columns) get 0 table detections, so the full page is sent to the VLM instead.
- `TABLE_CONFIDENCE` is set low (0.2) to catch borderline detections, but this hasn't helped with truly borderless tables.

**Config:**
- `YOLO_REPO` / `YOLO_FILE` — HuggingFace model repo for YOLO11n document layout
- `TABLE_CLASS` — YOLO class name to filter for ("Table")
- `TABLE_CONFIDENCE` — minimum confidence threshold (0.2)
- `CROP_PADDING` — extra pixels around detected table region (20)

## Step 2: VLM Table Extraction (Granite-Docling)

**Goal:** Convert the table image into structured OTSL (Optimised Table Structure Language) markup.

**How it works:**
1. All cropped page images from Steps 1/1.5 are base64-encoded
2. Sent in a single `ollama.chat()` call to `ibm/granite-docling:258m` with prompt `<otsl>`
3. The VLM returns OTSL markup representing the table structure and cell contents
4. OTSL output is saved to `out/{stem}_schedule.otsl`

**Key decisions:**
- All page images are sent in one call (multi-image input) rather than one-per-page, so the model can see context across pages
- Ollama options: `num_gpu=99` (all layers on GPU), `num_batch=1024`, `num_ctx=8192`

**Known issues:**
- When YOLO fails to crop (borderless tables), the VLM receives the full page which includes non-table content. This can confuse the model or produce noisy OTSL.
- The 258M model is small and may struggle with complex table layouts

**Config:**
- `DOCLING_MODEL` — Ollama model name ("ibm/granite-docling:258m")
- `DOCLING_PROMPT` — prompt sent to the model ("<otsl>")
- `OLLAMA_HOST` — Ollama server address ("http://host.docker.internal:11434")

## Step 3: LLM JSON Extraction (Granite4)

**Goal:** Extract structured assignment data from the raw OTSL markup.

**How it works:**
1. The OTSL text from Step 2 is sent to `granite4:350m` with a prompt asking for JSON extraction
2. The LLM is instructed to return only assignment/homework/project/exam/quiz entries with due dates
3. Response is parsed as JSON — handles both array and dict-wrapped-array formats
4. Output saved to `out/{stem}_assignments.json`

**Key decisions:**
- Uses `format="json"` in the Ollama call to force JSON output
- Prompt explicitly says to return `[]` if no assignments found
- Tolerant parsing: if the LLM returns `{"assignments": [...]}` instead of `[...]`, it unwraps automatically

**Known issues:**
- The 350M model sometimes produces malformed JSON or hallucinates assignments
- Quality depends heavily on OTSL quality from Step 2
- Non-graded items (readings, lectures) sometimes leak through despite the prompt

**Config:**
- `EXTRACT_MODEL` — Ollama model name ("granite4:350m")
- `EXTRACT_PROMPT` — system prompt with extraction instructions

## Debug System

**Toggle:** `DEBUG=1` environment variable (default "1" currently, set to "0" to disable)

**Console output:** `[DEBUG]` prefixed messages showing page-by-page decisions

**Log file:** `out/debug.log` — captures everything including full exception tracebacks. Written every run regardless of DEBUG flag.

**Debug images** (only when DEBUG=1):

| File pattern | Step | Shows |
|---|---|---|
| `{stem}_step1_page_selection_page{N}.png` | Step 1 | Why the page was included — keyword boxes (dark blue), date boxes (blue), inclusion reason banner. Labels in right margin with connecting lines. |
| `{stem}_step1.5_yolo_crop_page{N}.png` | Step 1.5 | YOLO detections — kept tables (green), rejected tables (red), other objects (gray), keyword cutoff line (orange). Labels in right margin. |
| `{stem}_step2_vlm_input_page{N}.png` | Step 2 | Exact image sent to Granite-Docling VLM. This is the cropped table region, or full page if no crop. |

All debug images have:
- Faded page content (white overlay) so annotations stand out
- 300px right margin for label badges (white text on colored background)
- Connecting lines from annotations to margin labels
- Legend at bottom-right explaining color coding
- Top banner with step name and summary stats

## File Layout

```
input_pdfs/                          # Input PDFs go here
out/
  {stem}_schedule.otsl               # Raw OTSL from VLM (Step 2 output)
  {stem}_assignments.json            # Final JSON (Step 3 output)
  {stem}_step1_page_selection_page{N}.png    # Debug: page selection
  {stem}_step1.5_yolo_crop_page{N}.png       # Debug: YOLO detections
  {stem}_step2_vlm_input_page{N}.png         # Debug: VLM input image
  debug.log                          # Full debug log with tracebacks
```

## Dependencies

| Package | Used for |
|---|---|
| `pymupdf` (fitz) | PDF text extraction and page rendering |
| `ultralytics` | YOLO11n document layout detection |
| `huggingface_hub` | Downloading YOLO model weights |
| `ollama` | Client for Ollama API (VLM + LLM) |
| `torch` | YOLO inference backend, CUDA detection |
| `Pillow` | Image manipulation, debug annotations |

## Related Docs

- `GPU_TUNING.md` — GPU settings per VRAM tier, Ollama tuning
- `TROUBLESHOOTING.md` — Common errors, driver compatibility, diagnostics
- `TOOL_COMPARISON.md` — Comparison of Granite-Docling vs PaddleOCR vs GLM approaches
