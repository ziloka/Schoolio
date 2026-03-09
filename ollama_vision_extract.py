import argparse
import base64
import io
import json
import os
import sys

import pymupdf
from openai import OpenAI

from schedule_detection import find_schedule_pages

DEFAULT_BASE_URL = "http://host.docker.internal:11434/v1"

PROMPT = "Table Recognition:"


def render_page(page, keyword_y=None, dpi=200):
    """Render a PDF page to PNG bytes.

    If keyword_y is set (schedule start page), crop to only the area
    below the keyword so the model focuses on the schedule table.
    """
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")

    if keyword_y is not None:
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        scale = dpi / 72.0
        crop_y = int(keyword_y * scale)
        img = img.crop((0, crop_y, img.width, img.height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

    return img_bytes


def main():
    parser = argparse.ArgumentParser(
        description="Extract graded items from course schedule PDFs using vision models."
    )
    parser.add_argument(
        "--model", default="glm-ocr",
        help="Vision model name (default: glm-ocr)"
    )
    parser.add_argument(
        "--base-url", default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL})"
    )
    parser.add_argument(
        "--api-key", default="ollama",
        help="API key (default: ollama)"
    )
    parser.add_argument(
        "--dpi", type=int, default=200,
        help="Render DPI (default: 200)"
    )
    parser.add_argument(
        "pdf", nargs="?", default=None,
        help="Path to a single PDF (default: process all PDFs in input_pdfs/)"
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    if args.pdf:
        pdf_files = [args.pdf]
    else:
        input_dir = "./input_pdfs"
        pdf_files = [
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.lower().endswith(".pdf")
        ]
        if not pdf_files:
            print(f"No PDFs found in {input_dir}")
            return

    for pdf_file in pdf_files:
        print(f"\nProcessing {pdf_file}...")
        doc = pymupdf.open(pdf_file)
        print(f"  {len(doc)} pages total")

        schedule_pages = find_schedule_pages(doc)
        page_nums = [p["page_no"] + 1 for p in schedule_pages]
        print(f"  Schedule pages: {page_nums} ({len(schedule_pages)} of {len(doc)})")

        if not schedule_pages:
            print("  No schedule pages found.")
            doc.close()
            continue

        # Render each schedule page as an image and send to vision model
        all_results = []
        for page_info in schedule_pages:
            page_no = page_info["page_no"]
            page = doc[page_no]
            keyword_y = page_info.get("keyword_y")

            img_bytes = render_page(page, keyword_y=keyword_y, dpi=args.dpi)
            img_b64 = base64.b64encode(img_bytes).decode()

            crop_note = f", cropped below keyword y={keyword_y:.0f}" if keyword_y else ""
            print(f"  Page {page_no + 1}: {len(img_bytes) // 1024}KB image{crop_note}")
            print(f"    Sending to {args.model}...")

            try:
                response = client.chat.completions.create(
                    model=args.model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {
                                "url": f"data:image/png;base64,{img_b64}"
                            }},
                        ],
                    }],
                    temperature=0,
                    top_p=0,
                )
                content = response.choices[0].message.content
                print(f"    {content}")
                all_results.append(content)
            except Exception as e:
                print(f"    Error: {e}")

        doc.close()

        print(f"\n  Raw results from {len(all_results)} page(s) above.")

    print("\nDone.")


if __name__ == "__main__":
    main()
