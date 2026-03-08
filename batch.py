# https://huggingface.co/ibm-granite/granite-docling-258M

# Prerequisites:
# pip install transformers torch pymupdf docling_core
# place PDFs you want to convert into "input_pdfs/" dir

import os
import time
from pathlib import Path
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.document import DocTagsDocument
import fitz  # pymupdf

# Configuration
MODEL_PATH = "ibm-granite/granite-docling-258M"
INPUT_PDF_DIR = "input_pdfs/"
OUTPUT_DIR = "out/"
PROMPT_TEXT = "Convert this page to docling."


def pdf_to_images(pdf_path):
    """Extract page images from a PDF using pymupdf."""
    from PIL import Image
    import io

    doc = fitz.open(pdf_path)
    images = []
    for page_no in range(len(doc)):
        page = doc[page_no]
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append((page_no + 1, img))
    doc.close()
    return images


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Initialize model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16
    ).to(device)

    # 2. Extract pages from PDFs
    pages = []  # Stores (filename, page_number, image_object)

    print("Extracting images from PDFs...")
    for pdf_file in [f for f in os.listdir(INPUT_PDF_DIR) if f.endswith(".pdf")]:
        pdf_path = os.path.join(INPUT_PDF_DIR, pdf_file)
        for page_no, img in pdf_to_images(pdf_path):
            pages.append((pdf_file, page_no, img))

    # 3. Run Inference
    print(f"Running inference on {len(pages)} pages...")
    start_time = time.time()

    for pdf_name, page_no, img in pages:
        chat = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT_TEXT},
        ]}]
        prompt = processor.apply_chat_template(chat, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[img], return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=8192, do_sample=False)

        # Decode only generated tokens (skip the input prompt tokens)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        doctags = processor.decode(generated_ids, skip_special_tokens=False)

        base_fn = f"{pdf_name}_page_{page_no}"

        # Save raw doctags
        with open(Path(OUTPUT_DIR) / f"{base_fn}.dt", "w", encoding="utf-8") as f:
            f.write(doctags)

        # Convert to Markdown
        doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [img])
        doc = DoclingDocument.load_from_doctags(doctags_doc, document_name="Document")
        doc.save_as_markdown(Path(OUTPUT_DIR) / f"{base_fn}.md")

        print(f"  Processed {pdf_name} page {page_no}")

    print(f"Processing complete in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
