import csv
import json
import os
from pathlib import Path

import pdfplumber

INPUT_PDF_DIR = "input_pdfs/"
OUTPUT_DIR = "out/"


def extract_tables_from_pdf(pdf_path, output_dir):
    results = []
    stem = Path(pdf_path).stem

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()

            for table_num, table in enumerate(tables, start=1):
                if not table or len(table) == 0:
                    continue

                base = f"{stem}_page_{page_num}_table_{table_num}"

                # First row as headers, rest as data
                headers = [c or "" for c in table[0]]
                rows = [[c or "" for c in row] for row in table[1:]]

                # Save CSV
                csv_path = output_dir / f"{base}.csv"
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(headers)
                    writer.writerows(rows)

                # Save JSON
                json_path = output_dir / f"{base}.json"
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {"headers": headers, "rows": rows},
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

                results.append(
                    {
                        "page": page_num,
                        "table": table_num,
                        "rows": len(rows),
                        "cols": len(headers),
                    }
                )
                print(f"  {base}: {len(rows)} rows x {len(headers)} cols")

    return results


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    pdf_files = [f for f in os.listdir(INPUT_PDF_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"No PDFs found in {INPUT_PDF_DIR}")
        return

    for pdf_file in pdf_files:
        pdf_path = os.path.join(INPUT_PDF_DIR, pdf_file)
        print(f"Processing {pdf_file}...")
        results = extract_tables_from_pdf(pdf_path, output_dir)
        if not results:
            print("  No tables found.")
        else:
            total_rows = sum(r["rows"] for r in results)
            print(f"  Found {len(results)} table(s), {total_rows} total data rows.")

    print("Done.")


if __name__ == "__main__":
    main()
