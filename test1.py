import time
from paddleocr import PPStructureV3
import fitz # PyMuPDF
import pdfplumber
import numpy as np

layout_engine = PPStructureV3()

def get_table_bboxes(img_array):
    result = layout_engine(img_array)
    table_boxes = []
    for region in result:
        if region['type'] == 'table':
            # Paddle returns [x1, y1, x2, y2]
            table_boxes.append(region['bbox'])
    return table_boxes

def smart_extract(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # 1. Get image for Paddle (300 DPI)
            pix = page.to_image(resolution=300).original
            img = np.array(pix)
            
            # 2. Find table boxes
            bboxes = get_table_bboxes(img)
            
            # 3. Process each detected table area
            for box in bboxes:
                # Scale Paddle pixels back to pdfplumber points
                # (Standard PDF is 72 DPI, so scale factor is 72/300)
                scale = 72 / 300
                crop_box = [b * scale for b in box] # [x1, y1, x2, y2]
                
                # 4. Extract only from that box
                table_area = page.within_bbox(crop_box)
                data = table_area.extract_table()
                print(f"Table found on page {i}: {data[0] if data else 'Empty'}")

start = time.time()
smart_extract("GES286_Syllabus_Sp26_CKaylor.pdf")
print(f"took {time.time() - start}")