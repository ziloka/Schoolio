import os
import camelot
from pathlib import Path

input_pdf = 'input_pdfs/GES286_Syllabus_Sp26_CKaylor.pdf'
tables = camelot.read_pdf(input_pdf, flavor="hybrid", pages="7")

tables.export("out/" + Path(input_pdf).stem + '.csv', f='csv')
