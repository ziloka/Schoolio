import pdfplumber
from ollama import Client

client = Client(host="http://host.docker.internal:11434")

# Extract text using pypdf
def extract_text_from_pdf(pdf_path):
    text_content = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[7:9]:
            text_content += page.extract_text() + "\n"
    return text_content

# 3. Process and send to Ollama
pdf_file = "./input_pdfs/221-04 Syllabus.pdf"
syllabus_text = extract_text_from_pdf(pdf_file)

try:
    print(f"Got syllabus text, sending to model ")
    response = client.chat(
        model="granite4:350m",
        messages=[{
            'role': 'user',
            'content': f"Here is the syllabus for my Linear Algebra course:\n\n{syllabus_text}\n\n"
                       f"Please extract all assignments, quizzes, and exams along with their due dates "
        }],
        think=False,
        format="json",
        options= {
            "top_p": 0.1,
            "temperature": 0
        }
    )
    print(response['message']['content'])
    print(f"Took {response['total_duration'] * 1e9}s")
except Exception as e:
    print(f"Error communicating with Ollama: {e}")