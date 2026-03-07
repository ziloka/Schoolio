import base64
from pathlib import Path
from ollama import Client

# Pass in the path to the image
# path = input('Please enter the path to the image: ')

path = "/workspaces/test/hard.png"
# You can also pass in base64 encoded image data
img = base64.b64encode(Path(path).read_bytes()).decode()
# or the raw bytes
# img = Path(path).read_bytes()

client = Client(host='http://host.docker.internal:11434')
response = client.chat(
    model="glm-ocr:q8_0",
  # model='granite3.2-vision',
  messages=[
    {
      'role': 'user',
      'content': 'Convert the table into a markdown format. If there are multiple tables, put the other tables underneath the first table that is in markdown format',
      'images': [path],
    }
  ],
)

print(response.message.content)