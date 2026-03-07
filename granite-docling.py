import time
import base64
from pathlib import Path
from ollama import Client

path = "/workspaces/test/hard.png"
img = base64.b64encode(Path(path).read_bytes()).decode()

client = Client(host='http://host.docker.internal:11434')

start = time.time()
response = client.chat(
    model='ibm/granite-docling:258m',
    messages=[
      {
        'role': 'user',
        # https://huggingface.co/ibm-granite/granite-docling-258M#supported-instructions
        # otsl attempts to find tables and convert it to OTSL (optimised table-structure language)
        'content': '<otsl>',
        'images': [path],
      }
    ],
)

print(response.message.content)
print(f"Took {time.time()-start}")