"""
from importlib.metadata import version
print("torch version:", version("torch"))
print("tiktoken version:", version("tiktoken"))

##-----------------------------------------------

import os
import requests
if not os.path.exists("the-verdict.txt"):
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt"
    )
    file_path = "the-verdict.txt"

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(file_path, "wb") as f:
        f.write(response.content)
"""
##-----------------------------------------------

with open("the-verdict.txt", "r", encoding='utf-8') as f:
    raw_text = f.read()


#print("Total number of characters:", len(raw_text))
#print(raw_text[:99])

##-----------------------------------------------
import re
"""
text = "Hello, world. This, is a test."
result = re.split(r'([,.]|\s)', text)

print(result)

# Strip whitespace from each item and then filter out any empty strings.
result = [item for item in result if item.strip()]
print(result)

text = "Hello, world. Is this-- a test?"

result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
print(result)
"""
##-----------------------------------------------

token_raws = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
tokens = [item.strip() for item in token_raws if item.strip()]
print(tokens[:30])
print(len(tokens))

##-----------------------------------------------
## 2.3 Converting tokens into token IDs
all_words = sorted(set(tokens))
vocab_size = len(all_words)
print(vocab_size)

vocab = {token:integer for integer, token in enumerate(all_words)}

for i, item in enumerate(vocab.items()):
    print(item)
    if (i >= 50):
        break