
# from importlib.metadata import version
# print("torch version:", version("torch"))
# print("tiktoken version:", version("tiktoken"))
#
# ##-----------------------------------------------
#
# import os
# import requests
# if not os.path.exists("the-verdict.txt"):
#     url = (
#         "https://raw.githubusercontent.com/rasbt/"
#         "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
#         "the-verdict.txt"
#     )
#     file_path = "the-verdict.txt"
#
#     response = requests.get(url, timeout=30)
#     response.raise_for_status()
#     with open(file_path, "wb") as f:
#         f.write(response.content)

##-----------------------------------------------

# with open("the-verdict.txt", "r", encoding='utf-8') as f:
#     raw_text = f.read()


#print("Total number of characters:", len(raw_text))
#print(raw_text[:99])

##-----------------------------------------------
# import re
#
# text = "Hello, world. This, is a test."
# result = re.split(r'([,.]|\s)', text)
#
# print(result)
#
# # Strip whitespace from each item and then filter out any empty strings.
# result = [item for item in result if item.strip()]
# print(result)
#
# text = "Hello, world. Is this-- a test?"
#
# result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
# result = [item.strip() for item in result if item.strip()]
# print(result)



##-----------------------------------------------

# token_raws = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
# tokens = [item.strip() for item in token_raws if item.strip()]
# print(tokens[:30])
# print(len(tokens))

#
# ##-----------------------------------------------
# ## 2.3 Converting tokens into token IDs
# all_words = sorted(set(tokens))
# vocab_size = len(all_words)
# print(vocab_size)
#
# vocab = {token:integer for integer, token in enumerate(all_words)}
#
# for i, item in enumerate(vocab.items()):
#     print(item)
#     if (i >= 50):
#         break
#
# from tokenizer import SimpleTokenizerV1
# tokenizer = SimpleTokenizerV1(vocab)
#
# text = """"It's the last he painted, you know,"
#            Mrs. Gisburn said with pardonable pride."""
# ids = tokenizer.encode(text)
# print(ids)
#
# # We can decode the integers back into text
# t = tokenizer.decode(ids)
# print(t)


##-----------------------------------------------
## 2.4 Adding special context tokens

# It's useful to add some "special" tokens for unknown words and to denote the end of a text

# all_tokens = sorted(list(set(tokens)))
# all_tokens.extend(["<|endoftext|>", "<|unk|>"])
#
# vocab = {token: integer for integer, token in enumerate(all_tokens)}
# print(len(vocab.items()))
#
# for i, item in enumerate(list(vocab.items())[-5:]):
#     print(i, item)
#
# from tokenizer import SimpleTokenizerV2
# tokenizer = SimpleTokenizerV2(vocab)
#
# text1 = "Hello, do you like tea?"
# text2 = "In the sunlit terraces of the palace."
#
# text = " <|endoftext|> ".join((text1, text2))
#
# print(text)
#
# ids = tokenizer.encode(text)
# print(ids)
#
# text = tokenizer.decode(ids)
# print(text)

##-----------------------------------------------
## 2.5 BytePair encoding
## GPT-2 used BytePair encoding (BPE) as its tokenizer
## it allows the model to break down words that
# aren't in its predefined vocabulary into smaller subword units or even individual characters,
# enabling it to handle out-of-vocabulary words

# import tiktoken
# tokenizer_bpe = tiktoken.get_encoding("gpt2")
#
# text = (
#     "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
#      "of someunknownPlace."
# )
#
# token_ids = tokenizer_bpe.encode(text, allowed_special={"<|endoftext|>"})
# print(token_ids)
#
# strs = tokenizer_bpe.decode(token_ids)
# print(strs)

##-----------------------------------------------
# 2.6 Data sampling with a sliding window

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
# import tiktoken
# tokenizer = tiktoken.get_encoding("gpt2")
#
# enc_text = tokenizer.encode(raw_text)
# print(len(enc_text))
#
# # take a segment of the encoded token sequence as a sample
# enc_sample = enc_text[50:]
#
# context_size = 4
# x = enc_sample[:context_size]
# y = enc_sample[1:context_size+1]
#
# print(x)
# print(y)
#
# for i in range(1, context_size+1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#
#     print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))

from data_loader import create_dataloader_v1

# data_loader = create_dataloader_v1(raw_text, batch_size=1, max_len=4, stride=1, shuffle=False)
#
# data_iter = iter(data_loader)
# first_batch = next(data_iter)
# print(first_batch)
#
# second_batch = next(data_iter)
# print(second_batch)

# We can also create batched outputs

# Note that we increase the stride here so that we don't have overlaps between the batches,
# since more overlap could lead to increased overfitting

# dataloader = create_dataloader_v1(raw_text, batch_size=8, max_len = 4, stride = 4, shuffle = False)
#
# data_iter = iter(dataloader)
# inputs, targets = next(data_iter)
#
# print("Inputs:\n", inputs)
# print("Targets:\n", targets)

##-----------------------------------------------
# 2.7  Creating token embeddings

# The data is already almost ready for an LLM
# But lastly let us embed the tokens in a continuous vector representation using an embedding layer
# Usually, these embedding layers are part of the LLM itself and are updated (trained) during model training
import torch
# input_ids = torch.tensor([2,3,5,1])
#
# vocab_size = 6
# output_dim = 3
#
# torch.manual_seed(123)
# embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
# print(embedding_layer.weight)
#
# # An embedding layer is essentially a look-up operation:
# print(embedding_layer(torch.tensor([3])))
# print(embedding_layer(input_ids))

##-----------------------------------------------
# 2.8 Encoding word positions

# Embedding layer convert IDs into identical vector representations
# regardless of where they are located in the input sequence:

# Positional embeddings are combined with the token embedding vector
# to form the input embeddings for a large language model:
max_len = 4
data_loader = create_dataloader_v1(raw_text, batch_size=8, max_len=max_len,
                                   stride=max_len, shuffle=False)
data_iter = iter(data_loader)
inputs, targets = next(data_iter)
print("inputs:", inputs)
print("inputs shape", inputs.shape)

# Token embedding
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
# Look up operation for token embedding
token_embeddings = token_embedding_layer(inputs)
print("token_embeddings shape:", token_embeddings.shape)

# Pos embedding
# 这里注意 一个序列就max_len个位置 所以位置编码行数就是max_len
context_len = max_len
pos_embedding_layer = torch.nn.Embedding(context_len, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_len))
print("pos_embeddings shape:", pos_embeddings.shape)

# Input embedding

input_embeddings = token_embeddings + pos_embeddings
print("input_embeddings shape:", input_embeddings.shape)