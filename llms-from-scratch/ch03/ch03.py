## --------------------------------------------
## 3.1 The problem with modeling long sequences

# Translating a text word by word isn't feasible due to
# the differences in grammatical structures between the source and target languages:

# Prior to the introduction of transformer models,
# encoder-decoder RNNs were commonly used for machine translation tasks

# In this setup, the encoder processes a sequence of tokens from the source language, using a hidden state
# a kind of intermediate layer within the neural network—to generate a condensed representation of
# the entire input sequence:

# 3.2 Capturing data dependencies with attention mechanisms

# Through an attention mechanism, the text-generating decoder segment of the network is capable of
# selectively accessing all input tokens, implying that certain input tokens hold more significance
# than others in the generation of a specific output token:

# Self-attention in transformers is a technique designed to enhance input representations
# by enabling each position in a sequence to engage with and determine the relevance of every other position within the same sequence


# 3.3 Attending to different parts of the input with self-attention
# 3.3.1 A simple self-attention mechanism without trainable weights

import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89], # Your     (x^1)
     [0.55, 0.87, 0.66], # journey  (x^2)
     [0.57, 0.85, 0.64], # starts   (x^3
     [0.22, 0.58, 0.33], # with     (x^4)
     [0.77, 0.25, 0.10], # one      (x^5)
     [0.05, 0.80, 0.55]] # step     (x^6)
)

# query = inputs[1] # 2nd input token is the query
# attn_scores_2 = torch.empty(inputs.shape[0])
#
# for i, x_i in enumerate(inputs):
#     attn_scores_2[i] = torch.dot(x_i, query) # dot product (transpose not necessary here since they are 1-dim vectors)
#
# print("attn_scores_2:", attn_scores_2)
#
# attn_scores_2_tmp = attn_scores_2 / attn_scores_2.sum()
# print("Attention weights:", attn_scores_2_tmp)
# print("Attention weights sum:", attn_scores_2_tmp.sum())
#
# attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
# print("Attention weights:", attn_weights_2)
# print("Attention weights sum:", attn_weights_2.sum())
#
# # 这个看起来更像是遍历所有input token 然后列维度相加 这样可以保持列维度不变
# context_vec2 = torch.zeros(query.shape)
# for i, x_i in enumerate(inputs):
#     context_vec2 += attn_weights_2[i] * x_i
#
# print("context_vec2:", context_vec2)
#
# # 3.3.2 Computing attention weights for all input tokens
# attn_scores = inputs @ inputs.T
# print("attn_scores:", attn_scores)
#
# attn_weights = attn_scores.softmax(dim=-1)
# print("attn_weights:", attn_weights)
#
# all_context_vecs = attn_weights @ inputs
# print("all_context_vecs:", all_context_vecs)

# ------------------------------------------------------
# 3.4 Implementing self-attention with trainable weights
x_2 = inputs[1] # second input element
d_in = inputs.shape[1] # the input embedding size, d=3
d_out = 2 # the output embedding size, d=2

torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)

query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

print("query_2:", query_2)

# As we can see below,
# we successfully projected the 6 input tokens from a 3D onto a 2D embedding space:
keys = inputs @ W_key
values = inputs @ W_value

print("keys.shape:", keys.shape)
print("values.shape:", values.shape)

# n the next step, step 2, we compute the unnormalized attention scores
# by computing the dot product between the query and each key vector

# Since we have 6 inputs, we have 6 attention scores for the given query vector:
attn_scores_2 = query_2 @ keys.T # # All attention scores for given query

# Next, in step 3, we compute the attention weights
# (normalized attention scores that sum up to 1) using the softmax function we used earlier

d_k = keys.shape[1]
print("d_k:", d_k)
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print("attn_weights_2:", attn_weights_2)

# In step 4, we now compute the context vector for input query vector 2:
context_vec_2 = attn_weights_2 @ values
print("context_vec_2", context_vec_2)

# ------------------------------------------------
# 3.4.2 Implementing a compact SelfAttention class