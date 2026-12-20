# 3.5 Hiding future words with causal attention

# In causal attention, the attention weights above the diagonal are masked,
# ensuring that for any given input, the LLM is unable to utilize future tokens
# while calculating the context vectors with the attention weight

# 3.5.1 Applying a causal attention mask

# In this section, we are converting the previous self-attention mechanism into a causal self-attention mechanism
# Causal self-attention ensures that the model's prediction for a certain position in a sequence is only dependent
# on the known outputs at previous positions
# In simpler words, this ensures that each next word prediction should only depend on the preceding words
# To achieve this, for each given token, we mask out the future tokens

# 3.5.3 Implementing a compact causal self-attention class

import torch
import torch.nn as nn

# Attention layer的基本结构其实是三个linear layer
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout, qkv_bias=False):
        super().__init__()

        self.W_query_layer = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key_layer = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value_layer = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.register_buffer('mask', torch.tril(torch.ones(context_len, context_len), diagonal=1))
        self.dropout = nn.Dropout(dropout)  # New

    # 这里支持batch的处理能力
    def forward(self, x):
        batch, num_tokens, d_in = x.shape

        # For inputs where `num_tokens` exceeds `context_length`, this will result in errors
        # in the mask creation further below.
        # In practice, this is not a problem since the LLM (chapters 4-7) ensures that inputs
        # do not exceed `context_length` before reaching this forward method.

        keys = self.W_key_layer.forward(x)
        values = self.W_value_layer.forward(x)
        queries = self.W_query_layer.forward(x)

        # 这里注意 transpose换了写法 只换后两维 第一维是batch不用transpose
        attn_scores = queries @ keys.transpose(-2, -1)
        attn_scores.masked_fill(
            self.mask.bool()[:num_tokens, :num_tokens],
            -torch.inf
        )

        # 缩放的时候 是keys的维度 q and k的维度
        # d_in是input embedding的维度
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        # dropout
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec

def test_causal_attention():
    torch.manual_seed(123)

    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )
    batch = torch.stack((inputs, inputs), dim=0)
    print(batch)
    print(batch.size())

    context_len = batch.shape[1]
    d_in, d_out = 3, 2
    casual_attention = CausalAttention(d_in, d_out, context_len, dropout=0.0)

    context_vec = casual_attention.forward(batch)
    print(context_vec)
    print(context_vec.shape)

# test_causal_attention()