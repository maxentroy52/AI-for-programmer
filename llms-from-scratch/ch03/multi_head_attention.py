# 3.6 Extending single-head attention to multi-head attention

# 3.6.1 Stacking multiple single-head attention layers

# The main idea behind multi-head attention is to run the attention mechanism multiple times (in parallel)
# with different, learned linear projections. This allows the model to jointly attend to information
# from different representation subspaces at different positions.

import torch
from causal_attention import CausalAttention

class MultiHeadAttentionWrapper(torch.nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout, num_heads, qkv_bias=False):
        super().__init__()

        self.heads = torch.nn.ModuleList(
            [ CausalAttention(d_in, d_out, context_len, dropout, qkv_bias)
              for _ in range(num_heads)]
        )

    def forward(self, x):
        return torch.cat([head.forward(x) for head in self.heads], dim=-1)

def test_multi_head_attention_wrapper():
    print("test_multi_head_attention_wrapper")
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

    context_len = batch.shape[1]
    d_in = batch.shape[2]
    d_out = 2

    mha = MultiHeadAttentionWrapper(d_in, d_out, context_len, 0, num_heads=2, qkv_bias=False)

    context_vecs = mha.forward(batch)

    print("context_vecs", context_vecs)
    print("context_vecs.shape", context_vecs.shape)

test_multi_head_attention_wrapper()