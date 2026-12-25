# 3.6 Extending single-head attention to multi-head attention

# 3.6.1 Stacking multiple single-head attention layers

# The main idea behind multi-head attention is to run the attention mechanism multiple times (in parallel)
# with different, learned linear projections. This allows the model to jointly attend to information
# from different representation subspaces at different positions.

import torch
# from causal_attention import CausalAttention
#
# class MultiHeadAttentionWrapper(torch.nn.Module):
#     def __init__(self, d_in, d_out, context_len, dropout, num_heads, qkv_bias=False):
#         super().__init__()
#
#         self.heads = torch.nn.ModuleList(
#             [ CausalAttention(d_in, d_out, context_len, dropout, qkv_bias)
#               for _ in range(num_heads)]
#         )
#
#     def forward(self, x):
#         return torch.cat([head.forward(x) for head in self.heads], dim=-1)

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

# test_multi_head_attention_wrapper()

# 上面的写法是教学写法
# 因为每个头都做了一次矩阵乘法
# 下面是合并矩阵的写法 这样做一次矩阵乘法 然后split
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_in, d_out, context_len, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # 合并矩阵的写法 得这么判断
        # 上面是d_out * head_num
        assert (d_out % num_heads == 0), \
        "d_out must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out

        # 这里其实矩阵合并了
        # 正常每个头的输出维度是d_out/head_nums
        self.query_layer = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.key_layer = torch.nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value_layer = torch.nn.Linear(d_in, d_out, bias=qkv_bias)

        # This is simply a linear transformation
        # t's a standard convention to use such a projection layer in LLM implementation, but it's not strictly necessary
        self.out_layer = torch.nn.Linear(d_out, d_out)

        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_len, context_len), diagonal=1)
        )
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        # 它这里防御式编程
        # 理论上num_tokens是context_len一定相等
        batch, num_tokens, d_in = x.shape

        # 一次矩阵乘法搞定
        keys = self.key_layer.forward(x)
        values = self.value_layer.forward(x)
        queries = self.query_layer.forward(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        # 这里就是分解矩阵 分解到多头 原来的d_out -> num_heads * head_dim
        keys = keys.view(batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        # 这个操作有点不太好理解 可以参考part3的readme
        # 本质其实是把每一个头的tokens放在一起
        # 以前是一个token的所有头在一起 现在是一个头的所有token在一起
        # 这样的好处是 每一个头的计算可以并行
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        queries = queries.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(-2, -1) # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        # 算完了要转回来 每一个token的head放在一起 之前是一个head的所有token在一起
        # 因为后面还要concatenate 所以必须一个token的所有head在一起
        # 否则 下面无法把一个token下的所有head 拼起来
        context_vecs = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vecs = context_vecs.contiguous().view(batch, num_tokens, self.d_out)

        # Output projection
        context_vecs = self.out_layer.forward(context_vecs)

        return context_vecs

def test_multi_head_attention():
    print("test_multi_head_attention")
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

    batch_size, context_len, d_in = batch.shape
    d_out = 4
    print("batch size %d, context_len %d, d_in %d, d_out" % (batch_size, context_len, d_in))

    mha = MultiHeadAttention(d_in, d_out, context_len, 0.0, 2, qkv_bias=False)
    context_vecs = mha.forward(batch)

    print("context_vecs", context_vecs)
    print("context_vecs.shape", context_vecs.shape)

# test_multi_head_attention()