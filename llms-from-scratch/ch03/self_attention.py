# 3.4.2 Implementing a compact SelfAttention class

import torch
import torch.nn as nn
from torch.nn.modules import dropout


class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()

        self.W_query = nn.Parameter(torch.randn(d_in, d_out))
        self.W_key = nn.Parameter(torch.randn(d_in, d_out))
        self.W_value = nn.Parameter(torch.randn(d_in, d_out))

    def forward(self, x):
        queries = x @ self.W_query
        keys = x @ self.W_key
        values = x @ self.W_value

        d_k = keys.shape[-1]
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / d_k ** 0.5 , dim=-1)

        context_vec = attn_weights @ values
        return context_vec

class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()

        # We can streamline the implementation above using PyTorch's Linear layers
        # 我说下我的理解 搞成layers的好处 backward方便求导 更新参数 通用
        # qkv理解成一个线性层 做投影 这两个是一回事 我们也可以直接说linear layer做投影 不说qkv

        self.W_query_layer = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key_layer = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value_layer = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query_layer.forward(x)
        keys = self.W_key_layer.forward(x)
        values = self.W_value_layer.forward(x)

        d_k = keys.shape[-1]
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / d_k ** 0.5 , dim=-1)

        context_vec = attn_weights @ values
        return context_vec

def test_self_attn():
    torch.manual_seed(123)
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )

    self_attn_v1 = SelfAttention_v1(3, 2)
    context_vec_v1 = self_attn_v1.forward(inputs)
    print(context_vec_v1)

    torch.manual_seed(789)
    self_attn_v2 = SelfAttention_v2(3, 2)
    context_vec_v2 = self_attn_v2.forward(inputs)
    print(context_vec_v2)

    # different outputs because they use different initial weights
    # for the weight matrices

def test_causal_self_attention():
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )

    torch.manual_seed(789)
    self_attn_v2 = SelfAttention_v2(3, 2)

    queries = self_attn_v2.W_query_layer.forward(inputs)
    keys = self_attn_v2.W_key_layer.forward(inputs)
    attn_scores = queries @ keys.T
    print(attn_scores)

    # 书上讨论两种办法
    # 第一种就是正常操作 拿到attn_weights 然后masked operation
    # 但这么做有问题 又不满足 normalized 要求 即和为1
    # 只能再操作 再normalized
    # 最终不采用这种办法

    # 第二种
    # 拿到attn_scores 直接masked operation
    # 然后normalized(softmax) 但这里需要技巧 masked to -inf
    # 因为如果Masked to 0, softmax归一化的时候 每个值会先算softmax
    # 0的softmax是0.5 用它再算整体归一化的时候 贡献较多
    # 所以只能marked to -inf

    # 上三角变成1 为1的替换成-inf
    context_len = attn_scores.shape[0]
    mask = torch.triu(torch.ones(context_len, context_len), diagonal=1)
    masked_attn_scores = attn_scores.masked_fill(mask.bool(), -torch.inf)

    d_k = keys.shape[-1]
    attn_weights = torch.softmax(masked_attn_scores / d_k**0.5, dim=-1)
    print(attn_weights)

    dropout = nn.Dropout(0.5)
    attn_weights_dropout = dropout(attn_weights)
    print(attn_weights_dropout)

# test_self_attn()
test_causal_self_attention()
