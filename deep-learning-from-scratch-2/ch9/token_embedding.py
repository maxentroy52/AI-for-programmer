# coding: utf-8
import numpy as np

from common.layers import Embedding


class TokenEmbedding:
    """把 token ID 查表转换为向量，并按论文乘以 sqrt(d_model)。

    例如，N=1、T=3、d_model=4 时：
      token_ids (1, 3) = [[5, 2, 5]]
      W          (V, 4) 词表中每个 token 对应一行 4 维向量
      查表结果   (1, 3, 4)

    ID 5 出现两次，因此输出第 0 和第 2 个位置会取 W 的同一行。
    反向传播时，这两个位置的梯度会累加到 W[5]。
    """

    def __init__(self, vocab_size, d_model):
        self.d_model = d_model
        self.scale = np.sqrt(d_model)

        # 初始化方差约为 1/d_model；乘上 scale 后，向量各维的方差约为 1。
        W = (np.random.randn(vocab_size, d_model) / np.sqrt(d_model)).astype('f')
        self.embedding = Embedding(W)
        self.params = self.embedding.params
        self.grads = self.embedding.grads
        self.cache = None

    def forward(self, token_ids):
        """输入 (N, T) 的 token ID，输出 (N, T, d_model) 的向量。"""
        if token_ids.ndim != 2:
            raise ValueError('token_ids must have shape (N, T)')

        self.cache = token_ids.shape
        out = self.embedding.forward(token_ids)
        return out * self.scale

    def backward(self, dout):
        """把向量梯度累加到对应的词向量行；token ID 本身不可求导。"""
        if dout.shape != self.cache + (self.d_model,):
            raise ValueError('dout shape must match the embedding output shape')

        self.embedding.backward(dout * self.scale)
        return None
