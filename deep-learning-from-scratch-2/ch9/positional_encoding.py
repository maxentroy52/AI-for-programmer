# coding: utf-8
import numpy as np


class PositionalEncoding:
    """将固定的正弦/余弦位置向量加到 token 向量上。

    Transformer 的 self-attention 本身不区分序列顺序，因此要把位置信息
    加进每个 token 的表示。位置编码没有可学习参数，反向传播时梯度原样通过。

    例如 d_model=4 时：
      PE(0) = [sin(0), cos(0), sin(0),    cos(0)]
            = [0,      1,      0,          1]
      PE(1) ≈ [sin(1), cos(1), sin(0.01), cos(0.01)]
            ≈ [0.8415, 0.5403, 0.0100,    1.0000]

    若两个 token 向量为 x (1, 2, 4) = [[[1, 0, 1, 0], [0, 1, 0, 1]]]，
    相加后约为：
      [[[1.0000, 1.0000, 1.0000, 1.0000],
        [0.8415, 1.5403, 0.0100, 2.0000]]]
    """

    def __init__(self, d_model, max_len=5000):
        self.d_model = d_model
        self.max_len = max_len

        positions = np.arange(max_len, dtype='f').reshape(max_len, 1)
        div_term = np.exp(
            np.arange(0, d_model, 2, dtype='f') * (-np.log(10000.0) / d_model)
        )

        encoding = np.zeros((max_len, d_model), dtype='f')
        encoding[:, 0::2] = np.sin(positions * div_term)
        # d_model 为奇数时，奇数维比偶数维少一列，因此截断 div_term。
        encoding[:, 1::2] = np.cos(positions * div_term[:encoding[:, 1::2].shape[1]])

        # 增加 batch 轴，便于和 (N, T, D) 输入广播相加。
        self.encoding = encoding.reshape(1, max_len, d_model)
        self.params, self.grads = [], []
        self.cache = None

    def forward(self, x):
        """输入和输出均为 (N, T, d_model)。"""
        if x.ndim != 3 or x.shape[2] != self.d_model:
            raise ValueError('x must have shape (N, T, d_model)')

        T = x.shape[1]
        if T > self.max_len:
            raise ValueError('sequence length exceeds max_len')

        self.cache = x.shape
        # 位置 0 到 T-1 的编码会广播到 batch 中的每个样本。
        return x + self.encoding[:, :T, :]

    def backward(self, dout):
        """位置编码是固定常量，输入梯度直接传回。"""
        if dout.shape != self.cache:
            raise ValueError('dout shape must match the forward input shape')
        return dout
