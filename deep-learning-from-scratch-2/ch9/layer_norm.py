# coding: utf-8
import numpy as np


class LayerNorm:
    """沿最后一个维度（特征维度）进行层归一化。

    以单个 token x=[1, 2, 3, 4] 为例：均值为 2.5，方差为 1.25。
    经过标准化、但还未进行可学习的缩放和平移时，x_hat 约为
    [-1.342, -0.447, 0.447, 1.342]。每个 token 都独立进行归一化。
    """

    def __init__(self, d_model, eps=1e-5):
        self.d_model = d_model
        self.eps = eps

        self.gamma = np.ones(d_model, dtype='f')
        self.beta = np.zeros(d_model, dtype='f')
        self.params = [self.gamma, self.beta]
        self.grads = [np.zeros_like(self.gamma), np.zeros_like(self.beta)]
        self.cache = None

    def forward(self, x):
        # x 的形状为 (N, T, D) 时，mean/var 的形状为 (N, T, 1)。
        # 对每个 token 的 D 个特征归一化，不跨 token 或 batch 计算。
        mean = np.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        var = np.mean(centered ** 2, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = centered * inv_std
        out = x_hat * self.gamma + self.beta

        self.cache = (x_hat, inv_std)
        return out

    def backward(self, dout):
        x_hat, inv_std = self.cache

        reduce_axes = tuple(range(dout.ndim - 1))
        dgamma = np.sum(dout * x_hat, axis=reduce_axes)
        dbeta = np.sum(dout, axis=reduce_axes)

        dx_hat = dout * self.gamma
        # 这是沿最后一个维度进行归一化的简洁梯度公式。
        dx = (inv_std / self.d_model) * (
            self.d_model * dx_hat
            - np.sum(dx_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        )

        self.grads[0][...] = dgamma
        self.grads[1][...] = dbeta
        return dx
