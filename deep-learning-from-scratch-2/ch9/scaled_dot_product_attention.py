# coding: utf-8
import sys
sys.path.append('..')

import numpy as np
from common.layers import Softmax

# Scaled Dot-Product Attention
# 公式：out = softmax(Q K^T / sqrt(d_k) + mask) V
#
# 和 ch8 的 Attention 相比，这里有两处不同：
# 1. 相关性是 Q、K 的矩阵乘，再除以 sqrt(d_k)。点积的方差随 d_k 变大，
#    不缩放的话 softmax 会饱和，梯度接近 0。
# 2. mask 可选。被挡住的位置加上一个很大的负数，softmax 之后权重接近 0。
#    decoder 用它挡住「未来」的 token，后面也可以用它丢掉 padding。
#
# 形状：
#   Q: (N, T_q, d_k)
#   K: (N, T_k, d_k)
#   V: (N, T_k, d_v)
#   mask: 能广播到 (N, T_q, T_k)。True / 1 表示这个位置不能看。None 表示全看。
#   out: (N, T_q, d_v)
#
# 这一层没有可学习参数。Q、K、V 的投影放在后面的 Multi-Head Attention 里。
#
"""
下面这组数是 cross-attention：decoder 有 2 个位置来查询，encoder 有 3 个位置被查。
T_q 和 T_k 可以不同。self-attention 里两者相等，算法一样。
d_k 是 Q、K 共用的特征维，这里取 4，所以 scale = sqrt(4) = 2。d_v 也取 4。

N = 1
T_q = 2
T_k = 3
d_k = 4
d_v = 4

Q = [[[1, 0, 1, 0],     # decoder 位置 0
      [0, 1, 0, 1]]]    # decoder 位置 1
                        # (1, 2, 4)

K = [[[1, 0, 1, 0],     # encoder 位置 0
      [1, 1, 0, 0],     # encoder 位置 1
      [0, 1, 0, 1]]]    # encoder 位置 2
                        # (1, 3, 4)

V = [[[1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 1]]]    # (1, 3, 4)，和 K 同一个时间轴 T_k

K^T = [[[1, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [0, 0, 1]]]     # (1, d_k, T_k) = (1, 4, 3)

raw = Q @ K^T           # (1, T_q, T_k) = (1, 2, 3)
    = [[[2, 1, 0],      # q0·k0 = 1*1 + 0*0 + 1*1 + 0*0 = 2
        [0, 1, 2]]]     # q0·k1 = 1*1 + 0*1 + 1*0 + 0*0 = 1
                        # q0·k2 = 1*0 + 0*1 + 1*0 + 0*1 = 0
                        # q1·k0 = 0，q1·k1 = 1，q1·k2 = 2

score = raw / 2
      = [[[1.0, 0.5, 0.0],
          [0.0, 0.5, 1.0]]]

softmax 按最后一维，也就是每个 query 自己的一行：
  第 0 行 exp = [2.7183, 1.6487, 1.0000]，和 = 5.3670
  a[0] = [2.7183/5.3670, 1.6487/5.3670, 1/5.3670]
a = [[[0.5065, 0.3072, 0.1863],    # 两行之和各自都是 1
      [0.1863, 0.3072, 0.5065]]]   # (1, 2, 3)

out = a @ V                        # (1, T_q, d_v) = (1, 2, 4)
out[0] = 0.5065*[1,0,0,0] + 0.3072*[0,1,0,0] + 0.1863*[0,0,1,1]
       = [0.5065, 0.3072, 0.1863, 0.1863]
out[1] = 0.1863*[1,0,0,0] + 0.3072*[0,1,0,0] + 0.5065*[0,0,1,1]
       = [0.1863, 0.3072, 0.5065, 0.5065]
out = [[[0.5065, 0.3072, 0.1863, 0.1863],
        [0.1863, 0.3072, 0.5065, 0.5065]]]

如果 mask 挡住 encoder 的最后一个位置：mask = [[[False, False, True]]]
score 变成
  [[[1.0, 0.5, -1e9],
    [0.0, 0.5, -1e9]]]
a = [[[0.6225, 0.3775, 0.0000],
      [0.3775, 0.6225, 0.0000]]]   # 第 3 列权重变成 0，前两列重新归一化
out = [[[0.6225, 0.3775, 0.0000, 0.0000],
        [0.3775, 0.6225, 0.0000, 0.0000]]]   # V 的第 3 行不再进入混合
"""
class ScaledDotProductAttention:
    def __init__(self):
        self.params, self.grads = [], []
        self.softmax = Softmax()
        self.cache = None
        self.attention_weight = None

    def forward(self, Q, K, V, mask=None):
        N, T_q, d_k = Q.shape
        T_k = K.shape[1]

        # Q K^T：每个 query 和每个 key 的点积，得到 (N, T_q, T_k)
        # 例：(1, 2, 4) @ (1, 4, 3) = (1, 2, 3)，raw = [[[2, 1, 0], [0, 1, 2]]]
        # 除以 sqrt(d_k)。例：d_k=4，sqrt(4)=2，2/2=1.0，1/2=0.5，0/2=0.0
        scale = np.sqrt(d_k)
        score = np.matmul(Q, K.transpose(0, 2, 1)) / scale

        # mask 里为 True 的位置不参与注意力。
        # 例：mask = [[[False, False, True]]] 时，score 的最后一列变成 -1e9
        # 用一个很大的负数而不是 -inf：一整行都被挡住时，softmax(-inf) 会变成 nan。
        if mask is not None:
            score = np.where(mask, -1e9, score)

        # common.layers.Softmax 只处理二维，并沿 axis=1 归一化。
        # 例：(1, 2, 3) 摊成 (2, 3)，两行各自 softmax 成
        #   [[0.5065, 0.3072, 0.1863],
        #    [0.1863, 0.3072, 0.5065]]
        # 再变回 (1, 2, 3)。每一行加起来是 1。
        score_2d = score.reshape(N * T_q, T_k)
        a = self.softmax.forward(score_2d).reshape(N, T_q, T_k)

        # 用权重把 V 混合起来。out[n, i] = Σ_j a[n, i, j] * V[n, j]
        # 例：a (1, 2, 3) @ V (1, 3, 4) = out (1, 2, 4)
        #   out[0] = 0.5065*[1,0,0,0] + 0.3072*[0,1,0,0] + 0.1863*[0,0,1,1]
        #          = [0.5065, 0.3072, 0.1863, 0.1863]
        out = np.matmul(a, V)

        self.cache = (Q, K, V, scale)
        self.attention_weight = a
        return out

    def backward(self, dout):
        Q, K, V, scale = self.cache
        N, T_q, d_k = Q.shape
        T_k = K.shape[1]

        # out = a @ V
        a = self.attention_weight
        dV = np.matmul(a.transpose(0, 2, 1), dout)
        da = np.matmul(dout, V.transpose(0, 2, 1))

        # a = softmax(score)，mask 是常数，对它没有梯度
        da_2d = da.reshape(N * T_q, T_k)
        dscore = self.softmax.backward(da_2d).reshape(N, T_q, T_k)

        # score = (Q @ K^T) / scale
        dscore /= scale
        dQ = np.matmul(dscore, K)
        dK = np.matmul(dscore.transpose(0, 2, 1), Q)

        return dQ, dK, dV
