# coding: utf-8
import sys
sys.path.append('..')

import numpy as np
from common.layers import Softmax

from ch9.scaled_dot_product_attention import ScaledDotProductAttention

class MultiHeadAttention:
    """
    Multi-Head Attention（Attention Is All You Need, 3.2.2）

    一种实现，三种用法，只是传不同的 Q/K/V/mask：
      1. encoder self-attention:       mha.forward(x, x, x)
      2. decoder masked self-attention: mha.forward(y, y, y, mask=causal_mask)
      3. decoder-encoder cross-attention: mha.forward(y, enc_hs, enc_hs)

    形状：
      Q:    (N, T_q, d_model)
      K, V: (N, T_k, d_model)
      mask: 能广播到 (N, n_heads, T_q, T_k)，True 表示不能看。None 表示全看。
      out:  (N, T_q, d_model)

    参数：
      W_Q, W_K, W_V, W_O: 各 (d_model, d_model)
      d_k = d_model // n_heads

    ============================================================
    数据例子（cross-attention）
    ============================================================
    N = 1, T_q = 2, T_k = 3
    d_model = 4, n_heads = 2, d_k = 2
    为了手算简单，W_Q/W_K/W_V/W_O 用具体的小矩阵，不是随机数。

    输入 X（decoder 的 embedding，2 个位置）：
      X_dec (1, 2, 4) =
        [[[1, 0, 1, 0],     # decoder 位置 0
          [0, 1, 0, 1]]]    # decoder 位置 1

    输入 X（encoder 的 embedding，3 个位置）：
      X_enc (1, 3, 4) =
        [[[1, 0, 0, 1],     # encoder 位置 0
          [0, 1, 1, 0],     # encoder 位置 1
          [1, 1, 0, 0]]]    # encoder 位置 2

    第 1 步：投影（X @ W）

      W_Q (4, 4) =
        [[1, 0, 2, 0],
         [0, 1, 0, 2],
         [1, 1, 0, 0],
         [0, 0, 1, 1]]

      Q_proj = X_dec @ W_Q    (1, 2, 4)
        X_dec[0] = [1, 0, 1, 0]
          Q_proj[0] = 1*[1,0,2,0] + 0*[0,1,0,2] + 1*[1,1,0,0] + 0*[0,0,1,1]
                    = [2, 1, 2, 0]
        X_dec[1] = [0, 1, 0, 1]
          Q_proj[1] = 0*[1,0,2,0] + 1*[0,1,0,2] + 0*[1,1,0,0] + 1*[0,0,1,1]
                    = [0, 1, 1, 3]
        Q_proj =
          [[[2, 1, 2, 0],
            [0, 1, 1, 3]]]

      W_K (4, 4) =
        [[0, 1, 0, 0],
         [1, 0, 0, 1],
         [0, 0, 1, 0],
         [1, 0, 0, 1]]

      K_proj = X_enc @ W_K    (1, 3, 4)
        X_enc[0] = [1, 0, 0, 1]
          K_proj[0] = 1*[0,1,0,0] + 0*[1,0,0,1] + 0*[0,0,1,0] + 1*[1,0,0,1]
                    = [0, 1, 0, 0] + [0, 0, 0, 0] + [0, 0, 0, 0] + [1, 0, 0, 1]
                    = [1, 1, 0, 1]
        X_enc[1] = [0, 1, 1, 0]
          K_proj[1] = 0*[0,1,0,0] + 1*[1,0,0,1] + 1*[0,0,1,0] + 0*[1,0,0,1]
                    = [0, 0, 0, 0] + [1, 0, 0, 1] + [0, 0, 1, 0] + [0, 0, 0, 0]
                    = [1, 0, 1, 1]
        X_enc[2] = [1, 1, 0, 0]
          K_proj[2] = 1*[0,1,0,0] + 1*[1,0,0,1] + 0*[0,0,1,0] + 0*[1,0,0,1]
                    = [0, 1, 0, 0] + [1, 0, 0, 1] + [0, 0, 0, 0] + [0, 0, 0, 0]
                    = [1, 1, 0, 1]
        K_proj =
          [[[1, 1, 0, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 1]]]

      W_V (4, 4) =
        [[1, 0, 1, 0],
         [0, 1, 0, 1],
         [1, 0, 0, 0],
         [0, 1, 0, 0]]

      V_proj = X_enc @ W_V    (1, 3, 4)
        X_enc[0] = [1, 0, 0, 1]
          V_proj[0] = 1*[1,0,1,0] + 0*[0,1,0,1] + 0*[1,0,0,0] + 1*[0,1,0,0]
                    = [1, 0, 1, 0] + [0, 1, 0, 0]
                    = [1, 1, 1, 0]
        X_enc[1] = [0, 1, 1, 0]
          V_proj[1] = 0*[1,0,1,0] + 1*[0,1,0,1] + 1*[1,0,0,0] + 0*[0,1,0,0]
                    = [0, 1, 0, 1] + [1, 0, 0, 0]
                    = [1, 1, 0, 1]
        X_enc[2] = [1, 1, 0, 0]
          V_proj[2] = 1*[1,0,1,0] + 1*[0,1,0,1] + 0*[1,0,0,0] + 0*[0,1,0,0]
                    = [1, 0, 1, 0] + [0, 1, 0, 1]
                    = [1, 1, 1, 1]
        V_proj =
          [[[1, 1, 1, 0],
            [1, 1, 0, 1],
            [1, 1, 1, 1]]]

    第 2 步：拆头（n_heads=2, d_k=2）

      Q_heads (1, 2, 2, 2)：
        Q_heads[:, 0] = Q_proj[..., :2] = [[[2, 1],
                                            [0, 1]]]    # head 0
        Q_heads[:, 1] = Q_proj[..., 2:] = [[[2, 0],
                                            [1, 3]]]    # head 1

      K_heads (1, 2, 3, 2)：
        K_heads[:, 0] = K_proj[..., :2] = [[[1, 1],
                                            [1, 0],
                                            [1, 1]]]    # head 0
        K_heads[:, 1] = K_proj[..., 2:] = [[[0, 1],
                                            [1, 1],
                                            [0, 1]]]    # head 1

      V_heads (1, 2, 3, 2)：
        V_heads[:, 0] = V_proj[..., :2] = [[[1, 1],
                                            [1, 1],
                                            [1, 1]]]    # head 0
        V_heads[:, 1] = V_proj[..., 2:] = [[[1, 0],
                                            [0, 1],
                                            [1, 1]]]    # head 1

    第 3 步：head 0 算 attention（d_k=2, sqrt(2) ≈ 1.414）
      Q0 = [[[2, 1],
             [0, 1]]]     (1, 2, 2)
      K0 = [[[1, 1],
             [1, 0],
             [1, 1]]]     (1, 3, 2)
      V0 = [[[1, 1],
             [1, 1],
             [1, 1]]]     (1, 3, 2)

      K0^T (1, 2, 3) = [[[1, 1, 1],
                         [1, 0, 1]]]

      s0 = Q0 @ K0^T / sqrt(2)    (1, 2, 3)
        Q0 @ K0^T =
          [[[2*1+1*1, 2*1+1*0, 2*1+1*1],     # q0 · k0, k1, k2
            [0*1+1*1, 0*1+1*0, 0*1+1*1]]]    # q1
          = [[[3, 2, 3],
              [1, 0, 1]]]
        s0 = [[[2.121, 1.414, 2.121],
               [0.707, 0.000, 0.707]]]

      a0 = softmax(s0) =
        a0[0] = softmax([2.121, 1.414, 2.121])
              = [0.409, 0.182, 0.409]
        a0[1] = softmax([0.707, 0.000, 0.707])
              = [0.376, 0.248, 0.376]
        a0 = [[[0.409, 0.182, 0.409],
               [0.376, 0.248, 0.376]]]

      out0 = a0 @ V0 =    (1, 2, 2)
        out0[0] = 0.409*[1,1] + 0.182*[1,1] + 0.409*[1,1] = [1, 1]
        out0[1] = 0.376*[1,1] + 0.248*[1,1] + 0.376*[1,1] = [1, 1]
        out0 = [[[1, 1],
                 [1, 1]]]

    第 4 步：head 1 算 attention
      Q1 = [[[2, 0],
             [1, 3]]]     (1, 2, 2)
      K1 = [[[0, 1],
             [1, 1],
             [0, 1]]]     (1, 3, 2)
      V1 = [[[1, 0],
             [0, 1],
             [1, 1]]]     (1, 3, 2)

      K1^T (1, 2, 3) = [[[0, 1, 0],
                         [1, 1, 1]]]

      s1 = Q1 @ K1^T / sqrt(2)    (1, 2, 3)
        Q1 @ K1^T =
          [[[2*0+0*1, 2*1+0*1, 2*0+0*1],
            [1*0+3*1, 1*1+3*1, 1*0+3*1]]]
          = [[[0, 2, 0],
              [3, 4, 3]]]
        s1 = [[[0.000, 1.414, 0.000],
               [2.121, 2.828, 2.121]]]

      a1 = softmax(s1) =
        a1[0] = softmax([0, 1.414, 0]) = [0.212, 0.576, 0.212]
        a1[1] = softmax([2.121, 2.828, 2.121])
              = [0.240, 0.520, 0.240]
        a1 = [[[0.212, 0.576, 0.212],
               [0.240, 0.520, 0.240]]]

      out1 = a1 @ V1 =    (1, 2, 2)
        out1[0] = 0.212*[1,0] + 0.576*[0,1] + 0.212*[1,1]
                = [0.212, 0] + [0, 0.576] + [0.212, 0.212]
                = [0.424, 0.788]
        out1[1] = 0.240*[1,0] + 0.520*[0,1] + 0.240*[1,1]
                = [0.240, 0] + [0, 0.520] + [0.240, 0.240]
                = [0.480, 0.760]
        out1 = [[[0.424, 0.788],
                 [0.480, 0.760]]]

    第 5 步：拼头
      stack([out0, out1], axis=1) → (1, 2, 2, 2)
        [[[[1, 1], [0.424, 0.788]],       # 位置 0：head0, head1
          [[1, 1], [0.480, 0.760]]]]      # 位置 1：head0, head1

      _combine_heads（transpose + reshape）→ out_concat (1, 2, 4)
        [[[1, 1, 0.424, 0.788],
          [1, 1, 0.480, 0.760]]]

    第 6 步：输出投影 out = out_concat @ W_O
      W_O (4, 4) =
        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 1, 0],
         [0, 0, 0, 1]]

      out = out_concat @ W_O = out_concat    (1, 2, 4)
        [[[1, 1, 0.424, 0.788],
          [1, 1, 0.480, 0.760]]]

    最终输出 out (1, 2, 4)：
      [[[1, 1, 0.424, 0.788],
        [1, 1, 0.480, 0.760]]]
    """

    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        rn = np.random.randn

        self.W_Q = (rn(d_model, d_model) / np.sqrt(d_model)).astype('f')
        self.W_K = (rn(d_model, d_model) / np.sqrt(d_model)).astype('f')
        self.W_V = (rn(d_model, d_model) / np.sqrt(d_model)).astype('f')
        self.W_O = (rn(d_model, d_model) / np.sqrt(d_model)).astype('f')

        self.params = [self.W_Q, self.W_K, self.W_V, self.W_O]
        self.grads = [np.zeros_like(self.W_Q), np.zeros_like(self.W_K),
                      np.zeros_like(self.W_V), np.zeros_like(self.W_O)]

        self.attention_layers = [ScaledDotProductAttention() for _ in range(n_heads)]

        self.cache = None
        self.attention_weights = None

    def _split_heads(self, x):
        # (N, T, d_model) → (N, n_heads, T, d_k)
        N, T, _ = x.shape
        x = x.reshape(N, T, self.n_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)

    def _combine_heads(self, x):
        # (N, n_heads, T, d_k) → (N, T, d_model)
        N, n_heads, T, d_k = x.shape
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(N, T, n_heads * d_k)

    def forward(self, Q, K, V, mask=None):
        N, T_q, _ = Q.shape
        T_k = K.shape[1]

        # 1. 投影
        #    X_dec (1,2,4) @ W_Q (4,4) = Q_proj (1,2,4)
        #    X_enc (1,3,4) @ W_K (4,4) = K_proj (1,3,4)
        #    X_enc (1,3,4) @ W_V (4,4) = V_proj (1,3,4)
        Q_proj = np.matmul(Q, self.W_Q)
        K_proj = np.matmul(K, self.W_K)
        V_proj = np.matmul(V, self.W_V)

        # 2. 拆头
        #    Q_proj (1,2,4) → Q_heads (1,2,2,2)
        #    Q_heads[:, 0] = head 0 的 Q = [[[2,1],[0,1]]]
        #    Q_heads[:, 1] = head 1 的 Q = [[[2,0],[1,3]]]
        Q_heads = self._split_heads(Q_proj)
        K_heads = self._split_heads(K_proj)
        V_heads = self._split_heads(V_proj)

        # 3. 每个头独立算 attention
        #    head 0: ScaledDotProductAttention(Q0, K0, V0) → out0 = [[[1,1],[1,1]]]
        #    head 1: ScaledDotProductAttention(Q1, K1, V1) → out1 = [[[0.424,0.788],[0.480,0.760]]]
        outs = []
        self.attention_weights = []
        for h in range(self.n_heads):
            out_h = self.attention_layers[h].forward(
                Q_heads[:, h], K_heads[:, h], V_heads[:, h], mask
            )
            outs.append(out_h)
            self.attention_weights.append(self.attention_layers[h].attention_weight)

        # 4. 拼头
        #    stack([out0, out1], axis=1) → (1,2,2,2)
        #    _combine_heads → out_concat (1,2,4) = [[[1,1,0.424,0.788],[1,1,0.480,0.760]]]
        out = np.stack(outs, axis=1)
        out = self._combine_heads(out)

        # 5. 输出投影
        #    out (1,2,4) @ W_O (4,4) = out (1,2,4)
        out = np.matmul(out, self.W_O)

        self.cache = (Q, K, V, Q_heads, K_heads, V_heads, outs)
        return out

    def backward(self, dout):
        Q, K, V, Q_heads, K_heads, V_heads, outs = self.cache
        N, T_q, _ = Q.shape
        T_k = K.shape[1]

        # 1. 输出投影 backward：out = concat @ W_O
        #    dW_O = concat^T @ dout
        #    d_concat = dout @ W_O^T
        out_concat = self._combine_heads(np.stack(outs, axis=1))
        self.grads[3][...] = np.matmul(
            out_concat.reshape(N * T_q, self.d_model).T,
            dout.reshape(N * T_q, self.d_model)
        )
        d_concat = np.matmul(dout, self.W_O.T)

        # 2. 拆头
        d_heads = self._split_heads(d_concat)

        # 3. 每个头 backward
        dQ_heads = np.empty_like(Q_heads)
        dK_heads = np.empty_like(K_heads)
        dV_heads = np.empty_like(V_heads)

        for h in range(self.n_heads):
            dQ_h, dK_h, dV_h = self.attention_layers[h].backward(d_heads[:, h])
            dQ_heads[:, h] = dQ_h
            dK_heads[:, h] = dK_h
            dV_heads[:, h] = dV_h

        # 4. 拼头
        dQ_proj = self._combine_heads(dQ_heads)
        dK_proj = self._combine_heads(dK_heads)
        dV_proj = self._combine_heads(dV_heads)

        # 5. 输入投影 backward：Q_proj = Q @ W_Q
        #    dW_Q = Q^T @ dQ_proj
        #    dQ   = dQ_proj @ W_Q^T
        Q_2d = Q.reshape(N * T_q, self.d_model)
        K_2d = K.reshape(N * T_k, self.d_model)
        V_2d = V.reshape(N * T_k, self.d_model)

        dQ_proj_2d = dQ_proj.reshape(N * T_q, self.d_model)
        dK_proj_2d = dK_proj.reshape(N * T_k, self.d_model)
        dV_proj_2d = dV_proj.reshape(N * T_k, self.d_model)

        self.grads[0][...] = np.matmul(Q_2d.T, dQ_proj_2d)
        self.grads[1][...] = np.matmul(K_2d.T, dK_proj_2d)
        self.grads[2][...] = np.matmul(V_2d.T, dV_proj_2d)

        dQ = np.matmul(dQ_proj, self.W_Q.T)
        dK = np.matmul(dK_proj, self.W_K.T)
        dV = np.matmul(dV_proj, self.W_V.T)

        return dQ, dK, dV