# coding: utf-8
import numpy as np


class PositionwiseFeedForward:
    """逐位置应用的两层前馈网络。

    下面沿用多头注意力例子里的两个向量，说明每个位置怎样经过 FFN。
    多头输出拼接后回到 d_model=4；FFN 的输入和输出维度仍是 4，
    只有中间隐藏层扩展到 d_ff=6。输入有 1 个样本、2 个位置：

      x (1, 2, 4) = [[[1, 0, 1, 0],
                      [0, 1, 0, 1]]]

    为了便于手算，假设：

      W1 (4, 6) = [[1, 0, 0, 0,  1,  1],
                   [0, 1, 0, 0,  1, -1],
                   [0, 0, 1, 0,  1,  1],
                   [0, 0, 0, 1, -1,  1]]
      b1 (6,)   = [0, 0, 0, 0, 0, 0]

      W2 (6, 4) = [[1, 0, 0, 0],
                   [0, 1, 0, 0],
                   [0, 0, 1, 0],
                   [0, 0, 0, 1],
                   [1, 1, 0, 0],
                   [0, 0, 1, 1]]
      b2 (4,)   = [0, 0, 0, 0]

    第 0 个位置 x[0, 0] = [1, 0, 1, 0]：

      hidden_pre = [1, 0, 1, 0] @ W1 + b1
                 = [1, 0, 1, 0, 2, 2]         (6,)
      hidden     = ReLU(hidden_pre)
                 = [1, 0, 1, 0, 2, 2]         (6,)
      out        = hidden @ W2 + b2
                 = [3, 2, 3, 2]               (4,)

    第 1 个位置 x[0, 1] = [0, 1, 0, 1]：

      hidden_pre = [0, 1, 0, 1] @ W1 + b1
                 = [0, 1, 0, 1, 0, 0]         (6,)
      hidden     = ReLU(hidden_pre)
                 = [0, 1, 0, 1, 0, 0]         (6,)
      out        = hidden @ W2 + b2
                 = [0, 1, 0, 1]               (4,)

    所以最终输出为 (1, 2, 4)：
      [[[3, 2, 3, 2],
        [0, 1, 0, 1]]]

    两个位置分别计算，但共享同一组 W1、b1、W2、b2。上面的数值是
    为讲解而选的；实际运行时这些权重会初始化为随机值，并在训练中更新。
    """

    def __init__(self, d_model, d_ff):
        self.d_model = d_model
        self.d_ff = d_ff

        self.W1 = (np.random.randn(d_model, d_ff) * np.sqrt(2.0 / d_model)).astype('f')
        self.b1 = np.zeros(d_ff, dtype='f')
        self.W2 = (np.random.randn(d_ff, d_model) / np.sqrt(d_ff)).astype('f')
        self.b2 = np.zeros(d_model, dtype='f')

        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.grads = [np.zeros_like(param) for param in self.params]
        self.cache = None

    def forward(self, x):
        """输入形状为 (..., d_model)，输出形状与输入相同。"""
        leading_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.d_model)

        # 例如，(1, 2, 4) 会展平为 (2, 4) 以便进行矩阵乘法。
        # 每一行对应一个 token；最后根据 leading_shape 恢复批次和序列维度。
        hidden_pre = np.matmul(x_2d, self.W1) + self.b1
        hidden = np.maximum(0, hidden_pre)
        out = np.matmul(hidden, self.W2) + self.b2

        self.cache = (x_2d, hidden_pre, hidden, leading_shape)
        return out.reshape(*leading_shape, self.d_model)

    def backward(self, dout):
        x_2d, hidden_pre, hidden, leading_shape = self.cache
        dout_2d = dout.reshape(-1, self.d_model)

        # 对 batch 中的所有样本和 token 位置累加参数梯度。
        dW2 = np.matmul(hidden.T, dout_2d)
        db2 = np.sum(dout_2d, axis=0)
        dhidden = np.matmul(dout_2d, self.W2.T)
        dhidden[hidden_pre <= 0] = 0

        dW1 = np.matmul(x_2d.T, dhidden)
        db1 = np.sum(dhidden, axis=0)
        dx = np.matmul(dhidden, self.W1.T)

        self.grads[0][...] = dW1
        self.grads[1][...] = db1
        self.grads[2][...] = dW2
        self.grads[3][...] = db2

        return dx.reshape(*leading_shape, self.d_model)
