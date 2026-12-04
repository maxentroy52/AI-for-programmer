# coding: utf-8
from ch9.layer_norm import LayerNorm


class AddNorm:
    """先做残差相加，再进行层归一化（Post-Norm）。

    例如：residual=[1, 2, 3, 4]，sublayer_out=[0, 1, 0, -1]。
    先相加得到 [1, 3, 3, 3]，再对这四个特征进行归一化。
    """

    def __init__(self, d_model, eps=1e-5):
        self.layer_norm = LayerNorm(d_model, eps)
        self.params = self.layer_norm.params
        self.grads = self.layer_norm.grads
        self.cache = None

    def forward(self, residual, sublayer_out):
        """将残差输入与子层输出相加，再对结果进行归一化。"""
        if residual.shape != sublayer_out.shape:
            raise ValueError('residual and sublayer_out must have the same shape')

        self.cache = residual.shape
        # 残差路径和子层路径在这里相加。
        return self.layer_norm.forward(residual + sublayer_out)

    def backward(self, dout):
        """按 (residual, sublayer_out) 的顺序返回两个输入的梯度。"""
        if dout.shape != self.cache:
            raise ValueError('dout shape must match the forward input shape')

        dsum = self.layer_norm.backward(dout)
        return dsum, dsum.copy()
