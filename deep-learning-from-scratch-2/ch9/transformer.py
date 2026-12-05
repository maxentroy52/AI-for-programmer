# coding: utf-8
import numpy as np

from ch9.add_norm import AddNorm
from ch9.multi_head_attention import MultiHeadAttention
from ch9.positional_encoding import PositionalEncoding
from ch9.positionwise_feed_forward import PositionwiseFeedForward
from ch9.token_embedding import TokenEmbedding
from common.base_model import BaseModel
from common.time_layers import TimeAffine, TimeSoftmaxWithLoss


class TransformerEncoderBlock:
    """一个 Transformer encoder block：self-attention 和 FFN 各带残差归一化。"""

    def __init__(self, d_model, n_heads, d_ff, eps=1e-5):
        """初始化一个 encoder block。

        参数：
          d_model: token 表示维度；例如 4。
          n_heads: 注意力头数；例如 2，此时每个头的维度是 4/2=2。
          d_ff: FFN 中间层维度；例如 6，FFN 的输入/输出仍是 4 维。
          eps: LayerNorm 防止除以零的小常数，通常保持默认值。

        例：TransformerEncoderBlock(4, 2, 6) 创建一个 4 维、2 头的 block。
        """
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.attention_add_norm = AddNorm(d_model, eps)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.feed_forward_add_norm = AddNorm(d_model, eps)

        layers = [
            self.self_attention,
            self.attention_add_norm,
            self.feed_forward,
            self.feed_forward_add_norm,
        ]
        self.params, self.grads = [], []
        for layer in layers:
            self.params += layer.params
            self.grads += layer.grads

    def forward(self, x, src_mask=None):
        """对 encoder 序列做 self-attention 和逐位置 FFN。

        参数：
          x: encoder 当前表示，形状 (N, T_src, d_model)。
             例：N=1、T_src=3、d_model=4 时，x.shape=(1, 3, 4)。
          src_mask: 可选的源序列 mask；True 表示对应 key 位置不能被查看。
             例：shape=(1, 1, 3) 可屏蔽一个 batch 中第 3 个 key。

        返回：与 x 同形状的更新后表示，例如仍为 (1, 3, 4)。
        """
        # x: (N, T_src, D)。Q、K、V 都来自 encoder 当前表示。
        attention_out = self.self_attention.forward(x, x, x, mask=src_mask)
        x = self.attention_add_norm.forward(x, attention_out)

        # FFN 逐位置处理，位置之间不在这一层互相混合。
        feed_forward_out = self.feed_forward.forward(x)
        out = self.feed_forward_add_norm.forward(x, feed_forward_out)
        return out

    def backward(self, dout):
        # 先反传 FFN 子层，再反传 self-attention 子层。
        d_residual, d_feed_forward_out = self.feed_forward_add_norm.backward(dout)
        d_feed_forward_input = self.feed_forward.backward(d_feed_forward_out)
        dx = d_residual + d_feed_forward_input

        d_residual, d_attention_out = self.attention_add_norm.backward(dx)
        dQ, dK, dV = self.self_attention.backward(d_attention_out)

        # self-attention 的 Q/K/V 都来自同一个 x，三条梯度路径要相加。
        return d_residual + dQ + dK + dV


class TransformerDecoderBlock:
    """一个 Transformer decoder block：masked self-attn、cross-attn、FFN。"""

    def __init__(self, d_model, n_heads, d_ff, eps=1e-5):
        """初始化一个 decoder block。

        参数：
          d_model: decoder 和 encoder 表示维度；例如 4。
          n_heads: self/cross-attention 的头数；例如 2，每头维度为 2。
          d_ff: FFN 中间层维度；例如 6，FFN 输出仍为 d_model=4。
          eps: 三个 AddNorm 中 LayerNorm 使用的小常数，默认 1e-5。

        例：TransformerDecoderBlock(4, 2, 6) 中，decoder 和 encoder
        的 token 表示都是 4 维，每个注意力头是 2 维，FFN 中间表示为 6 维。
        """
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.self_attention_add_norm = AddNorm(d_model, eps)

        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.cross_attention_add_norm = AddNorm(d_model, eps)

        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.feed_forward_add_norm = AddNorm(d_model, eps)

        layers = [
            self.self_attention,
            self.self_attention_add_norm,
            self.cross_attention,
            self.cross_attention_add_norm,
            self.feed_forward,
            self.feed_forward_add_norm,
        ]
        self.params, self.grads = [], []
        for layer in layers:
            self.params += layer.params
            self.grads += layer.grads

    def forward(self, x, enc_hs, tgt_mask=None, src_mask=None):
        """运行 masked self-attention、cross-attention 和 FFN。

        参数：
          x: decoder 当前表示，形状 (N, T_tgt, d_model)。
             例：N=1、T_tgt=2、d_model=4，则 x.shape=(1, 2, 4)。
          enc_hs: encoder 输出，形状 (N, T_src, d_model)。
             例：三个源位置时 enc_hs.shape=(1, 3, 4)。
          tgt_mask: 目标端因果 mask，True 表示屏蔽未来位置。
             例：T_tgt=2 时为 [[False, True], [False, False]]。
          src_mask: 可选的源端 mask，True 表示 cross-attention 不能查看该 key。

        返回 decoder 表示，形状与 x 相同，例如 (1, 2, 4)。
        """
        # 第一步：decoder self-attention 只能看当前位置和之前的位置。
        self_attention_out = self.self_attention.forward(
            x, x, x, mask=tgt_mask
        )
        x = self.self_attention_add_norm.forward(x, self_attention_out)

        # 第二步：decoder 的 query 查询 encoder 的 key/value。
        cross_attention_out = self.cross_attention.forward(
            x, enc_hs, enc_hs, mask=src_mask
        )
        x = self.cross_attention_add_norm.forward(x, cross_attention_out)

        # 第三步：逐位置前馈网络。
        feed_forward_out = self.feed_forward.forward(x)
        out = self.feed_forward_add_norm.forward(x, feed_forward_out)
        return out

    def backward(self, dout):
        # 反传 FFN。
        d_residual, d_feed_forward_out = self.feed_forward_add_norm.backward(dout)
        d_feed_forward_input = self.feed_forward.backward(d_feed_forward_out)
        dx = d_residual + d_feed_forward_input

        # 反传 cross-attention。K/V 都来自 encoder，因此相加后传回 encoder。
        d_residual, d_cross_attention_out = self.cross_attention_add_norm.backward(dx)
        dQ, dK, dV = self.cross_attention.backward(d_cross_attention_out)
        dx = d_residual + dQ
        denc_hs = dK + dV

        # 反传 masked self-attention。Q/K/V 都来自同一个 decoder 表示。
        d_residual, d_self_attention_out = self.self_attention_add_norm.backward(dx)
        dQ, dK, dV = self.self_attention.backward(d_self_attention_out)
        dx = d_residual + dQ + dK + dV

        return dx, denc_hs


class TransformerEncoder:
    """带 token embedding、位置编码和可堆叠 encoder blocks 的编码器。"""

    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers,
                 max_len=5000, eps=1e-5):
        """创建 token embedding、位置编码和多层 encoder。

        参数：
          vocab_size: 字符词表大小；date.txt 的词表由 sequence.get_vocab() 提供。
          d_model: 每个 token 的表示维度，例如 4。
          n_heads: 每个 block 的注意力头数，例如 2。
          d_ff: 每个 block 的 FFN 中间维度，例如 6。
          num_layers: 堆叠的 encoder block 数，例如 2；每层参数各自独立。
          max_len: 位置编码预先生成的最大序列长度，例如 64。
          eps: LayerNorm 使用的小常数。

        例：TransformerEncoder(30, 4, 2, 6, 2, max_len=64)。
        """
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, max_len)
        self.layers = [
            TransformerEncoderBlock(d_model, n_heads, d_ff, eps)
            for _ in range(num_layers)
        ]

        self.params, self.grads = [], []
        self.params += self.token_embedding.params
        self.grads += self.token_embedding.grads
        for layer in self.layers:
            self.params += layer.params
            self.grads += layer.grads

    def forward(self, xs, src_mask=None):
        """把 token ID 序列编码为上下文表示。

        参数：
          xs: 整数 token ID，形状 (N, T_src)。例：[[5, 2, 8]]，形状 (1, 3)。
          src_mask: 可选源端 mask；形状需能广播到每个注意力头的分数矩阵。

        返回：encoder 输出，例：输入 (1, 3)、d_model=4 时输出 (1, 3, 4)。
        """
        # 例：token ID (N, T_src) -> 向量 (N, T_src, d_model)。
        x = self.token_embedding.forward(xs)
        x = self.position_encoding.forward(x)

        # 每个 block 有各自的参数；layers 列表按顺序逐层堆叠。
        for layer in self.layers:
            x = layer.forward(x, src_mask)
        return x

    def backward(self, dhs):
        dx = dhs
        for layer in reversed(self.layers):
            dx = layer.backward(dx)

        dx = self.position_encoding.backward(dx)
        self.token_embedding.backward(dx)
        return None


class TransformerDecoder:
    """带 causal mask 和 cross-attention 的可堆叠 decoder。"""

    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers,
                 max_len=5000, eps=1e-5):
        """创建 token embedding、位置编码和多层 decoder。

        参数：
          vocab_size: 目标端 token 词表大小，例如 30 个字符。
          d_model: token embedding 和 decoder 表示维度，例如 4。
          n_heads: 每个注意力层的头数，例如 2。
          d_ff: 每个 FFN 的中间层维度，例如 6。
          num_layers: decoder block 堆叠数量，例如 2；各层参数独立。
          max_len: 位置编码支持的最大目标长度，例如 64。
          eps: LayerNorm 使用的小常数，默认 1e-5。

        每个 block 含 masked self-attn、cross-attn 和 FFN。
        例：TransformerDecoder(30, 4, 2, 6, 2, max_len=64)。
        """
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, max_len)
        self.layers = [
            TransformerDecoderBlock(d_model, n_heads, d_ff, eps)
            for _ in range(num_layers)
        ]

        self.params, self.grads = [], []
        self.params += self.token_embedding.params
        self.grads += self.token_embedding.grads
        for layer in self.layers:
            self.params += layer.params
            self.grads += layer.grads

    @staticmethod
    def _causal_mask(T):
        """生成长度为 T 的因果 mask，True 表示屏蔽未来位置。

        参数：T 是当前 decoder 前缀长度。例：T=3。
        返回：
          [[False, True,  True ],
           [False, False, True ],
           [False, False, False]]
        第 0 个位置只能看自己，第 2 个位置可以看 0、1、2。
        """
        # True 表示屏蔽：位置 i 不得查看任何 j > i 的未来位置。
        return np.triu(np.ones((T, T), dtype=bool), k=1)

    def forward(self, ts, enc_hs, src_mask=None):
        """将目标端 token 前缀与 encoder 输出融合。

        参数：
          ts: decoder 输入 token ID，形状 (N, T_tgt)。
              例：[[id('_'), id('2')]]，形状 (1, 2)。
          enc_hs: encoder 输出，例：形状 (1, 3, 4)。
          src_mask: 可选源端 mask，供每层 cross-attention 使用；True 屏蔽对应 key。
              例：shape=(1, 1, 3) 可屏蔽唯一样本的第 3 个源位置。

        返回 decoder 隐藏表示，形状 (N, T_tgt, d_model)，例 (1, 2, 4)。
        目标端因果 mask 根据 T_tgt 自动生成。
        """
        T = ts.shape[1]
        tgt_mask = self._causal_mask(T)

        # 训练时 ts 是 teacher-forcing 输入；生成时它是当前已生成的前缀。
        x = self.token_embedding.forward(ts)
        x = self.position_encoding.forward(x)
        for layer in self.layers:
            x = layer.forward(x, enc_hs, tgt_mask, src_mask)
        return x

    def backward(self, dhs):
        dx = dhs
        denc_hs = None
        for layer in reversed(self.layers):
            dx, denc = layer.backward(dx)
            if denc_hs is None:
                denc_hs = denc
            else:
                denc_hs += denc

        dx = self.position_encoding.backward(dx)
        self.token_embedding.backward(dx)
        return denc_hs


class Transformer(BaseModel):
    """用于字符级序列转换的完整 Transformer encoder-decoder。"""

    def __init__(self, vocab_size, d_model=64, n_heads=4, d_ff=128,
                 num_layers=2, max_len=5000, eps=1e-5):
        """初始化完整的字符级 Transformer encoder-decoder。

        参数：
          vocab_size: 输入/输出共用的字符词表大小。
          d_model: embedding 和各层表示维度，例如 64。
          n_heads: 每层注意力头数，例如 4；要求 d_model 可被它整除。
          d_ff: FFN 中间层维度，例如 128。
          num_layers: encoder 和 decoder 各自堆叠的 block 数，例如 2。
          max_len: 源序列和目标序列允许的位置编码长度。
          eps: LayerNorm 防止除以零的小常数。

        小型例子：Transformer(vocab_size=30, d_model=4, n_heads=2,
        d_ff=6, num_layers=2, max_len=64)。
        """
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size, d_model, n_heads, d_ff, num_layers, max_len, eps
        )
        self.decoder = TransformerDecoder(
            vocab_size, d_model, n_heads, d_ff, num_layers, max_len, eps
        )

        # 把 decoder 的 d_model 维表示映射为词表大小的字符分数。
        output_W = (np.random.randn(d_model, vocab_size) / np.sqrt(d_model)).astype('f')
        output_b = np.zeros(vocab_size, dtype='f')
        self.output_layer = TimeAffine(output_W, output_b)
        self.softmax = TimeSoftmaxWithLoss()

        self.params = self.encoder.params + self.decoder.params + self.output_layer.params
        self.grads = self.encoder.grads + self.decoder.grads + self.output_layer.grads

    def forward(self, xs, ts, src_mask=None):
        """用 teacher forcing 计算一批序列转换样本的交叉熵。

        参数：
          xs: 源端 token ID，形状 (N, T_src)。例：[[5, 2, 8]]。
          ts: 完整目标序列 ID，形状 (N, T_tgt)，首 token 是起始符 '_'。
              例：[[id('_'), id('2'), id('0'), id('0')]]。
          src_mask: 可选源端 mask，传给 encoder self-attn 和 decoder cross-attn。

        例：若 ts 有 4 个 token，decoder 输入前 3 个，标签为后 3 个；
        输出 score 的形状是 (N, 3, vocab_size)，并据此计算 loss。
        """
        enc_hs = self.encoder.forward(xs, src_mask)

        # date.txt 的目标以 '_' 开头；输入 decoder 的是 ts[:-1]，标签为 ts[1:]。
        decoder_xs = ts[:, :-1]
        decoder_ts = ts[:, 1:]
        dec_hs = self.decoder.forward(decoder_xs, enc_hs, src_mask)
        score = self.output_layer.forward(dec_hs)
        return self.softmax.forward(score, decoder_ts)

    def backward(self, dout=1):
        dscore = self.softmax.backward(dout)
        ddec_hs = self.output_layer.backward(dscore)
        denc_from_decoder = self.decoder.backward(ddec_hs)
        self.encoder.backward(denc_from_decoder)

    def generate(self, xs, start_id, sample_size, src_mask=None):
        """从起始 token 开始逐个生成目标序列，兼容 eval_seq2seq。

        参数：
          xs: 单个源序列 ID，形状 (1, T_src)。例：[[5, 2, 8]]。
          start_id: 起始 token 的 ID；date.txt 任务中是 '_' 的 ID。
          sample_size: 要生成的 token 数。例：目标去掉 '_' 后有 10 个字符，值为 10。
          src_mask: 可选源端 mask，与 forward 使用相同格式。

        例：sample_size=3 时，每轮把新预测的 ID 接到 decoder 前缀末尾，
        最终返回长度为 3 的 Python 整数列表。
        """
        if xs.shape[0] != 1:
            raise ValueError('generate currently expects a single input sequence')

        enc_hs = self.encoder.forward(xs, src_mask)
        decoder_ids = np.array([[start_id]], dtype='i')
        sampled = []

        for _ in range(sample_size):
            dec_hs = self.decoder.forward(decoder_ids, enc_hs, src_mask)
            score = self.output_layer.forward(dec_hs)
            next_id = int(np.argmax(score[0, -1, :]))
            sampled.append(next_id)
            decoder_ids = np.concatenate(
                (decoder_ids, np.array([[next_id]], dtype='i')), axis=1
            )

        return sampled