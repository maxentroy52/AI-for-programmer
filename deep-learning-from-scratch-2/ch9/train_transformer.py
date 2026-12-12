# coding: utf-8
import os
import sys

sys.path.append('..')

import matplotlib.pyplot as plt
import numpy as np

from common.optimizers import Adam
from common.trainer import Trainer
from common.util import eval_seq2seq
from dataset import sequence
from ch9.transformer import Transformer


def main():
    # 1. 读入与 ch8 相同的日期转换数据和字符词表.
    (x_train, t_train), (x_test, t_test) = sequence.load_data('date.txt')
    char_to_id, id_to_char = sequence.get_vocab()

    # 和 ch8 的 AttentionSeq2seq 一样 反转输入 让模型更容易对齐相关字符.
    x_train = x_train[:, ::-1]
    x_test = x_test[:, ::-1]

    # 2. 超参数: 字符级任务用两层 4 头 Transformer. d_model 必须能被头数整除.
    vocab_size = len(char_to_id)
    d_model = 64
    n_heads = 4
    d_ff = 128
    num_layers = 2
    max_len = max(x_train.shape[1], t_train.shape[1])
    batch_size = 128
    max_epoch = 10
    eval_interval = 20

    # 3. 创建模型 Adam 优化器和训练器.
    model = Transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        max_len=max_len,
    )
    optimizer = Adam()
    trainer = Trainer(model, optimizer)

    # 4. 每轮训练后 在完整验证集上用自回归生成评估整串准确率.
    acc_list = []
    for epoch in range(max_epoch):
        print('\n[epoch %d/%d]' % (epoch + 1, max_epoch))
        trainer.fit(
            x_train,
            t_train,
            max_epoch=1,
            batch_size=batch_size,
            eval_interval=eval_interval,
            epoch_offset=epoch,
        )

        correct_num = 0
        for i in range(len(x_test)):
            question, answer = x_test[[i]], t_test[[i]]
            verbose = i < 10
            correct_num += eval_seq2seq(
                model,
                question,
                answer,
                id_to_char,
                verbose=verbose,
                is_reverse=True,
            )

        acc = float(correct_num) / len(x_test)
        acc_list.append(acc)
        print('val acc %.3f%%' % (acc * 100))

    # 5. 保存参数 并绘制每轮验证集准确率.
    model.save_params()

    history_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'transformer_history.npz',
    )
    np.savez(
        history_path,
        epochs=np.arange(1, len(acc_list) + 1),
        accuracy=np.asarray(acc_list),
    )

    epochs = np.arange(1, len(acc_list) + 1)
    plt.plot(epochs, acc_list, marker='o')
    plt.xlabel('epochs')
    plt.ylabel('accuracy')
    plt.ylim(-0.05, 1.05)
    plt.xticks(epochs)
    plt.show()


if __name__ == '__main__':
    main()
