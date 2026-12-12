# coding: utf-8
import os

import matplotlib.pyplot as plt
import numpy as np


def load_history(path, model_name):
    if not os.path.exists(path):
        raise FileNotFoundError(
            '%s history not found: %s. Run its training script first.'
            % (model_name, path)
        )

    with np.load(path) as data:
        return data['epochs'], data['accuracy']


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    attention_path = os.path.join(
        project_root, 'ch8', 'attention_seq2seq_history.npz'
    )
    transformer_path = os.path.join(
        project_root, 'ch9', 'transformer_history.npz'
    )

    attention_epochs, attention_accuracy = load_history(
        attention_path, 'AttentionSeq2seq'
    )
    transformer_epochs, transformer_accuracy = load_history(
        transformer_path, 'Transformer'
    )

    plt.plot(
        attention_epochs,
        attention_accuracy,
        marker='o',
        label='Attention Seq2seq',
    )
    plt.plot(
        transformer_epochs,
        transformer_accuracy,
        marker='s',
        label='Transformer',
    )
    plt.xlabel('epochs')
    plt.ylabel('exact sequence accuracy')
    plt.title('Date normalization: model comparison')
    plt.ylim(-0.05, 1.05)
    plt.xticks(sorted(set(attention_epochs) | set(transformer_epochs)))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
