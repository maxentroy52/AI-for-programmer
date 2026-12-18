Good question — and the answer is: **you still apply the causal mask at inference**, even though the future tokens don't exist yet. It's not pointless; it's what keeps the computation consistent with training.

### Why the mask still matters at inference

At inference, you generate token by token. Suppose you've produced \(t_0, t_1, t_2\) and now want \(t_3\):

- You feed the **current sequence** \([t_0, t_1, t_2]\) into the model.
- The model computes attention over these 3 positions. **Position 2 must not attend to position 3** — but position 3 doesn't exist yet anyway.
- Within the existing sequence, position 0 must not attend to position 1 or 2, position 1 must not attend to position 2, etc. **That's exactly what the causal mask enforces.**

So the mask isn't about "hiding a future token that exists" — it's about enforcing the **left-to-right dependency structure** among the tokens that *are* present. Without the mask, position 0 could see position 2, which would be **inconsistent with how the model was trained** (it was trained to predict each position using only its prefix).

### The deeper reason: train/inference consistency

During training, the model learns \(P(t_{i+1} \mid t_0 \dots t_i)\) — each position's representation is built from **only its prefix**. At inference, if you dropped the mask and let position 0 attend to position 2, the representations would be computed under a **different dependency structure** than what the weights were trained for, and outputs would degrade.

### What actually changes at inference

- **Training**: you feed the whole sequence at once, mask future positions, compute loss on all positions in parallel.
- **Inference**: you feed the sequence generated so far (length grows by 1 each step), and the mask is **still applied** — but now the "future" columns are simply **absent**, not masked-to-\(-\infty\). The mask among present tokens is identical to training.

In practice, implementations either:

1. **Apply the same causal mask** to the current length (e.g., a \(3 \times 3\) upper-triangular mask for 3 tokens), or
2. **Use a KV cache** and only compute attention for the new token against cached keys/values — in which case the mask is implicit (the new token attends to all cached past tokens, no future exists).

### One-sentence answer

**Yes, the mask is still needed at inference — not to hide future tokens (they don't exist), but to preserve the same causal dependency among the tokens that are present, so inference matches training; with a KV cache the mask becomes implicit because only past tokens are attended to.**