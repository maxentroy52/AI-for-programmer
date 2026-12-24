Good question — and it's worth being precise, because "token" gets used loosely.

**A token is the atomic unit of text that an LLM reads and generates.** The model never sees characters or words directly; it sees a sequence of integer IDs, and each ID corresponds to one token. Tokenization is the reversible mapping:

```
text  ──tokenizer──▶  [token IDs]  ──model──▶  [next token ID]  ──detokenizer──▶  text
```

### What a token actually is (and isn't)

- **Not necessarily a word.** In BPE (which `tiktoken`'s `gpt2` encoding uses), a token can be a whole word (`"thought"`), a word piece (`"pre"`, `"process"`), a single character, a punctuation mark, or a space-prefixed chunk (`" always"` with the leading space).
- **Not necessarily a character.** English text averages roughly **~4 characters per token** (rule of thumb: 1 token ≈ 0.75 words). Code and non-English text often need more tokens per character.
- **A token is defined by the tokenizer's vocabulary**, not by linguistics. The same string can tokenize differently under different tokenizers (GPT-2 vs GPT-4 vs Llama all differ).

### In your Chapter 2 code

After this line:

```python
preprocessed = [item.strip() for item in preprocessed if item.strip()]
```

each element of `preprocessed` is a **token candidate** — a word or a punctuation mark. In the book's simple approach, these become the vocabulary, and each unique string gets an integer ID. That's the "toy" tokenizer. Later, `tiktoken`'s BPE tokenizer replaces this with a learned subword vocabulary, which is what real GPT models use.

So there are two layers to keep separate:

1. **Linguistic/toy view** (your current code): token = word or punctuation, split by regex.
2. **Real LLM view** (`tiktoken`): token = BPE subword unit, defined by a fixed vocabulary of ~50k entries for GPT-2.

### Why it matters

- **Context length** is measured in tokens, not words or characters.
- **Cost and speed** scale with token count.
- **The model's output** is generated one token at a time (autoregressive next-token prediction).
- **Embeddings** map each token ID to a vector — so "what is a token" directly determines the model's input granularity.

**One-sentence definition:** a token is the discrete symbol — usually a subword piece produced by a BPE tokenizer — that an LLM's vocabulary maps to an integer ID and that the model predicts one at a time.

Want to move on to how `tiktoken` actually encodes your `preprocessed` text into token IDs, and compare it with the toy word-level vocabulary?