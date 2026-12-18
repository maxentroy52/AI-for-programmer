# 3.5 Hiding future words with causal attention

# In causal attention, the attention weights above the diagonal are masked,
# ensuring that for any given input, the LLM is unable to utilize future tokens
# while calculating the context vectors with the attention weight

# 3.5.1 Applying a causal attention mask

# In this section, we are converting the previous self-attention mechanism into a causal self-attention mechanism
# Causal self-attention ensures that the model's prediction for a certain position in a sequence is only dependent
# on the known outputs at previous positions
# In simpler words, this ensures that each next word prediction should only depend on the preceding words
# To achieve this, for each given token, we mask out the future tokens

