import re

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        # tokenized sample text
        token_raws = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [item.strip() for item in token_raws if item.strip()]

        # token ids
        token_ids = [self.str_to_int[token] for token in tokens]
        return token_ids

    def decode(self, token_ids):
        # tokenized sample text
        text = " ".join([self.int_to_str[token_id] for token_id in token_ids])

        # Replace spaces before the specified punctuations
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        # tokenized sample text
        token_raws = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [item.strip() for item in token_raws if item.strip()]

        # handle tokens which is not in vocab
        tokens = [ token if token in self.str_to_int
                   else "<|unk|>" for token in tokens]

        # token ids
        token_ids = [self.str_to_int[token] for token in tokens]
        return token_ids

    def decode(self, token_ids):
        # tokenized sample text
        text = " ".join([self.int_to_str[token_id] for token_id in token_ids])

        # Replace spaces before the specified punctuations
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text