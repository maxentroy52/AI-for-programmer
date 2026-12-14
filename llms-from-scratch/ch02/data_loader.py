# For now, we implement a simple data loader that iterates over the input dataset and
# returns the inputs and targets shifted by one
import tiktoken

import torch

from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_len, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        assert len(token_ids) >= max_len, "Number of tokenized inputs must at least be equal to max_length+1"

        # Use a sliding window to chunk the book into overlapping sequences of max_len
        for i in range(0, len(token_ids) - max_len, stride):
            input_chunk = token_ids[i:i + max_len]
            target_chunk = token_ids[i + 1:i + 1 + max_len]

            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
            return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader_v1(txt, batch_size = 4, max_len = 256, stride = 128,
                         shuffle = True, drop_last = True,
                         num_workers = 0):
    # Initialize the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create dataset that extracts chunks from the input text
    dataset = GPTDatasetV1(txt, tokenizer, max_len, stride)

    # Create dataloader
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle,
                            drop_last = drop_last, num_workers = num_workers)

    return dataloader