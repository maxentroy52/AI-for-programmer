import torch
import torch.nn as nn

def test():
    torch.manual_seed(123)

    # create 2 training examples with 5 dimensions (features)
    batch_example = torch.randn(2, 5)
    print(batch_example)

    layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
    out = layer(batch_example)

    print(out)

    mean = out.mean(dim=-1, keepdim=True)
    var = out.var(dim=-1, keepdim=True)

    print("Mean:", mean)
    print("Variance:", var)

    out_mean = (out - mean) / torch.sqrt(var + 1e-8)
    print("Normalized output:", out_mean)

    mean = out_mean.mean(dim=-1, keepdim=True)
    var = out_mean.var(dim=-1, keepdim=True)
    print("Mean:", mean)
    print("Variance:", var)

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5

        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        return norm_x * self.scale + self.shift

def test_layer_norm():
    torch.manual_seed(123)
    torch.set_printoptions(sci_mode=False)

    # create 2 training examples with 5 dimensions (features)
    batch_example = torch.randn(2, 5)
    print(batch_example)

    layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
    out = layer(batch_example)
    print(out)

    ln = LayerNorm(emb_dim=6)
    out_ln = ln(out)
    print(out_ln)

    mean = out_ln.mean(dim=-1, keepdim=True)
    var = out_ln.var(dim=-1, keepdim=True, unbiased=False)
    print("Mean:", mean)
    print("Variance:", var)

# test_layer_norm()

