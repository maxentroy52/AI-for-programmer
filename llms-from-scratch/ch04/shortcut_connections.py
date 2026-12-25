import torch.nn as nn
import torch
from gelu import GELU

class ExampleNN(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut

        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU()),
        ])

    def forward(self, x):
        for layer in self.layers:
            # compute the output of current layer
            layer_output = layer(x)

            # check if shortcut can be supplied
            if self.use_shortcut and x.shape == layer_output.shape:
                x =  x + layer_output
            else:
                x = layer_output

        return x

def print_gradient(model, x):
    # Forward pass
    output = model(x)
    target = torch.tensor([[0.]])

    # Calculate loss based on how close the target
    # and the output are
    loss = nn.MSELoss()
    loss = loss(output, target)

    # Backward pass to calculate the gradients
    loss.backward()

    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

def test():
    layer_sizes = [3, 3, 3, 3, 3, 1]

    sample_input = torch.tensor([[1., 0., -1.]])

    torch.manual_seed(123)
    model_without_shortcut = ExampleNN(layer_sizes, False)
    print_gradient(model_without_shortcut, sample_input)

    torch.manual_seed(123)
    model_with_shortcut = ExampleNN(layer_sizes, True)
    print_gradient(model_with_shortcut, sample_input)

test()