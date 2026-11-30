import torch
import torch.nn as nn
import torch.nn.functional as F

def train_one_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
    # TODO: build an SGD optimizer, run one full forward/loss/backward/step cycle,
    # and return the pre-update loss as a Python float.

    y_hat = model(x)

    loss = torch.mean((y - y_hat)**2)

    loss.backward()

    for p in model.parameters():
        p.data -= lr * p.grad



    return float(loss.item())

    

