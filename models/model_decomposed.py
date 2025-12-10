# models/model_decomposed.py
import torch
import torch.nn as nn

class DecomposedModel(nn.Module):
    """
    Same behavior as EinsumModel but implemented using matmul (no einsum).
    Input expected: (B, S, H) -> output: (B, S, O)
    """
    def __init__(self, hidden=16, out_features=8):
        super().__init__()
        self.hidden = hidden
        self.out_features = out_features
        self.W = nn.Parameter(torch.randn(hidden, out_features) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mirror the same reshaping logic so both models accept identical inputs.
        if x.dim() == 3:
            x3 = x
        elif x.dim() > 3:
            B = x.size(0)
            H = self.hidden
            if x.size(-1) == H:
                x3 = x.reshape(B, -1, H)
            else:
                x_flat = x.reshape(B, -1)
                if x_flat.size(1) % H != 0:
                    raise RuntimeError(
                        f"Cannot coerce input shape {tuple(x.shape)} into (B, S, H={H})."
                    )
                S = x_flat.size(1) // H
                x3 = x_flat.view(B, S, H)
        elif x.dim() == 2:
            if x.size(1) == self.hidden:
                x3 = x.unsqueeze(1)
            else:
                raise RuntimeError(f"2D input with second dim {x.size(1)} != hidden {self.hidden}")
        else:
            raise RuntimeError("Input tensor must be at least 2D")

        # matrix multiply along last dim: (B,S,H) @ (H,O) -> (B,S,O)
        y = torch.matmul(x3, self.W)
        return y
