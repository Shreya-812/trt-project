# models/model_einsum.py
import torch
import torch.nn as nn

class EinsumModel(nn.Module):
    """
    Simple example model that applies a learned linear transform across
    the last dimension of a 3-D tensor: input shape (B, S, H) -> output (B, S, O).
    Uses torch.einsum('bsh,ho->bso', ...).

    The forward is defensive:
      - If input has 3 dims: used directly.
      - If input has >3 dims (e.g. images or extra channels), it will try to
        collapse middle dims to create a (B, S, H) layout where H matches the
        expected hidden size. This keeps export robust for small tests.
    """
    def __init__(self, hidden=16, out_features=8):
        super().__init__()
        self.hidden = hidden
        self.out_features = out_features
        # weight shape: (H, O)
        self.W = nn.Parameter(torch.randn(hidden, out_features) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expecting x: (B, S, H)
        if x.dim() == 3:
            x3 = x
        elif x.dim() > 3:
            # Collapse middle dims -> (B, S, H)
            # Strategy: keep batch dim, flatten dims [1:-1] into S, keep last dim as H (if compatible).
            B = x.size(0)
            H = self.hidden
            # try to reshape to (B, -1, H) if last dim equals H
            if x.size(-1) == H:
                x3 = x.reshape(B, -1, H)
            else:
                # If last dim != H, try to flatten all but batch and adapt H by splitting
                x_flat = x.reshape(B, -1)  # (B, total)
                # If total % H != 0, raise informative error
                if x_flat.size(1) % H != 0:
                    raise RuntimeError(
                        f"Cannot coerce input shape {tuple(x.shape)} into (B, S, H={H}). "
                        "Either provide input with last dim == hidden, or change model.hidden."
                    )
                S = x_flat.size(1) // H
                x3 = x_flat.view(B, S, H)
        else:
            # 1-D or 2-D input — try to coerce to (B=1, S=?, H)
            if x.dim() == 2:
                # treat as (B, H) -> (B, 1, H)
                if x.size(1) == self.hidden:
                    x3 = x.unsqueeze(1)
                else:
                    raise RuntimeError(f"2D input with second dim {x.size(1)} != hidden {self.hidden}")
            else:
                raise RuntimeError("Input tensor must be at least 2D")

        # Now x3 is (B, S, H) and W is (H, O)
        y = torch.einsum("bsh,ho->bso", x3, self.W)
        return y
