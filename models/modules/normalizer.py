import torch
import torch.nn as nn

class StaticNormalizer(nn.Module):
    def __init__(self, mu, std):
        super().__init__()
        # Buffers move with the model and are excluded from gradient updates.
        self.register_buffer('mu', torch.tensor(mu, dtype=torch.float32))
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32))

    def encode(self, x):
        """Normalize an input tensor shaped [B, T, D]."""
        return (x - self.mu) / self.std

    def decode(self, x):
        """Restore the original scale of a tensor shaped [B, T, D]."""
        return x * self.std + self.mu
