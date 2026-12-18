import torch
from torch import nn

class LatentPredictor(nn.Module):
    """Prédit z_(t+1) à partir d'une fenêtre de représentations passées."""
    def __init__(self, latent_dim: int, context_length: int, hidden_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.context_length = context_length
        self.net = nn.Sequential(
            nn.Linear(latent_dim * context_length, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3:
            raise ValueError("context doit avoir la forme [batch, time, latent_dim].")
        if context.shape[1:] != (self.context_length, self.latent_dim):
            raise ValueError("Dimensions de contexte incompatibles.")
        return self.net(context.flatten(start_dim=1))
