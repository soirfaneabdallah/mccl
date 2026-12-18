from dataclasses import dataclass, field
from typing import Optional
import torch
from torch import nn

@dataclass
class MemoryEntry:
    prototype: torch.Tensor
    adapter: nn.Module
    historical_importance: float = 1.0
    utility: float = 0.0
    active: bool = True
    observations: int = 0
    metadata: dict = field(default_factory=dict)

class AdapterBank(nn.Module):
    """Banque de petites transformations résiduelles z' = z + A(z)."""
    def __init__(self, latent_dim: int, rank: int):
        super().__init__()
        self.down = nn.Linear(latent_dim, rank, bias=False)
        self.up = nn.Linear(rank, latent_dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, z):
        return z + self.up(torch.nn.functional.gelu(self.down(z)))

class KnowledgeMemory:
    def __init__(self, latent_dim: int, rank: int, device: str = "cpu"):
        self.latent_dim = latent_dim
        self.rank = rank
        self.device = torch.device(device)
        self.entries: list[MemoryEntry] = []

    def add(self, prototype: torch.Tensor, metadata: Optional[dict] = None):
        adapter = AdapterBank(self.latent_dim, self.rank).to(self.device)
        entry = MemoryEntry(
            prototype=prototype.detach().mean(dim=0).to(self.device),
            adapter=adapter,
            metadata=metadata or {},
        )
        self.entries.append(entry)
        return len(self.entries) - 1

    def set_active(self, index: int, active: bool):
        self.entries[index].active = active

    def update_utility(self, index: int, value: float, ema: float):
        entry = self.entries[index]
        entry.utility = ema * entry.utility + (1.0 - ema) * float(value)
        entry.observations += 1

    def candidates(self, include_dormant: bool = True):
        return [(i, e) for i, e in enumerate(self.entries)
                if include_dormant or e.active]
