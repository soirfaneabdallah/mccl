"""Classifieur à prototypes de classe avec covariance partagée (LDA en ligne).

Raison d'être : dans le MVP initial, aucune composante ne protégeait la tête de
classification, qui était donc entraînée séquentiellement (oubli total). Ici, la
décision de classe n'utilise aucun gradient : apprendre une classe *ajoute* des
statistiques, n'écrase jamais celles des classes précédentes, et il n'y a pas de
biais appris vers les classes récentes (priors égaux).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)


@dataclass
class PrototypeClassifier:
    latent_dim: int
    shrinkage: float = 0.1
    device: str = "cpu"
    _sum: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    _count: dict[int, int] = field(default_factory=dict, repr=False)
    _scatter: torch.Tensor | None = field(default=None, repr=False)
    _cache: tuple | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.shrinkage <= 1.0:
            raise ValueError("shrinkage doit être dans [0, 1].")
        self._scatter = torch.zeros(self.latent_dim, self.latent_dim,
                                    dtype=torch.float64, device=self.device)

    @property
    def classes(self) -> list[int]:
        return sorted(self._sum)

    @property
    def n_samples(self) -> int:
        return sum(self._count.values())

    @torch.no_grad()
    def partial_fit(self, z: torch.Tensor, y: torch.Tensor) -> None:
        """Accumule les statistiques suffisantes ; aucune mise à jour par gradient."""
        z = z.detach().to(self.device).double()
        y = y.detach().to(self.device).long()
        self._scatter += z.T @ z
        for c in y.unique().tolist():
            zc = z[y == c]
            self._sum[c] = self._sum.get(c, torch.zeros(self.latent_dim, dtype=torch.float64,
                                                        device=self.device)) + zc.sum(0)
            self._count[c] = self._count.get(c, 0) + zc.shape[0]
        self._cache = None

    def _fitted(self):
        if self._cache is not None:
            return self._cache
        classes = self.classes
        means = torch.stack([self._sum[c] / self._count[c] for c in classes])
        counts = torch.tensor([self._count[c] for c in classes], dtype=torch.float64,
                              device=self.device)
        within = self._scatter - (counts[:, None] * means).T @ means
        dof = max(self.n_samples - len(classes), 1)
        cov = within / dof
        d = self.latent_dim
        target = torch.eye(d, dtype=torch.float64, device=self.device) * (cov.trace() / d + 1e-8)
        cov = (1 - self.shrinkage) * cov + self.shrinkage * target
        cov = cov + 1e-6 * torch.eye(d, dtype=torch.float64, device=self.device)
        precision = torch.linalg.inv(cov)
        self._cache = (classes, means, precision)
        return self._cache

    @torch.no_grad()
    def decision_scores(self, z: torch.Tensor) -> torch.Tensor:
        """Scores LDA, priors égaux : z'Pμ_c − ½ μ_c'Pμ_c."""
        classes, means, precision = self._fitted()
        z = z.detach().to(self.device).double()
        pm = means @ precision
        return (z @ pm.T - 0.5 * (pm * means).sum(1)).float()

    @torch.no_grad()
    def predict(self, z: torch.Tensor) -> torch.Tensor:
        classes = torch.tensor(self.classes, device=self.device)
        return classes[self.decision_scores(z).argmax(1)]

    @torch.no_grad()
    def novelty(self, z: torch.Tensor) -> torch.Tensor:
        """Distance de Mahalanobis² minimale aux prototypes de classe (par échantillon)."""
        classes, means, precision = self._fitted()
        z = z.detach().to(self.device).double()
        diff = z[:, None, :] - means[None, :, :]
        d2 = torch.einsum("bcd,de,bce->bc", diff, precision, diff)
        return d2.min(dim=1).values.float()
