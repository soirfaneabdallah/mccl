import torch

def latent_consistency(z: torch.Tensor, adapted: torch.Tensor) -> float:
    """Score provisoire : amélioration de la cohérence intra-lot, bornée."""
    if z.shape != adapted.shape:
        raise ValueError("z et adapted doivent avoir la même forme.")
    before = z.var(dim=0, unbiased=False).mean()
    after = adapted.var(dim=0, unbiased=False).mean()
    improvement = (before - after) / (before.abs() + 1e-8)
    return float(torch.clamp(improvement, -1.0, 1.0).detach().cpu())

def classification_accuracy(logits, target):
    if logits is None or target is None:
        return None
    return float((logits.argmax(dim=-1) == target).float().mean().detach().cpu())
