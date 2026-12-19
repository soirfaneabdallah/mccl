import torch
import torch.nn.functional as F


def retrieve(query: torch.Tensor, memory, include_dormant: bool = True):
    """Entrée la plus similaire (cosinus *centré*) et sa similarité.

    Les embeddings pré-entraînés partagent une forte composante moyenne : le cosinus
    brut est alors proche de 1 pour tout couple (anisotropie), et un seuil fixe de
    0,80 ne discrimine rien. On centre donc par la moyenne globale courante.
    """
    candidates = memory.candidates(include_dormant=include_dormant)
    if not candidates:
        return None, 0.0
    mu = memory.global_mean
    q = query.detach().mean(dim=0)
    if mu is not None:
        q = q - mu.to(q.device)
    q = F.normalize(q, dim=0)
    best_index, best_score = None, -2.0
    for index, entry in candidates:
        p = entry.prototype.to(q.device)
        if mu is not None:
            p = p - mu.to(q.device)
        score = float(torch.dot(q, F.normalize(p, dim=0)).cpu())
        if score > best_score:
            best_index, best_score = index, score
    return best_index, best_score
