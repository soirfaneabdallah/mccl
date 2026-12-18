import torch
import torch.nn.functional as F

def retrieve(query: torch.Tensor, memory, include_dormant: bool = True):
    """Retourne l'entrée la plus similaire et sa similarité cosinus moyenne."""
    candidates = memory.candidates(include_dormant=include_dormant)
    if not candidates:
        return None, 0.0
    q = F.normalize(query.detach().mean(dim=0), dim=0)
    scores = []
    for index, entry in candidates:
        p = F.normalize(entry.prototype.to(q.device), dim=0)
        scores.append((float(torch.dot(q, p).cpu()), index))
    score, index = max(scores, key=lambda item: item[0])
    return index, score
