def protection_score(historical_importance: float, utility: float,
                     alpha: float) -> float:
    return alpha * float(historical_importance) + (1.0 - alpha) * float(utility)

def effective_learning_rate(base_lr: float, protection: float,
                            strength: float = 1.0) -> float:
    return base_lr / (1.0 + strength * max(0.0, protection))
