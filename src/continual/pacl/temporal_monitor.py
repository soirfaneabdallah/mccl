from collections import deque
import math
import torch

class TemporalMonitor:
    """Statistiques robustes simples de l'erreur prédictive et score CUSUM."""
    def __init__(self, window_size: int, calibration_steps: int,
                 drift: float, threshold: float):
        self.errors = deque(maxlen=window_size)
        self.calibration = []
        self.calibration_steps = calibration_steps
        self.drift = drift
        self.threshold = threshold
        self.ref_median = None
        self.ref_scale = None
        self.cusum = 0.0

    def update(self, errors: torch.Tensor):
        value = float(errors.detach().mean().cpu())
        self.errors.append(value)

        if self.ref_median is None:
            self.calibration.append(value)
            if len(self.calibration) >= self.calibration_steps:
                x = torch.tensor(self.calibration, dtype=torch.float32)
                self.ref_median = float(x.median())
                mad = float((x - self.ref_median).abs().median())
                self.ref_scale = max(1.4826 * mad, 1e-6)
            return {"normalized_error": 0.0, "mean_error": value,
                    "change_score": 0.0, "change_detected": False,
                    "calibrated": self.ref_median is not None}

        r = (value - self.ref_median) / self.ref_scale
        self.cusum = max(0.0, self.cusum + r - self.drift)
        detected = self.cusum > self.threshold
        if detected:
            # Réinitialisation pour ne pas maintenir indéfiniment un changement déjà signalé.
            self.cusum = 0.0
        return {
            "normalized_error": float(r),
            "mean_error": sum(self.errors) / len(self.errors),
            "change_score": float(self.cusum),
            "change_detected": bool(detected),
            "calibrated": True,
        }
