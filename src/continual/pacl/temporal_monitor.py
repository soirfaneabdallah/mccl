from collections import deque
import torch


class TemporalMonitor:
    """Standardisation robuste (médiane/MAD) + CUSUM unilatéral, recalibrable.

    Fonctionne sur n'importe quel signal scalaire par pas (erreur prédictive,
    distance de Mahalanobis, entropie, ...), ce qui permet de comparer les signaux
    avec le même protocole (hypothèse H0 du cadre PACL v0.2).
    """

    def __init__(self, window_size: int, calibration_steps: int,
                 drift: float, threshold: float, z_clip: float = 10.0):
        self.errors = deque(maxlen=window_size)
        self.calibration_steps = calibration_steps
        self.drift = drift
        self.threshold = threshold
        self.z_clip = z_clip
        self.reset_calibration()

    def reset_calibration(self) -> None:
        """Point de contrôle : recalibre sur les prochaines observations, CUSUM remis à 0."""
        self.calibration: list[float] = []
        self.ref_median = None
        self.ref_scale = None
        self.cusum = 0.0

    def update(self, errors: torch.Tensor):
        value = float(errors.detach().float().mean().cpu())
        self.errors.append(value)

        if self.ref_median is None:
            self.calibration.append(value)
            if len(self.calibration) >= self.calibration_steps:
                x = torch.tensor(self.calibration, dtype=torch.float32)
                self.ref_median = float(x.median())
                mad = float((x - self.ref_median).abs().median())
                self.ref_scale = max(1.4826 * mad, 1e-6 * max(1.0, abs(self.ref_median)))
            return {"normalized_error": 0.0, "mean_error": value,
                    "change_score": 0.0, "change_detected": False,
                    "calibrated": self.ref_median is not None}

        r = min(self.z_clip, (value - self.ref_median) / self.ref_scale)
        self.cusum = max(0.0, self.cusum + r - self.drift)
        detected = self.cusum > self.threshold
        score = self.cusum
        if detected:
            self.cusum = 0.0
        return {"normalized_error": float(r),
                "mean_error": sum(self.errors) / len(self.errors),
                "change_score": float(score), "change_detected": bool(detected),
                "calibrated": True}
