from dataclasses import dataclass

@dataclass
class PACLConfig:
    latent_dim: int
    context_length: int = 4
    predictor_hidden_dim: int = 256
    predictor_lr: float = 1e-3
    predictor_epochs_per_step: int = 1
    window_size: int = 32
    calibration_steps: int = 32
    cusum_drift: float = 0.25
    cusum_threshold: float = 5.0
    retrieval_threshold: float = 0.80
    reuse_error_threshold: float = 0.15
    adapt_error_threshold: float = 0.50
    max_adapters: int = 8
    adapter_rank: int = 32
    adapter_lr: float = 1e-3
    protection_alpha: float = 0.7
    utility_ema: float = 0.95
    device: str = "cpu"

    def __post_init__(self):
        if self.latent_dim <= 0:
            raise ValueError("latent_dim doit être strictement positif.")
        if self.context_length < 1:
            raise ValueError("context_length doit être >= 1.")
        if self.window_size < 2:
            raise ValueError("window_size doit être >= 2.")
        if not 0.0 <= self.protection_alpha <= 1.0:
            raise ValueError("protection_alpha doit être dans [0, 1].")
        if not 0.0 <= self.utility_ema < 1.0:
            raise ValueError("utility_ema doit être dans [0, 1).")
