from dataclasses import dataclass


@dataclass
class PACLConfig:
    latent_dim: int
    # --- signal de changement -------------------------------------------------
    signal: str = "novelty"            # "novelty" (Mahalanobis) | "predictive" (erreur du prédicteur)
    context_length: int = 4
    predictor_hidden_dim: int = 256
    predictor_lr: float = 1e-3
    predictor_epochs_per_step: int = 1
    # --- détection (CUSUM standardisé) ---------------------------------------
    window_size: int = 32
    calibration_steps: int = 24
    warmup_steps: int = 8              # pas ignorés après chaque point de contrôle
    cusum_drift: float = 0.5
    cusum_threshold: float = 8.0
    z_clip: float = 10.0
    # --- récupération / mémoire ----------------------------------------------
    retrieval_threshold: float = 0.50  # cosinus *centré* (≠ 0,80 sur cosinus brut)
    max_adapters: int = 8              # budget de modules
    prototype_momentum: float = 0.9
    # --- classifieur sans oubli ----------------------------------------------
    classifier_shrinkage: float = 0.1
    # --- hérité (non utilisé tant que ADAPT/EXPAND n'entraînent pas d'adaptateur) ---
    adapter_rank: int = 32
    adapter_lr: float = 1e-3
    protection_alpha: float = 0.7
    utility_ema: float = 0.95
    device: str = "cpu"

    def __post_init__(self):
        if self.latent_dim <= 0:
            raise ValueError("latent_dim doit être strictement positif.")
        if self.signal not in {"novelty", "predictive"}:
            raise ValueError("signal doit valoir 'novelty' ou 'predictive'.")
        if self.context_length < 1:
            raise ValueError("context_length doit être >= 1.")
        if self.window_size < 2:
            raise ValueError("window_size doit être >= 2.")
        if not 0.0 <= self.protection_alpha <= 1.0:
            raise ValueError("protection_alpha doit être dans [0, 1].")
        if not 0.0 <= self.utility_ema < 1.0:
            raise ValueError("utility_ema doit être dans [0, 1).")
