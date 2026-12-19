from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import torch

from .classifier import PrototypeClassifier
from .config import PACLConfig
from .decision import Action, choose_action
from .memory import KnowledgeMemory
from .predictor import LatentPredictor
from .retrieval import retrieve
from .temporal_monitor import TemporalMonitor

logger = logging.getLogger(__name__)


@dataclass
class PACLResult:
    action: str
    signal_value: float | None
    change_score: float
    change_detected: bool
    similarity: float
    memory_index: int | None
    reason: str
    calibrated: bool


class PACLController:
    """Contrôleur PACL v2 : classifieur sans oubli + détection standardisée + modules.

    Corrections par rapport au MVP initial :
    * la décision de classe est confiée à un classifieur à prototypes (aucun gradient),
      ce qui supprime le mécanisme d'oubli catastrophique de la tête entraînée ;
    * le signal de détection peut être la distance de Mahalanobis (flux non ordonnés)
      ou l'erreur prédictive (flux réellement séquentiels), avec le même moniteur ;
    * le moniteur est recalibré à chaque point de contrôle ;
    * la récupération utilise un cosinus centré ;
    * ADAPT n'optimise plus un objectif identité : il met à jour le prototype par EMA.
    """

    def __init__(self, config: PACLConfig):
        self.cfg = config
        self.device = torch.device(config.device)
        self.classifier = PrototypeClassifier(config.latent_dim, config.classifier_shrinkage,
                                              config.device)
        self.monitor = TemporalMonitor(config.window_size, config.calibration_steps,
                                       config.cusum_drift, config.cusum_threshold, config.z_clip)
        self.memory = KnowledgeMemory(config.latent_dim, config.adapter_rank, config.device)
        self._warmup_left = config.warmup_steps
        self.context: deque = deque(maxlen=config.context_length)
        self.predictor = None
        if config.signal == "predictive":
            self.predictor = LatentPredictor(config.latent_dim, config.context_length,
                                             config.predictor_hidden_dim).to(self.device)
            self.predictor_optimizer = torch.optim.Adam(self.predictor.parameters(),
                                                        lr=config.predictor_lr)

    # ------------------------------------------------------------------ signaux
    def _signal(self, z: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Retourne (valeur du signal, état interne éventuel pour l'entraînement)."""
        if self.cfg.signal == "novelty":
            if len(self.classifier.classes) == 0 or \
                    self.classifier.n_samples <= len(self.classifier.classes) + 1:
                return None, None
            return self.classifier.novelty(z).mean().reshape(1), None
        if len(self.context) < self.cfg.context_length:
            return None, None
        ctx = torch.stack(list(self.context), dim=0).unsqueeze(0)
        step = z.mean(dim=0, keepdim=True)
        with torch.no_grad():
            err = torch.nn.functional.mse_loss(self.predictor(ctx), step, reduction="none").mean(1)
        return err, (ctx, step)

    def _train_predictor(self, ctx, step) -> None:
        self.predictor.train()
        for _ in range(self.cfg.predictor_epochs_per_step):
            loss = torch.nn.functional.mse_loss(self.predictor(ctx), step)
            self.predictor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.predictor_optimizer.step()
        self.predictor.eval()

    # ------------------------------------------------------------------ flux
    def observe(self, z: torch.Tensor, target: torch.Tensor | None = None) -> PACLResult:
        z = z.detach().to(self.device).float()
        if z.ndim != 2 or z.shape[1] != self.cfg.latent_dim:
            raise ValueError(f"z doit avoir la forme [batch, {self.cfg.latent_dim}].")

        # 1) Signal mesuré AVANT apprentissage (test puis entraînement).
        value, aux = self._signal(z)
        state = {"change_score": 0.0, "change_detected": False, "calibrated": False}
        if value is not None:
            if self._warmup_left > 0:
                self._warmup_left -= 1
            else:
                state = self.monitor.update(value)
        signal_value = None if value is None else float(value.mean())

        # 2) Récupération et décision.
        index, similarity = retrieve(z, self.memory)
        if not self.memory.entries:                         # initialisation de la mémoire
            index = self.memory.add(z, metadata={"created_by": "init"})
            decision_action, reason = Action.EXPAND, "Initialisation du premier module."
            similarity = 1.0
        else:
            decision = choose_action(
                calibrated=state["calibrated"], change_detected=state["change_detected"],
                similarity=similarity, retrieval_threshold=self.cfg.retrieval_threshold,
                has_memory=index is not None,
                can_expand=len(self.memory.entries) < self.cfg.max_adapters)
            decision_action, reason = decision.action, decision.reason

        # 3) Application de l'action.
        if decision_action == Action.ADAPT and index is not None:
            self.memory.update_prototype(index, z, self.cfg.prototype_momentum)
        elif decision_action == Action.EXPAND and reason != "Initialisation du premier module.":
            index = self.memory.add(z, metadata={"created_by": "PACL", "status": "unvalidated"})
        elif decision_action == Action.REUSE and index is not None:
            self.memory.update_utility(index, 1.0, self.cfg.utility_ema)
        if state["change_detected"]:                        # point de contrôle
            self.monitor.reset_calibration()
            self._warmup_left = self.cfg.warmup_steps
            logger.info("Alarme (%s) : action=%s, modules=%d", self.cfg.signal,
                        decision_action.value, len(self.memory.entries))

        # 4) Apprentissage sans gradient du classifieur, mise à jour des statistiques.
        if target is not None:
            self.classifier.partial_fit(z, target)
        self.memory.update_global_mean(z)
        if self.predictor is not None:
            if aux is not None:
                self._train_predictor(*aux)
            self.context.append(z.mean(dim=0).detach())

        return PACLResult(action=decision_action.value, signal_value=signal_value,
                          change_score=float(state["change_score"]),
                          change_detected=bool(state["change_detected"]),
                          similarity=float(similarity), memory_index=index, reason=reason,
                          calibrated=bool(state["calibrated"]))

    @torch.no_grad()
    def predict(self, z: torch.Tensor) -> torch.Tensor:
        """Prédiction de classe (prototypes de classe, sans biais vers les classes récentes)."""
        return self.classifier.predict(z.to(self.device).float())
