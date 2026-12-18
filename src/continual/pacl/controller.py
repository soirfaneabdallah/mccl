from dataclasses import dataclass
from collections import deque
import copy
import torch
from torch import nn

from .predictor import LatentPredictor
from .temporal_monitor import TemporalMonitor
from .memory import KnowledgeMemory
from .retrieval import retrieve
from .decision import Action, choose_action
from .protection import protection_score, effective_learning_rate
from .config import PACLConfig

@dataclass
class PACLResult:
    action: str
    prediction_error: float | None
    change_score: float
    change_detected: bool
    similarity: float
    memory_index: int | None
    reason: str
    calibrated: bool

class PACLController:
    """Contrôleur PACL MVP pour un flux ordonné de représentations latentes."""
    def __init__(self, config: PACLConfig):
        self.cfg = config
        self.device = torch.device(config.device)
        self.predictor = LatentPredictor(
            config.latent_dim, config.context_length,
            config.predictor_hidden_dim
        ).to(self.device)
        self.predictor_optimizer = torch.optim.Adam(
            self.predictor.parameters(), lr=config.predictor_lr
        )
        self.monitor = TemporalMonitor(
            config.window_size, config.calibration_steps,
            config.cusum_drift, config.cusum_threshold
        )
        self.memory = KnowledgeMemory(
            config.latent_dim, config.adapter_rank, config.device
        )
        self.context = deque(maxlen=config.context_length)
        self.last_prediction = None
        self.last_action = None

    @torch.no_grad()
    def _predict(self):
        if len(self.context) < self.cfg.context_length:
            return None
        x = torch.stack(list(self.context), dim=0).unsqueeze(0)
        return self.predictor(x)

    def _train_predictor(self, context, target):
        self.predictor.train()
        for _ in range(self.cfg.predictor_epochs_per_step):
            pred = self.predictor(context)
            loss = torch.nn.functional.mse_loss(pred, target)
            self.predictor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.predictor_optimizer.step()
        self.predictor.eval()

    def observe(self, z: torch.Tensor, target=None) -> PACLResult:
        z = z.detach().to(self.device).float()
        if z.ndim != 2 or z.shape[1] != self.cfg.latent_dim:
            raise ValueError(f"z doit avoir la forme [batch, {self.cfg.latent_dim}].")

        prediction = self._predict()
        prediction_error = None
        monitor_state = {
            "normalized_error": 0.0, "change_score": 0.0,
            "change_detected": False, "calibrated": False
        }

        if prediction is not None:
            # Chaque lot représente ici un pas du flux : on utilise son centroïde latent.
            # Pour une granularité par image, il faudra un flux ordonné d'images individuelles.
            z_step = z.mean(dim=0, keepdim=True)
            prediction_error = float(
                torch.nn.functional.mse_loss(prediction, z_step).detach().cpu()
            )
            monitor_state = self.monitor.update(
                torch.nn.functional.mse_loss(prediction, z_step, reduction="none").mean(dim=1)
            )
            old_context = torch.stack(list(self.context), dim=0).unsqueeze(0)
            # Le prédicteur est entraîné après mesure de l'erreur, pour éviter
            # que la même observation soit prédite par un modèle déjà ajusté dessus.
            self._train_predictor(old_context, z_step)

        memory_index, similarity = retrieve(z, self.memory)
        calibrated = monitor_state.get("calibrated", False)
        can_expand = len(self.memory.entries) < self.cfg.max_adapters
        decision = choose_action(
            calibrated=calibrated,
            change_detected=monitor_state.get("change_detected", False),
            prediction_error=prediction_error if prediction_error is not None else float("inf"),
            similarity=similarity,
            retrieval_threshold=self.cfg.retrieval_threshold,
            reuse_error_threshold=self.cfg.reuse_error_threshold,
            adapt_error_threshold=self.cfg.adapt_error_threshold,
            has_memory=memory_index is not None,
            can_expand=can_expand,
        )

        if decision.action == Action.REUSE and memory_index is not None:
            self.memory.update_utility(memory_index, 1.0, self.cfg.utility_ema)
            self.last_action = decision.action.value
        elif decision.action == Action.ADAPT and memory_index is not None:
            entry = self.memory.entries[memory_index]
            protection = protection_score(
                entry.historical_importance, entry.utility,
                self.cfg.protection_alpha
            )
            lr = effective_learning_rate(self.cfg.adapter_lr, protection)
            self._adapt_entry(entry, z, lr)
            # Utilité provisoire, à remplacer par une validation sur tâche.
            utility = max(0.0, min(1.0, 1.0 - (prediction_error or 0.0)))
            self.memory.update_utility(memory_index, utility, self.cfg.utility_ema)
            self.last_action = decision.action.value
        elif decision.action == Action.EXPAND:
            self.memory.add(z, metadata={"created_by": "PACL", "status": "unvalidated"})
            self.last_action = decision.action.value
        else:
            self.last_action = Action.REJECT.value

        self.context.append(z.mean(dim=0).detach())
        return PACLResult(
            action=self.last_action,
            prediction_error=prediction_error,
            change_score=float(monitor_state.get("change_score", 0.0)),
            change_detected=bool(monitor_state.get("change_detected", False)),
            similarity=float(similarity),
            memory_index=memory_index,
            reason=decision.reason,
            calibrated=bool(calibrated),
        )

    def _adapt_entry(self, entry, z, learning_rate):
        adapter = entry.adapter
        optimizer = torch.optim.SGD(adapter.parameters(), lr=learning_rate)
        adapter.train()
        # Objectif provisoire : préserver la représentation tout en limitant
        # la dérive de l'adaptateur. La vraie loss doit être fournie par MCCL.
        before = z.detach()
        after = adapter(z)
        loss = torch.nn.functional.mse_loss(after, before)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        adapter.eval()

    def validate_expansion(self, index: int, accepted: bool):
        """Valide ou supprime une expansion après évaluation externe."""
        if index < 0 or index >= len(self.memory.entries):
            raise IndexError("Indice mémoire invalide.")
        if accepted:
            self.memory.entries[index].metadata["status"] = "validated"
        else:
            del self.memory.entries[index]

    def state_dict(self):
        return {
            "predictor": self.predictor.state_dict(),
            "predictor_optimizer": self.predictor_optimizer.state_dict(),
            "memory": [
                {
                    "prototype": e.prototype.detach().cpu(),
                    "adapter": e.adapter.state_dict(),
                    "historical_importance": e.historical_importance,
                    "utility": e.utility,
                    "active": e.active,
                    "observations": e.observations,
                    "metadata": copy.deepcopy(e.metadata),
                } for e in self.memory.entries
            ],
            "context": [x.detach().cpu() for x in self.context],
        }
