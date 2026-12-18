from enum import Enum
from dataclasses import dataclass

class Action(str, Enum):
    REUSE = "REUSE"
    ADAPT = "ADAPT"
    EXPAND = "EXPAND"
    REJECT = "REJECT"

@dataclass
class Decision:
    action: Action
    memory_index: int | None
    reason: str

def choose_action(*, calibrated: bool, change_detected: bool,
                  prediction_error: float, similarity: float,
                  retrieval_threshold: float, reuse_error_threshold: float,
                  adapt_error_threshold: float, has_memory: bool,
                  can_expand: bool) -> Decision:
    # En phase de calibration, ne pas déclencher d'expansion sur une échelle inconnue.
    if not calibrated:
        return Decision(Action.REJECT, None, "Calibration du prédicteur en cours.")
    if has_memory and similarity >= retrieval_threshold:
        if prediction_error <= reuse_error_threshold and not change_detected:
            return Decision(Action.REUSE, None, "Connaissance similaire et erreur faible.")
        if prediction_error <= adapt_error_threshold or change_detected:
            return Decision(Action.ADAPT, None, "Connaissance récupérable, adaptation à valider.")
    if change_detected and can_expand:
        return Decision(Action.EXPAND, None, "Changement persistant sans connaissance suffisamment pertinente.")
    return Decision(Action.REJECT, None, "Évidence insuffisante pour modifier le système.")
