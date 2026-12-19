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


def choose_action(*, calibrated: bool, change_detected: bool, similarity: float,
                  retrieval_threshold: float, has_memory: bool,
                  can_expand: bool) -> Decision:
    """Décision déclenchée par l'alarme, sans seuil absolu sur une erreur brute.

    Hors alarme : REUSE. Sur alarme : ADAPT si une connaissance récupérée est assez
    proche (mise à jour sans perte du prototype), sinon EXPAND si le budget le permet.
    La validation par bornes de confiance (cascade du cadre v0.2) reste à brancher.
    """
    if not calibrated:
        return Decision(Action.REJECT, None, "Calibration du signal en cours.")
    if not change_detected:
        return Decision(Action.REUSE, None, "Aucune alarme : connaissances existantes conservées.")
    if has_memory and similarity >= retrieval_threshold:
        return Decision(Action.ADAPT, None, "Alarme, connaissance proche : mise à jour du prototype.")
    if can_expand:
        return Decision(Action.EXPAND, None, "Alarme sans connaissance proche : nouveau module.")
    return Decision(Action.REJECT, None, "Alarme mais budget d'expansion épuisé.")
