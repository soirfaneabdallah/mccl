# MCCL — Memory-based Continual Learning

**MCCL** est un projet expérimental consacré à l'**apprentissage continu de représentations visuelles** (*Continual Learning*).

L'objectif principal est d'étudier comment un modèle de classification peut apprendre de nouvelles classes de manière incrémentale, tout en conservant les connaissances acquises lors des tâches précédentes.

Le projet utilise la classification d'images de déchets comme banc d'expérimentation pour analyser le phénomène d'oubli catastrophique (*Catastrophic Forgetting*) et comparer différentes stratégies de préservation des connaissances.

> **Statut :** projet de recherche en développement.

---

## 1. Problématique scientifique

Les réseaux de neurones profonds sont généralement entraînés dans un cadre où l'ensemble des données est disponible dès le début de l'apprentissage.

Cependant, dans un environnement évolutif, un modèle doit pouvoir apprendre de nouvelles catégories sans nécessairement avoir accès à toutes les données précédemment utilisées.

Cette situation soulève une difficulté fondamentale : lorsqu'un réseau apprend une nouvelle tâche, les paramètres ajustés pour cette tâche peuvent dégrader les connaissances acquises auparavant.

Ce phénomène est connu sous le nom d'**oubli catastrophique**.

MCCL s'intéresse principalement à la question suivante :

**Comment préserver les connaissances précédemment acquises tout en permettant au modèle d'intégrer progressivement de nouvelles informations ?**

Les expérimentations portent sur trois axes :

- La stabilité des représentations visuelles au fil des tâches.
- La préservation des connaissances acquises.
- Le compromis entre stabilité et plasticité du modèle.

## 2. Objectifs de recherche

| Axe | Question scientifique | Indicateurs |
|---|---|---|
| Oubli catastrophique | Dans quelle mesure l'apprentissage d'une nouvelle classe dégrade-t-il les performances précédentes ? | Forgetting, accuracy par tâche |
| Stabilité des représentations | Les représentations visuelles restent-elles pertinentes après plusieurs tâches ? | Similarité des représentations, performance par classe |
| Régularisation | EWC limite-t-il les modifications des connaissances précédemment acquises ? | Accuracy, oubli moyen |
| Rejeu d'expérience | La conservation d'exemples passés améliore-t-elle la rétention ? | Accuracy, forgetting |
| Mémoire duale | Une mémoire organisée en plusieurs niveaux améliore-t-elle la stabilité et l'acquisition de nouvelles connaissances ? | Accuracy, forgetting, transfert |

L'objectif n'est pas de supposer qu'une stratégie est systématiquement supérieure aux autres, mais de comparer leurs comportements dans un protocole expérimental contrôlé.

## 3. Protocole expérimental

### 3.1. Jeu de données

Le projet utilise un jeu de données de classification d'images de déchets comportant cinq catégories :

- Canette
- Organique
- Plastique
- Textile
- Verre

Les expériences sont organisées selon un scénario d'apprentissage incrémental par classes.

### 3.2. Scénario d'apprentissage

Le modèle apprend progressivement de nouvelles catégories, sans réentraîner systématiquement sur l'ensemble des données initiales.

Exemple de séquence expérimentale :

```text
Tâche 1 : apprentissage de 2 classes
          ↓
Tâche 2 : introduction de 2 nouvelles classes
          ↓
Tâche 3 : introduction de la dernière classe
          ↓
Évaluation finale sur les 5 classes
```

Après chaque tâche, les performances sont évaluées sur l'ensemble des classes déjà rencontrées.

Cette organisation permet d'observer l'évolution des performances et de mesurer les pertes de connaissances au fil de l'apprentissage.

### 3.3. Stratégies comparées

| Stratégie | Principe |
|---|---|
| Fine-tuning | Apprentissage successif sans mécanisme explicite de conservation |
| Joint Training | Entraînement sur l'ensemble des données, utilisé comme référence supérieure |
| Experience Replay | Conservation et réutilisation d'exemples des tâches précédentes |
| EWC | Protection des paramètres importants pour les tâches antérieures |
| Dual Memory | Combinaison d'une mémoire rapide et d'une mémoire consolidée |

**Dual Memory** constitue la piste méthodologique étudiée dans ce projet. Elle vise à distinguer la conservation des informations récentes de la consolidation des connaissances acquises plus durablement.

## 4. Architecture du modèle

L'architecture expérimentale repose sur DINOv2-Small comme extracteur de représentations visuelles, suivi d'une projection et d'un classifieur incrémental.

```text
              Image d'entrée
                    │
                    ▼
              DINOv2-Small
          Extracteur de caractéristiques
                    │
                    ▼
             Représentation
                visuelle
                    │
                    ▼
             Couche de projection
                    │
                    ▼
          Classifieur incrémental
                    │
                    ▼
             Prédiction de classe
```

### Composants

- **DINOv2-Small :** extraction de représentations visuelles à partir des images.
- **Projection :** adaptation des caractéristiques extraites à l'espace utilisé par le classifieur.
- **Classifieur :** prédiction des catégories connues, avec extension lors de l'introduction de nouvelles classes.
- **Mécanismes de mémoire :** conservation et réutilisation des connaissances selon la stratégie d'apprentissage choisie.

Le projet étudie notamment l'utilisation d'un encodeur préentraîné et gelé afin de mieux isoler le comportement des stratégies d'apprentissage continu.

## 5. Métriques d'évaluation

L'évaluation ne se limite pas à l'accuracy finale. Elle doit également mesurer la capacité du modèle à conserver les connaissances acquises.

| Métrique | Objectif |
|---|---|
| Accuracy globale | Mesurer les performances sur toutes les classes vues |
| Accuracy par classe | Observer les performances de chaque catégorie |
| Average Forgetting | Quantifier la dégradation des performances sur les anciennes tâches |
| Backward Transfer | Mesurer l'influence de l'apprentissage futur sur les tâches passées |
| Macro-F1 | Évaluer les performances en tenant compte des différentes classes |

Une attention particulière est accordée à l'évolution de la matrice des performances après chaque tâche.

## 6. Organisation du dépôt

```text
mccl/
├── configs/
│   ├── data/
│   ├── model/
│   ├── continual/
│   └── experiment/
│
├── data/
│   ├── raw/
│   └── splits/
│
├── src/
│   └── mccl/
│       ├── data/
│       ├── models/
│       ├── continual/
│       ├── training/
│       ├── evaluation/
│       └── utils/
│
├── scripts/
│   ├── prepare_data.py
│   ├── run_incremental.py
│   └── analyze_results.py
│
├── tests/
├── notebooks/
├── results/
└── README.md
```

## 7. Installation

```bash
git clone https://github.com/soirfaneabdallah/mccl.git
cd mccl

python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -e ".[dev]"
```

Les principales dépendances comprennent :

- PyTorch
- torchvision
- NumPy
- pandas
- scikit-learn
- PyYAML
- pytest

## 8. Reproductibilité expérimentale

Le projet accorde une importance particulière à la reproductibilité :

- Configuration des expériences centralisée.
- Graines aléatoires contrôlées.
- Séparation des données entre entraînement, validation et test.
- Conservation des configurations utilisées.
- Sauvegarde des checkpoints.
- Suivi des performances après chaque tâche.
- Tests unitaires des mécanismes d'apprentissage et de mémoire.

Les résultats doivent permettre de comparer les stratégies dans des conditions expérimentales cohérentes.

## 9. Feuille de route

- [x] Préparation des données et des classes.
- [x] Extraction de représentations visuelles avec DINOv2.
- [x] Mise en place d'un premier scénario d'apprentissage incrémental.
- [ ] Évaluation comparative du fine-tuning et du joint training.
- [ ] Implémentation et évaluation d'Experience Replay.
- [ ] Implémentation et évaluation d'EWC.
- [ ] Développement et évaluation de Dual Memory.
- [ ] Analyse comparative de l'oubli catastrophique.
- [ ] Étude de la stabilité des représentations visuelles.
- [ ] Reproductibilité sur plusieurs ordres de classes et graines aléatoires.

## 10. Références scientifiques

1. Kirkpatrick, J. et al. (2017). *Overcoming catastrophic forgetting in neural networks*. Proceedings of the National Academy of Sciences, 114(13), 3521–3526. https://doi.org/10.1073/pnas.1611835114

2. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex*. Psychological Review, 102(3), 419–457. https://doi.org/10.1037/0033-295X.102.3.419

3. Rusu, A. A. et al. (2016). *Progressive Neural Networks*. arXiv:1606.04671. https://arxiv.org/abs/1606.04671

4. Lopez-Paz, D., & Ranzato, M. (2017). *Gradient Episodic Memory for Continual Learning*. NeurIPS 2017. https://arxiv.org/abs/1706.08840

5. Rebuffi, S.-A., Kolesnikov, A., Sperl, G., & Lampert, C. H. (2017). *iCaRL: Incremental Classifier and Representation Learning*. CVPR 2017. https://arxiv.org/abs/1611.07725

6. Benna, M. K., & Fusi, S. (2016). *Computational principles of synaptic memory consolidation*. Nature Neuroscience, 19, 1697–1706. https://doi.org/10.1038/nn.4401

---

## Auteur

**Abdallah Houmadi SOIRFANE**

Master en Probabilités, Analyse, Statistique et Applications  
Université des Comores

GitHub : https://github.com/soirfaneabdallah

---

*Étudier comment les modèles apprennent, oublient et préservent leurs connaissances.*