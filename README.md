<div align="center">

# 🍃 Classification de feuilles d'arbres par CNN

**Reconnaître l'espèce d'un arbre à partir de la photo d'une de ses feuilles grâce à un réseau de neurones convolutif.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![LaTeX](https://img.shields.io/badge/Rapport-LaTeX-008080?logo=latex&logoColor=white)

| 🎯 Objectif | 🌿 4 classes | 🌳 32 classes |
|:---:|:---:|:---:|
| précision **> 75 %** | **96,8 %** de précision | **91,5 %** de précision |

[📄 Lire le rapport complet (PDF)](report/rapport.pdf)

</div>

---

## 📑 Sommaire

- [Présentation](#-présentation)
- [Données](#-données)
- [Chaîne de traitement](#%EF%B8%8F-chaîne-de-traitement)
- [Architectures testées](#-architectures-testées)
- [Résultats](#-résultats)
- [Ce que montrent les résultats](#-ce-que-montrent-les-résultats)
- [Installation et utilisation](#-installation-et-utilisation)
- [Structure du dépôt](#-structure-du-dépôt)
- [Pistes d'amélioration](#-pistes-damélioration)
- [Auteure](#-auteure)

---

## 🔎 Présentation

Projet réalisé dans le cadre du module **Méthodes d'apprentissage** (2ᵉ année du cycle ingénieur,
[ENSEM](https://ensem.univ-lorraine.fr/) Nancy, Ingénierie des Systèmes Numériques, parcours Systèmes Autonomes).

L'objectif est de concevoir un **réseau de neurones convolutif (CNN)** qui classe des images de feuilles
d'arbres avec une précision supérieure à **75 %** sur des images jamais vues.
Deux problèmes ont été traités :

- 🌿 **4 classes** : 620 images ;
- 🌳 **32 classes** : 4 955 images.

La démarche est **itérative** : on part d'un modèle minimal, on lit les courbes d'apprentissage pour
repérer le surapprentissage, puis on fait évoluer l'architecture.

```mermaid
flowchart LR
    A[Préparation<br/>des données] --> B[Modèle<br/>simple]
    B --> C[Entraînement<br/>20 époques]
    C --> D[Analyse<br/>des courbes]
    D --> E[Évaluation<br/>sur le test]
    D -. surapprentissage ou<br/>précision insuffisante .-> B
    style A fill:#EEF7F1,stroke:#2E7D4F
    style B fill:#EEF7F1,stroke:#4CA36B
    style C fill:#E6F3F4,stroke:#1F7A80
    style D fill:#FDF4E1,stroke:#E0A526
    style E fill:#FBEAE7,stroke:#D1543F
```

---

## 🗂 Données

Les images sont rangées dans **un dossier par classe** : le nom du dossier sert d'étiquette.
Toutes les images font **175 × 175 pixels**.

| Base | Classes | Images | Particularité |
|---|:---:|:---:|---|
| `Leaf` | 4 | 620 | base équilibrée (148 à 160 images par classe) |
| `Imagors` | 32 | 4 955 | images originales et recadrées, chacune en 4 orientations (0°, 90°, 180°, 270°) |

<details>
<summary><b>Détail de la base à 4 classes</b></summary>

| Classe | Images |
|---|:---:|
| bitter orange | 160 |
| rose | 148 |
| sweet potato | 152 |
| vieux garcon | 160 |
| **Total** | **620** |

</details>

> ℹ️ Les bases d'images ne sont **pas incluses** dans le dépôt. L'arborescence attendue est décrite dans
> [`data/README.md`](data/README.md) : n'importe quelle base de feuilles organisée de la même façon fonctionne.

---

## ⚙️ Chaîne de traitement

```mermaid
flowchart LR
    A["📁 Dossiers<br/>1 dossier = 1 classe"] --> B["image_dataset_from_directory<br/>175×175"]
    B --> C["unbatch()"]
    C --> D["split_dataset<br/>70 / 20 / 10 %"]
    D --> E["d2n()<br/>tenseurs → NumPy"]
    E --> F["÷ 255<br/>+ one-hot"]
    F --> G["🧠 CNN"]
```

| Ensemble | Part | Rôle |
|---|:---:|---|
| Entraînement | 70 % | apprendre les poids du réseau |
| Validation | 20 % | régler les hyperparamètres, surveiller le surapprentissage |
| Test | 10 % | mesurer la performance finale sur des images jamais vues |

Tous les modèles utilisent l'optimiseur **Adam**, la perte **entropie croisée catégorielle**
et sont entraînés sur **20 époques**.

---

## 🧠 Architectures testées

| Modèle | Classes | Architecture | Paramètres | Batch |
|---|:---:|---|---:|:---:|
| CNN simple | 4 | Conv(20) → Pool → Flatten → Dense(4) | 605 784 | 32 |
| Architecture 1 | 32 | Conv(20) → Pool → Flatten → Dense(32) | 4 844 452 | 32 |
| Architecture 2 | 32 | 3 × [Conv → Pool] (20 → 30 → 40) → Flatten → Dense(32) | 572 042 | 32 |
| **Architecture 3** | **32** | **4 × [Conv → Pool] (20 → 30 → 40 → 60) → Dense(128) → Dropout(0,42) → Dense(32)** | **789 446** | **16** |

Toutes les convolutions utilisent des filtres **2 × 2** avec activation **ReLU**, et chaque pooling est un **max-pooling 2 × 2**.

### Modèle final (architecture 3)

<p align="center">
  <img src="docs/architecture.png" alt="Architecture du modèle final" width="95%">
</p>

```python
model = keras.Sequential([
    layers.Conv2D(20, (2, 2), activation="relu", input_shape=(175, 175, 3), padding="valid"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(30, (2, 2), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(40, (2, 2), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(60, (2, 2), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.42),
    layers.Dense(32, activation="softmax"),
])
```

---

## 📊 Résultats

| Modèle | Classes | Précision (test) | Perte (test) | Temps d'entraînement |
|---|:---:|:---:|:---:|:---:|
| CNN simple | 4 | **96,8 %** | 0,037 | 24 s |
| Architecture 1 | 32 | 81,2 % | 0,684 | 222 s |
| Architecture 2 | 32 | 90,1 % | 0,493 | 295 s |
| **Architecture 3** | **32** | **91,5 %** ✅ | **0,230** | **314 s** |

<p align="center">
  <img src="docs/results.png" alt="Précision et temps d'entraînement des modèles" width="95%">
</p>

<details>
<summary><b>Courbes d'apprentissage du modèle final</b></summary>
<br>
<p align="center">
  <img src="docs/training_curves_final.png" alt="Courbes d'apprentissage de l'architecture 3" width="75%">
</p>

En haut, les données d'entraînement ; en bas, les données de validation. Les deux précisions
restent proches (environ 1 point d'écart) et la perte de validation est stable.

</details>

---

## 💡 Ce que montrent les résultats

- **4 classes : un modèle simple suffit.** Une seule convolution atteint 96,8 % en 24 s. Un réseau plus profond ne ferait qu'augmenter le temps de calcul.
- **La profondeur compte plus que la taille.** Passer de 1 à 3 blocs convolutifs fait gagner **près de 9 points** tout en divisant le nombre de paramètres par **8,5**, car les poolings successifs réduisent fortement la taille du vecteur aplati.
- **Le dropout limite le surapprentissage.** L'écart entre entraînement et validation passe d'environ **18 points** (architecture 1) à environ **1 point** (architecture 3), et la perte de test est divisée par plus de deux par rapport à l'architecture 2.
- **Le coût reste modéré.** Le modèle final ne demande que 6 % de temps d'entraînement en plus que l'architecture 2.

---

## 🚀 Installation et utilisation

```bash
# 1. Cloner le dépôt
git clone https://github.com/Ibtissam567/leaf-classification.git
cd leaf-classification

# 2. (Optionnel) Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

Ensuite :

1. Placer les images dans `data/` en suivant [`data/README.md`](data/README.md).
2. Dans le script choisi, remplacer `YOUR_PATH_TO_THE_DATASET` par le chemin de la base.
3. Lancer l'entraînement :

```bash
python src/Code4Classes.py     # base à 4 classes
python src/Code32Classes.py    # base à 32 classes (modèle final, sauvegardé dans leaf_model.keras)
```

Chaque script affiche la précision et la perte sur le jeu de test ainsi que le temps d'entraînement.

---

## 📁 Structure du dépôt

```text
leaf-classification/
├── README.md
├── requirements.txt
├── src/
│   ├── Code4Classes.py          # CNN simple, 4 classes
│   └── Code32Classes.py         # modèle final, 32 classes
├── report/
│   ├── rapport.pdf              # compte rendu complet
│   └── latex/                   # sources LaTeX du rapport (xelatex rapport.tex)
│       ├── rapport.tex
│       └── figures/
├── docs/                        # images utilisées dans ce README
└── data/
    └── README.md                # arborescence attendue des images
```

---

## 🔭 Pistes d'amélioration

- [ ] Matrice de confusion pour repérer les espèces les plus souvent confondues
- [ ] Arrêt anticipé (*early stopping*) sur `val_loss`
- [ ] Augmentation de données à la volée (`RandomZoom`, `RandomContrast`…)
- [ ] Placer les 4 rotations d'une même feuille dans le même ensemble
- [ ] `BatchNormalization` pour stabiliser l'entraînement
- [ ] Apprentissage par transfert (MobileNet, ResNet…)

---

## 👩‍💻 Auteure

**Ibtissam EDDADSI**
Élève ingénieure à l'ENSEM Nancy — Ingénierie des Systèmes Numériques, parcours Systèmes Autonomes

[![Portfolio](https://img.shields.io/badge/Portfolio-ibtissam--eddadsi.surge.sh-2E7D4F)](https://ibtissam-eddadsi.surge.sh/)
[![GitHub](https://img.shields.io/badge/GitHub-Ibtissam567-181717?logo=github)](https://github.com/Ibtissam567)
