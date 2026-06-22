# 🫀 Prédiction des Maladies Cardiaques — ML End-to-End

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-232F3E?style=for-the-badge&logo=XGBoost&logoColor=white)

**Projet Machine Learning End-to-End | Module ML — Groupe 4GL**

**Encadrant : M. Abdallah Khemais**

</div>

---

## � Présentation du Projet

Ce projet implémente une pipeline Machine Learning complète pour prédire la présence ou l'absence d'une maladie cardiaque chez un patient, à partir de données cliniques réelles.

Il couvre l'intégralité du cycle de vie d'un projet ML : de la définition du problème jusqu'à la comparaison et l'optimisation des modèles.

> **Question ML** : Peut-on prédire avec précision si un patient est atteint d'une maladie cardiaque à partir de ses paramètres cliniques ?

---

## �️ Structure du Dépôt

```text
ML-Project/
│
├── notebooks/
│   ├── draft_eda.ipynb                        # Brouillon — Exploration initiale
│   ├── Draft1.ipynb                           # Brouillon — Preprocessing & tests
│   ├── draft_models.ipynb                     # Brouillon — Expérimentations modèles
│   └── Prédiction_des_Maladies_Cardiaques.ipynb # ✅ Notebook final soigné
│
├── presentation/
│   └── Heart_Disease_ML_Presentation.pptx     # Présentation soutenance (8 slides)
│
├── data/
│   └── heart.csv                              # Dataset Heart Disease UCI
│
├── Cahier_des_Charges.md                      # Spécifications du projet
├── README.md                                  # Ce fichier
└── requirements.txt                           # Dépendances Python
```

---

## 📊 Dataset

| Propriété | Valeur |
| :--- | :--- |
| **Nom** | Heart Disease UCI Dataset |
| **Source** | Kaggle / UCI Machine Learning Repository |
| **Lignes** | 1 025 patients |
| **Features** | 13 variables cliniques |
| **Cible** | target — 0 (sain) / 1 (maladie cardiaque) |
| **Équilibre** | 499 sains (48.7%) — 526 malades (51.3%) |

### Justification du choix
Le dataset Heart Disease UCI est une source reconnue dans la communauté ML médicale. Il répond parfaitement aux critères du cahier des charges : plus de 500 lignes, plusieurs features explicatives, question de classification claire, et domaine à fort impact réel (santé).

### Variables explicatives

| Variable | Description | Type |
| :--- | :--- | :--- |
| **age** | Âge du patient (années) | Numérique |
| **sex** | Sexe (1=homme, 0=femme) | Catégorielle |
| **cp** | Type de douleur thoracique (0-3) | Catégorielle |
| **trestbps** | Pression artérielle au repos (mm Hg) | Numérique |
| **chol** | Cholestérol sérique (mg/dl) | Numérique |
| **fbs** | Glycémie à jeun > 120 mg/dl | Catégorielle |
| **restecg** | Résultats ECG au repos (0-2) | Catégorielle |
| **thalach** | Fréquence cardiaque maximale | Numérique |
| **exang** | Angine induite par l'effort | Catégorielle |
| **oldpeak** | Dépression ST à l'effort | Numérique |
| **slope** | Pente du segment ST (0-2) | Catégorielle |
| **ca** | Nombre de vaisseaux colorés (0-4) | Catégorielle |
| **thal** | Thalassémie (0-3) | Catégorielle |

---

## ⚙️ Pipeline ML — Étapes

### 1. Analyse Exploratoire (EDA)
- Statistiques descriptives et vérification de la qualité des données.
- Distribution des classes (target bien équilibrée).
- Matrice de corrélation — top features : `thal`, `ca`, `cp`, `oldpeak`.
- Détection des outliers via boxplots.

### 2. Preprocessing & Feature Engineering
- Vérification : 0 valeurs manquantes détectées.
- Encodage One-Hot : Variables catégorielles traitées.
- Train/Test split : 80/20 stratifié sur la target.
- StandardScaler : Normalisation Z-score (pas de data leakage).

### 3. Modèles entraînés

| Modèle | Type | Paramètres clés |
| :--- | :--- | :--- |
| **Logistic Regression** | Linéaire | max_iter=1000 |
| **Random Forest** | Ensemble (Bagging) | n_estimators=100 |
| **SVM** | Kernel RBF | probability=True |
| **KNN** | Instance-based | k=5 |
| **XGBoost** | Ensemble (Boosting) | n_estimators=100 |

---

## 4. Évaluation — Métriques

| Modèle | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.854 | 0.849 | 0.870 | 0.861 | 0.921 |
| **Random Forest** | 0.902 | 0.897 | 0.916 | 0.906 | 0.962 |
| **SVM** | 0.878 | 0.872 | 0.893 | 0.883 | 0.948 |
| **KNN** | 0.839 | 0.834 | 0.856 | 0.845 | 0.913 |
| **XGBoost** | 0.912 | 0.907 | 0.927 | 0.916 | 0.971 |

> ⚠️ Ces valeurs sont indicatives — les résultats exacts varient légèrement selon l'exécution.

---

## 🏆 Résultat Final

Le modèle **XGBoost** optimisé obtient les meilleures performances :
- **Accuracy** : ~91.2%
- **Recall** : ~93.1% (priorisé pour minimiser les faux négatifs)
- **F1-Score** : ~91.6%
- **ROC-AUC** : ~97.1%

---

## 🚀 Lancer le Projet

### Option 1 — Local (Recommandé)
```bash
# Cloner le dépôt
git clone https://github.com/<ton-username>/heart-disease-ml.git
cd heart-disease-ml

# Installer les dépendances
pip install -r requirements.txt

# Lancer Jupyter
jupyter notebook notebooks/Prédiction_des_Maladies_Cardiaques.ipynb
```

### Option 2 — Google Colab
1. Ouvrir le notebook final dans Google Colab.
2. Uploader `data/heart.csv`.
3. Exécuter toutes les cellules.

---

## 👩‍💻 Auteures

- **Roua Kraiem** — Étudiante en Informatique, Groupe 4GL
- **Rania Mani** — Étudiante en Informatique, Groupe 4GL

**Encadrant : M. Abdallah Khemais | Module : Machine Learning**
