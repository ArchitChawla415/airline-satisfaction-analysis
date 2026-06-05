# ✈️ Airline Customer Satisfaction: Multi-Model Classification

An end-to-end machine learning project predicting airline customer satisfaction from a 129,880-row survey dataset. Compared four model families — Decision Tree, Logistic Regression, Random Forest, and a Voting Ensemble — with GridSearchCV hyperparameter tuning and Stratified K-Fold cross-validation throughout.

> **Best model: Random Forest — 95.44% accuracy, 95.81% F1 (95.55% mean F1 via 5-Fold CV)**

---

## 📌 Business Question

Given a customer's travel profile and in-flight service ratings, can we predict whether they were **satisfied** or **neutral/dissatisfied**? Accurate satisfaction prediction lets airlines identify which service dimensions most drive loyalty — and where to invest.

---

## 🗂️ Repository Structure

```
airline-satisfaction-analysis/
├── data/
│   └── Airlines.csv                        # 129,880 rows × 22 columns
├── notebooks/
│   ├── 01_Classification_Tree.ipynb        # Decision Tree baseline + GridSearch tuning
│   ├── 02_Logistic_Regression.ipynb        # Logistic Regression baseline
│   ├── 03_Logistic_Regression_Tuned.ipynb  # LR with GridSearch + Stratified K-Fold
│   ├── 04_Random_Forest.ipynb              # Random Forest + cross-validation
│   └── 05_Ensembles.ipynb                  # VotingClassifier combining all models
├── visuals/
│   ├── tree_high_res.png                   # Full decision tree visualization
│   └── Decision Tree Max Depth 8 Min Sample Leaf 40.png
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note on file paths:** Notebooks were originally developed locally and use absolute Windows paths (`C:\\Users\\archi\\...`). To run locally, update the `pd.read_csv(...)` call at the top of each notebook to `'../data/Airlines.csv'`.

---

## 📊 Dataset

**Source:** Airline Passenger Satisfaction dataset (Kaggle)

| Field | Description |
|---|---|
| `satisfaction` | Target — *satisfied* or *neutral or dissatisfied* |
| `Customer Type` | Loyal vs. disloyal customer |
| `Age` | Passenger age |
| `Type of Travel` | Business or personal |
| `Class` | Business, Eco, or Eco Plus |
| `Flight Distance` | Distance in miles |
| `Seat comfort`, `Food and drink`, `Inflight wifi service`, etc. | 14 service rating features (scale 0–5) |
| `Departure Delay in Minutes`, `Arrival Delay in Minutes` | Delay features |

**Size:** 129,880 rows × 22 columns

---

## 🔧 Methodology

### 1. Decision Tree (`01`)
- **Baseline** (max_depth=8, min_samples_leaf=40): 89.90% accuracy, 90.9977% F1
- **GridSearchCV** over `max_depth` [5,10,15,20], `min_samples_leaf` [1,2,4,6], `max_leaf_nodes` [None,10,20,30] — 64 candidates × 5 folds = 320 fits
- **Optimized** (max_depth=15, min_samples_leaf=4): **93.95% accuracy, 94.36% F1**
- **5-Fold Stratified CV** mean F1: **93.94%**

### 2. Logistic Regression (`02`, `03`)
- Baseline LR followed by GridSearchCV over `C` [0.01, 0.1, 1, 10, 100] and `penalty` [L1, L2]
- Best params: C=1, L1 penalty — cross-validated F1: **84.32%**
- Includes Gains Chart, Lift Chart, and ROC curve with AUC across folds

### 3. Random Forest (`04`)
- `n_estimators=500`, `random_state=1`
- **Accuracy: 95.44% | Precision: 96.73% | Recall: 94.90% | F1: 95.81% | Specificity: 96.10%**
- **5-Fold Stratified CV** mean F1: **95.55%** — best performing model

### 4. Voting Ensemble (`05`)
- `VotingClassifier` combining tuned Logistic Regression, Decision Tree, and Random Forest
- **Accuracy: 94.57% | F1: 94.99%**
- Includes individual model cross-validation and head-to-head comparison

---

## 📈 Results Summary

| Model | Accuracy | F1 Score | CV Mean F1 |
|---|---|---|---|
| Decision Tree (baseline) | 89.90% | 90.9977% | — |
| Decision Tree (tuned) | 93.95% | 94.36% | 93.94% |
| Logistic Regression (tuned) | — | — | 84.32% |
| **Random Forest** | **95.44%** | **95.81%** | **95.55%** |
| Voting Ensemble | 94.57% | 94.99% | — |

---

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| ML Modeling | `scikit-learn` (DecisionTreeClassifier, LogisticRegression, RandomForestClassifier, VotingClassifier) |
| Tuning | `GridSearchCV`, `StratifiedKFold`, `cross_val_score` |
| Evaluation | Accuracy, Precision, Recall, F1, Specificity, ROC-AUC, Gains/Lift Charts |
| Visualization | `matplotlib`, `graphviz` |
| Utilities | `dmba`, `scikit-plot` |

---

## ▶️ Getting Started

```bash
git clone https://github.com/ArchitChawla415/airline-satisfaction-analysis.git
cd airline-satisfaction-analysis
pip install -r requirements.txt
jupyter notebook
```

Run notebooks in order (01 → 05). Update the `pd.read_csv(...)` path at the top of each notebook to `'../data/Airlines.csv'` if running locally.

---

## 👥 Team

GSU CIS 8695 Final Project

- Archit Chawla
- Robby Connor
