# 🧠 Multi-Model Mental Health Prediction System

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/harshigupta2006/student-mental-health?scriptVersionId=298386173)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

A comprehensive machine learning pipeline that predicts **student mental health status** (Low / Medium / High risk) using multiple classification algorithms — including Logistic Regression, Random Forest, MLP Neural Network, XGBoost, and a Stacking Ensemble — with automated hyperparameter tuning via **Optuna**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Models](#models)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [License](#license)

---

## 🔍 Overview

Mental health among students is a growing concern in academic institutions worldwide. This project builds and benchmarks **five different classification models** to predict a student's mental health risk level from self-reported psychological symptom data.

The system:
- Classifies students into **Low**, **Medium**, or **High** mental health risk categories.
- Compares baseline models against Optuna-tuned variants.
- Uses a **Stacking Ensemble** (XGBoost + Random Forest → Logistic Regression) for improved robustness.
- Reports accuracy, precision, recall, F1-score, and AUC-ROC metrics per class.

---

## 📊 Dataset

The project uses **three Kaggle datasets** loaded from the `/kaggle/input/` directory:

| Dataset File | Description |
|---|---|
| `Student_Mental_Health_With_Status.csv` | Primary dataset — 600 rows × 12 columns with assigned mental health status labels |
| `Student_Mental_Health_.csv` | Supplementary student mental health survey data |
| `Combined Data.csv` | Combined mental health data for extended analysis |

### 📌 Dataset Columns

| Column | Description |
|---|---|
| `Timestamp` | Survey submission time |
| `Choose your gender` | Gender of the student |
| `Age` | Age of the student |
| `What is your course?` | Academic course/programme |
| `Your current year of Study` | Year of study (1–4) |
| `What is your CGPA?` | Cumulative Grade Point Average |
| `Marital status` | Marital status of the student |
| `Do you have Depression?` | Yes / No |
| `Do you have Anxiety?` | Yes / No |
| `Do you have Panic attack?` | Yes / No |
| `Did you seek any specialist for a treatment?` | Yes / No |
| `Mental Health Status` | **Target**: Low / Medium / High |

> **Dataset size:** 600 samples, 80/20 train-test split (stratified), 5-fold cross-validation for tuning.

---

## 🎯 Features

The models use **3 binary psychological symptom features** as input:

- `Do you have Depression?` (Yes → 1, No → 0)
- `Do you have Anxiety?` (Yes → 1, No → 0)
- `Do you have Panic attack?` (Yes → 1, No → 0)

**Target variable:** `Mental Health Status`
- `Low` → 0
- `Medium` → 1
- `High` → 2

Encoding is performed via `LabelEncoder` (scikit-learn) and manual Yes/No mapping.

---

## 🤖 Models

Five models are trained and evaluated:

### 1. 📈 Logistic Regression (Baseline)
- Multiclass classification using `LogisticRegression(max_iter=1000)`
- Serves as a linear baseline model

### 2. 🌲 Random Forest Classifier
- `n_estimators=200`, `max_depth=6`
- Ensemble of decision trees for robust classification

### 3. 🧬 MLP Neural Network
- `MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', max_iter=500)`
- Feedforward neural network with two hidden layers

### 4. ⚡ XGBoost Classifier
- Gradient boosted trees with `multi:softmax` / `multi:softprob` objective
- Tuned via Optuna for best generalization

### 5. 🏆 Stacking Ensemble (Hybrid)
- **Base learners:** XGBoost + Random Forest
- **Meta learner:** Logistic Regression
- Uses 5-fold cross-validation for stacking via `StackingClassifier`

---

## 🔧 Hyperparameter Tuning

[**Optuna**](https://optuna.org/) is used for automated hyperparameter search (50 trials each) on both Random Forest and XGBoost.

### Random Forest — Search Space

| Parameter | Range |
|---|---|
| `n_estimators` | 50 – 300 |
| `max_depth` | 3 – 15 |
| `min_samples_split` | 2 – 10 |
| `min_samples_leaf` | 1 – 5 |
| `max_features` | `sqrt`, `log2` |

**Best RF Parameters:** `n_estimators=121`, `max_depth=10`, `min_samples_split=8`, `min_samples_leaf=3`, `max_features='log2'`
**Best CV Accuracy:** `68.67%`

### XGBoost — Search Space

| Parameter | Range |
|---|---|
| `n_estimators` | 50 – 300 |
| `max_depth` | 3 – 10 |
| `learning_rate` | 0.01 – 0.30 |
| `subsample` | 0.6 – 1.0 |
| `colsample_bytree` | 0.6 – 1.0 |
| `gamma` | 0 – 5 |

**Best XGB Parameters:** `n_estimators=268`, `max_depth=7`, `learning_rate=0.161`, `subsample=0.613`, `colsample_bytree=0.973`, `gamma=2.710`
**Best CV Accuracy (stratified):** `71.25%`

---

## 📈 Results

### Model Accuracy Comparison

| Model | Accuracy |
|---|---|
| Logistic Regression (Baseline) | 66.67% |
| Random Forest (Baseline) | 66.67% |
| MLP Neural Network | 66.67% |
| Random Forest (Optuna-tuned) | 68.67% (CV) |
| XGBoost (Optuna-tuned, CV) | **71.25%** (CV) |
| XGBoost (Optuna-tuned, Test) | 66.67% |
| Stacking Ensemble (XGB + RF) | 68.33% |

### XGBoost — Detailed Classification Report (Test Set)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Low | 1.00 | 1.00 | 1.00 | 40 |
| Medium | 0.54 | 0.31 | 0.39 | 42 |
| High | 0.48 | 0.71 | 0.57 | 38 |
| **Weighted Avg** | **0.68** | **0.67** | **0.65** | **120** |

### XGBoost — AUC-ROC Scores (OVR)

| Class | AUC |
|---|---|
| Low | 1.0000 |
| Medium | 0.7631 |
| High | 0.7510 |
| **Overall (Macro)** | **0.8380** |
| **Overall (Weighted)** | **0.8382** |

> The **Low** class is predicted perfectly (AUC = 1.0), while Medium and High classes show moderate separation, suggesting potential for improvement with richer feature sets.

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `Python` | 3.12 | Core language |
| `pandas` | Latest | Data manipulation |
| `numpy` | Latest | Numerical operations |
| `scikit-learn` | 1.6 | ML models & preprocessing |
| `xgboost` | Latest | Gradient boosting |
| `optuna` | Latest | Hyperparameter optimization |
| `Jupyter Notebook` | Latest | Development environment |
| `Kaggle` | — | Cloud execution & datasets |

---

## 📁 Project Structure

```
Multi-Model-Mental-Health-Prediction-System/
│
├── Multi-Model.ipynb       # Main Jupyter Notebook (all models, training, evaluation)
├── README.md               # Project documentation
├── LICENSE                 # MIT License
└── .gitignore              # Git ignore rules
```

> **Note:** Datasets are sourced directly from Kaggle and are not stored in this repository. They are accessed via the `/kaggle/input/` directory when running on the Kaggle platform.

---

## 🚀 Getting Started

### ▶️ Run on Kaggle (Recommended)

Click the badge below to open the notebook directly in Kaggle:

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/harshigupta2006/student-mental-health?scriptVersionId=298386173)

### 💻 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HARSHIDS-4/Multi-Model-Mental-Health-Prediction-System.git
   cd Multi-Model-Mental-Health-Prediction-System
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas scikit-learn xgboost optuna jupyter
   ```

3. **Download the datasets** from Kaggle:
   - [Student Mental Health With Status](https://www.kaggle.com/datasets/9212496) (`sourceId: 14423349`)
   - [Combined Data](https://www.kaggle.com/datasets/9217764) (`sourceId: 14431564`)
   - [Student Health](https://www.kaggle.com/datasets/9283774) (`sourceId: 14535616`)

   Place the CSV files in a local `./input/` directory and update the file paths in the notebook accordingly.

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Multi-Model.ipynb
   ```

5. **Run all cells** (`Kernel → Restart & Run All`)

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**HARSHIDS-4**
- GitHub: [@HARSHIDS-4](https://github.com/HARSHIDS-4)
- Kaggle: [harshigupta2006](https://www.kaggle.com/harshigupta2006)

---

<p align="center">
  Made with ❤️ for mental health awareness in academia
</p>
