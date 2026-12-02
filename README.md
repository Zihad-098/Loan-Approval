# 🏦 An Explainable Stacking Ensemble Framework for Loan Approval Prediction

<p align="center">
  <strong>Disagreement-Aware Feature Selection + RF–KNN Stacking Ensemble + Explainable AI</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-blue?style=for-the-badge&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/Accuracy-96.93%25-success?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/Explainable%20AI-SHAP%20%7C%20LIME-orange?style=for-the-badge" alt="Explainable AI"/>
  <img src="https://img.shields.io/badge/Research-ML%20Ensemble-purple?style=for-the-badge" alt="Research"/>
</p>

## 📌 Project Overview

Loan approval prediction is an important application of machine learning in the financial sector. Traditional loan assessment methods often rely on manual evaluation and conventional statistical techniques, which may not effectively handle complex applicant data.

This research proposes an **Explainable Stacking Ensemble Framework** that combines Disagreement-Aware Feature Selection (DAFS), Random Over-Sampling (ROS), ensemble learning, external validation, and Explainable Artificial Intelligence (XAI).

The primary objective is to improve loan approval prediction performance while maintaining model reliability, robustness, and interpretability.

The proposed framework achieved **96.93% test accuracy** and **99.58% ROC-AUC**, demonstrating strong predictive performance.

## 🎯 Research Objectives

- Develop a reliable machine learning framework for loan approval prediction.
- Introduce a Disagreement-Aware Feature Selection (DAFS) method.
- Reduce feature redundancy and improve feature selection stability.
- Address class imbalance using Random Over-Sampling (ROS).
- Develop a stacking ensemble using K-Nearest Neighbors (KNN), Random Forest (RF), and Logistic Regression (LR).
- Evaluate model performance through stratified cross-validation and independent testing.
- Validate generalization using external datasets.
- Improve model transparency using SHAP, LIME, and Permutation Feature Importance.

## 🧠 Proposed Methodology

The proposed framework consists of several integrated stages.

### 1. Data Preprocessing

The dataset undergoes preprocessing before model training.

- Data cleaning and consistency checking.
- Missing value and duplicate record inspection.
- Label encoding for categorical variables.
- Min-Max scaling for numerical features.
- Z-score standardization for scale-sensitive operations.
- Stratified 80/20 training and testing split.

### 2. Disagreement-Aware Feature Selection (DAFS)

DAFS is the proposed feature selection technique designed to identify stable and informative predictors.

It integrates three feature selection strategies:

| Technique | Purpose |
|---|---|
| Elastic Net Stability Selection | Identifies consistently selected features |
| Permutation Importance | Measures the contribution of individual features |
| Genetic Algorithm (GA) | Searches for optimal feature subsets |

Unlike conventional hybrid feature selection methods, DAFS penalizes disagreement among the three selection strategies.

This helps prioritize features that receive consistent importance across different selection methods.

**Selected Features (8):**

1. Person Income
2. Person Home Ownership
3. Loan Amount
4. Loan Interest
5. Loan Interest Rate
6. Loan Percent Income
7. Credit Score
8. Previous Loan Defaults On File

### 3. Class Imbalance Handling

Random Over-Sampling (ROS) is applied only to the training data to address class imbalance.

This prevents the test data from being affected by the oversampling procedure.

### 4. Stacking Ensemble Architecture

The proposed model uses a two-level stacking architecture.

**Base-Level Models:**
- K-Nearest Neighbors (KNN)
- Random Forest (RF)

**Meta-Level Model:**
- Logistic Regression (LR)

The predictions from KNN and Random Forest are passed to the Logistic Regression meta-learner, which combines their decision patterns to generate the final prediction.

This architecture leverages the complementary strengths of instance-based and tree-based learning.

### 5. Model Validation and Optimization

The framework uses:

- 10-fold Stratified Cross-Validation.
- Nested cross-validation for robust performance estimation.
- 3-fold randomized hyperparameter search.
- Held-out test evaluation.
- External validation using two independent datasets.

### 6. Explainable Artificial Intelligence (XAI)

To improve model transparency, three interpretation techniques are incorporated:

| Technique | Purpose |
|---|---|
| SHAP | Global feature impact and contribution analysis |
| LIME | Local explanation of individual predictions |
| Permutation Importance | Global feature sensitivity analysis |

These techniques help explain why a particular loan application receives an approval or rejection prediction.

## 🏗️ Framework Architecture

```text
             Loan Approval Dataset
                      |
                      ▼
              Data Preprocessing
                      |
                      ▼
           Disagreement-Aware
            Feature Selection
                  (DAFS)
                      |
                      ▼
              Random Over-
               Sampling
                  (ROS)
                      |
                      ▼
             Selected Features
                      |
                      ▼
              Stacking Ensemble
                      |
              ┌───────┴────────┐
              ▼                ▼
             KNN          Random Forest
              │                │
              └───────┬────────┘
                      ▼
              Logistic Regression
                Meta-Learner
                      |
                      ▼
              Final Prediction
                      |
             ┌────────┴────────┐
             ▼                 ▼
       Model Evaluation   Explainable AI
                          SHAP / LIME /
                       Permutation Importance
```

## 📊 Experimental Results

### 1. Cross-Validation Performance

The proposed stacking ensemble achieved the following 10-fold cross-validation results:

| Metric | Mean Score |
|---|---:|
| Accuracy | 96.72% |
| Precision | 96.76% |
| Recall | 96.72% |
| F1-Score | 96.72% |
| ROC-AUC | 99.51% |

Accuracy standard deviation: 0.21%.

ROC-AUC standard deviation: 0.09%.

### 2. Final Test Performance

<details>
<summary><strong>Click to view test performance</strong></summary>

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 96.93% |
| Precision | 96.96% |
| Recall | 96.93% |
| F1-Score | 96.93% |
| ROC-AUC | 99.58% |

</details>

### 3. Model Comparison

The proposed RF–KNN stacking ensemble was compared with individual classifiers and other ensemble combinations.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Random Forest | 96.14% | 99.51% |
| KNN | 93.62% | 96.65% |
| Extra Trees Classifier | 93.05% | 98.78% |
| RF + Extra Trees | 96.63% | 99.51% |
| KNN + Extra Trees | 95.60% | 99.15% |
| **RF + KNN (Proposed)** | **96.93%** | **99.58%** |

### 4. External Validation

The proposed framework was evaluated on two independent public loan approval datasets.

| External Dataset | Accuracy | ROC-AUC |
|---|---:|---:|
| Dataset 1 | 98.36% | 99.62% |
| Dataset 2 | 98.75% | 99.63% |

These results provide additional evidence of the framework's generalization capability across different datasets.

### 5. Ablation Study

An ablation study was conducted to investigate the individual and combined contributions of DAFS and ROS.

| Configuration | Accuracy |
|---|---:|
| DAFS without ROS | 77.78% |
| Without DAFS and ROS | 92.70% |
| ROS without DAFS | 92.31% |
| **DAFS + ROS** | **96.93%** |

The results demonstrate the importance of combining feature selection and class imbalance handling within the proposed framework.

## 📈 Explainability and Visualization

The framework incorporates several visual interpretation techniques:

- Confusion Matrix – evaluates correct and incorrect predictions.
- ROC Curve – compares classification performance.
- SHAP Summary Plot – identifies globally influential features.
- LIME Explanation – explains individual predictions.
- Permutation Feature Importance – measures global feature sensitivity.

The research identifies `previous_loan_defaults_on_file`, `loan_int_rate`, and `loan_percent_income` as important predictors.

## 🗂️ Dataset Information

The primary dataset is a synthetic loan approval classification dataset containing:

- 45,000 loan records.
- Mixed numerical and categorical features.
- Binary target variable: `loan_status`.
- `1` represents an approved application.
- `0` represents a rejected application.

**Primary Dataset:**

[Loan Approval Classification Dataset – Kaggle](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data)

**External Validation Datasets:**

1. [Loan Approval Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/ishan2106/loan-approval-prediction-dataset/data)
2. [Loan Approval Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/sanjamw/loan-approval-prediction-dataset)

## 🛠️ Technologies and Methods

The research methodology uses the following machine learning techniques and tools:

- Python
- Machine Learning
- Data Preprocessing
- Feature Selection
- Elastic Net
- Genetic Algorithm
- Permutation Importance
- Random Over-Sampling
- K-Nearest Neighbors (KNN)
- Random Forest (RF)
- Logistic Regression (LR)
- Stacking Ensemble Learning
- Stratified Cross-Validation
- Hyperparameter Optimization
- SHAP
- LIME

## ⚙️ Installation and Usage

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd YOUR_PROJECT_FOLDER
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### Step 5: Run the Project

Run the notebook or Python entry-point provided in the repository to reproduce the preprocessing, feature selection, model training, evaluation, and explainability experiments.

*Note: The exact execution command depends on the files included in the repository.*

## 📁 Suggested Repository Structure

```text
Loan-Approval-Prediction/
│
├── dataset/
│   └── loan_approval_dataset.csv
│
├── notebooks/
│   ├── data_preprocessing.ipynb
│   ├── feature_selection_DAFS.ipynb
│   ├── model_training.ipynb
│   ├── stacking_ensemble.ipynb
│   └── explainable_AI.ipynb
│
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── shap_summary.png
│   ├── lime_explanation.png
│   └── feature_importance.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

*This is a suggested structure; adjust it according to the actual repository files.*

## 🔬 Key Research Contributions

The major contributions of this research are:

1. **Novel DAFS Method:** A disagreement-aware feature selection strategy integrating Elastic Net stability, permutation importance, and Genetic Algorithm search.

2. **Stacking Ensemble Framework:** A combination of KNN and Random Forest with Logistic Regression as the meta-learner.

3. **Robust Evaluation:** Performance evaluation using stratified cross-validation, held-out testing, and external validation.

4. **Ablation Analysis:** Investigation of the combined contribution of DAFS and Random Over-Sampling.

5. **Explainable AI:** Integration of SHAP, LIME, and permutation importance to improve model transparency.

## 🚀 Future Research Directions

- Evaluation using more diverse and time-separated financial datasets.
- Further investigation of model calibration.
- Application-specific decision threshold optimization.
- Evaluation under real-world distribution shifts.
- Further improvements in fairness, reliability, and transparency.

## ⚠️ Limitations and Responsible Use

This research uses a synthetic loan approval dataset and public external benchmarks. Its reported performance should not be interpreted as proof of readiness for real-world lending decisions.

The framework is a research prototype, not a deployed financial decision system. Real-world applications would require additional validation, fairness assessment, calibration, regulatory review, and human oversight.

## 👨‍💻 Authors

**MD. Zihad Hossen** – First Author  
Department of Computer Science & Engineering  
Southeast University, Dhaka, Bangladesh

**Co-Authors:**
- Safayet Ullah – Southeast University
- Md. Zubayer Ahmed Shibly – Southeast University
- Ashfaqul Islam – Baylor University
- Khandaker Mohammad Mohi Uddin – Southeast University

## 📚 Research Paper

**Title:** An Explainable Stacking Ensemble Framework with Disagreement-Aware Feature Selection for Loan Approval Prediction

**Research Focus:** Machine Learning, Feature Selection, Stacking Ensemble Learning, Loan Approval Prediction, and Explainable AI.

## ⭐ Acknowledgements

We acknowledge the academic guidance and contributions of our research collaborators and the publicly available datasets used in this study.

---

<p align="center">
  <strong>If you find this research useful, please consider giving this repository a ⭐</strong>
</p>

<p align="center">
  © 2026 | Loan Approval Prediction Research Project
</p>
