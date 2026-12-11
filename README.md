# Employee Attrition Prediction | Machine Learning

A machine learning classification project that predicts **employee attrition** based on demographic, professional, financial, and workplace-related characteristics.

The project focuses on building and comparing two classification models, Logistic Regression and LightGBM, through a structured machine learning workflow, from initial data validation and preprocessing to model evaluation, comparison, and prediction submission.

## 🎯 Project Overview

The objective is to develop a binary classification model capable of predicting whether an employee will leave a company based on 27 input features.

**Target variable:** `attrition`

- `0` — No (employee stays).
- `1` — Yes (employee leaves).

**Dataset:**

- Training samples: 699,689
- Test samples: 299,867
- Input features: 27
- Validation split: 20%
- Random state: 42

**Kaggle Competition:** [Insert Kaggle Competition URL](https://www.kaggle.com/competitions/playground-series-s6e12/overview)

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- LightGBM

## ⚙️ Project Workflow

### 1. Data Loading & Validation

- Loaded training and testing datasets.
- Inspected dataset dimensions and feature distributions.
- Examined numerical statistics using `describe()`.
- Validated column alignment between training and testing datasets.
- Checked for missing values and duplicate records.
- Inspected numerical distributions and potential outliers.
- Generated boxplots for numerical feature analysis.
- Checked categorical features for rare values and inconsistencies.

### 2. Data Cleaning & Preprocessing

Initial data inspection did not identify missing values, invalid entries, or obvious data quality issues requiring manual cleaning.

Implemented a shared preprocessing pipeline for both classification models.

**Numerical features:**
- Missing value imputation using `SimpleImputer(strategy='mean')`.
- Feature standardization using `StandardScaler`.

**Categorical features:**
- Missing value imputation using `SimpleImputer(strategy='most_frequent')`.
- One-hot encoding using `OneHotEncoder(handle_unknown='ignore')`.

**Target encoding:**

Mapped target labels into binary numerical values:

- `No` → `0`
- `Yes` → `1`

**Pipeline integration:**

Used Scikit-learn's `Pipeline` and `ColumnTransformer` to combine preprocessing and model training into a single workflow.

### 3. Train-Validation Split

Implemented an **80/20 Train-Validation Split** to evaluate model performance on unseen observations.

- Training samples: 559,751
- Validation samples: 139,938
- Random state: 42

Both models were trained and evaluated using the same training and validation datasets to ensure a fair comparison.

### 4. Model Training & Evaluation

Trained two classification models:

**Model 1: Logistic Regression**

Used Logistic Regression as a baseline linear classification model.

Configuration:
- `penalty`: L2
- `C`: 1.0
- `solver`: lbfgs
- `max_iter`: 1000
- `class_weight`: None

**Model 2: LightGBM Classifier**

Used LightGBM, a gradient boosting framework, to capture nonlinear patterns and feature interactions.

Configuration:
- `n_estimators`: 300
- `learning_rate`: 0.05
- `num_leaves`: 31
- `max_depth`: -1

### 5. Model Comparison

Evaluated both models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Validation Results:**

| Metric | Logistic Regression | LightGBM |
| ------ | ------------------- | -------- |
| Accuracy | 0.84 | **0.85** |
| No F1-score | 0.91 | 0.91 |
| Yes Precision | 0.63 | 0.63 |
| Yes Recall | 0.30 | **0.32** |
| Yes F1-score | 0.41 | **0.43** |
| Macro F1-score | 0.66 | **0.67** |
| Weighted F1-score | 0.82 | 0.82 |
| ROC-AUC | 0.8315 | **0.8357** |

### 6. Final Model Selection

**Selected Model: LightGBM Classifier**

LightGBM demonstrated better overall validation performance compared with Logistic Regression.

It achieved:
- Higher accuracy: 0.85 compared with 0.84.
- Higher recall for employee attrition: 0.32 compared with 0.30.
- Higher F1-score for employee attrition: 0.43 compared with 0.41.
- Higher ROC-AUC: 0.8357 compared with 0.8315.

Although the performance improvement was relatively small, LightGBM performed better across the main evaluation metrics and was selected as the final model.

**Important observation:** Both models showed relatively low recall for the positive class (`Yes`). This indicates that identifying employees who leave remains challenging, partly due to the imbalanced target distribution.

### 7. Prediction & Submission

- Generated predictions for 299,867 unseen test samples.
- Selected the trained LightGBM Classifier for final predictions.
- Used `predict_proba()` to generate attrition probabilities.
- Extracted the probability of the positive class (`Yes = 1`).
- Preserved the original test IDs.
- Constructed the final submission DataFrame.

**Submission validation:**

| Check | Result |
| ----- | ------ |
| Submission rows | 299,867 |
| Submission columns | 2 |
| Missing values | 0 |
| Duplicate IDs | 0 |
| Prediction data type | float64 |
| Prediction range | 0–1 |

The final submission contains the columns `id` and `attrition`, with predicted probabilities between 0 and 1.

Exported the validated predictions to `submission.csv`.

## 📁 Project Structure

```text
SWYNEX-Machine-Learning-Model/
│
├── predicting_employee_attrition.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

Dataset files and generated submission files can be excluded from the repository using `.gitignore`.

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/harutyun0avanesyan/SWYNEX_predicting_employee_attrition
cd SWYNEX-Machine-Learning-Model
```

### 2. Install dependencies

Make sure Python is installed, then run:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the original dataset from the Kaggle competition:

[Open Kaggle Competition](https://www.kaggle.com/competitions/playground-series-s6e12/overview)

Place the following files in the project root directory:

```text
train.csv
test.csv
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `predicting_employee_attrition.ipynb` and run all cells.

The notebook will generate `submission.csv` containing the final employee attrition probabilities.

## 💡 Key Takeaways

This project provided practical experience with:

- Exploratory Data Analysis (EDA).
- Data validation and quality inspection.
- Numerical and categorical feature preprocessing.
- Missing value imputation.
- Feature standardization.
- One-hot encoding.
- Target label encoding.
- Scikit-learn Pipelines and ColumnTransformer.
- Train-validation splitting.
- Logistic Regression classification.
- LightGBM classification.
- Model comparison and selection.
- Classification metrics: precision, recall, F1-score, and accuracy.
- ROC-AUC evaluation.
- Prediction probability generation.
- Submission generation and validation.

---

**Author:** Harutyun Avanesyan

**Project Type:** Supervised Machine Learning | Binary Classification

**Internship:** SWYNEX Technologies | Task 2
