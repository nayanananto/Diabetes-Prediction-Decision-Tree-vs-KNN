# 🩺 Diabetes Prediction — Decision Tree vs KNN

> A machine learning assignment by **Ananto Nayan Bala**  
> Binary classification on the Pima Indians Diabetes Dataset

---

## 📋 Project Overview

This project builds and compares two supervised learning classifiers to predict whether a patient has diabetes:

- **Decision Tree Classifier**
- **K-Nearest Neighbours (KNN) Classifier**

The pipeline covers everything from data loading and exploratory analysis to model evaluation and hyperparameter tuning, using the well-known [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

---

## 📁 Repository Structure

```
├── assignment.ipynb          # Main Jupyter Notebook (full workflow)
├── pima-data.csv             # Dataset (768 patient records)
└── README.md                 # This file
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Records | 768 |
| Input features | 8 |
| Target | `diabetes` (0 = non-diabetic, 1 = diabetic) |
| Non-diabetic (0) | 500 (65.1%) |
| Diabetic (1) | 268 (34.9%) |

### Features Used

| Feature | Description |
|---|---|
| `num_preg` | Number of pregnancies |
| `glucose_conc` | Plasma glucose concentration |
| `diastolic_bp` | Diastolic blood pressure (mm Hg) |
| `insulin` | 2-hour serum insulin (mu U/ml) |
| `bmi` | Body mass index (kg/m²) |
| `diab_pred` | Diabetes pedigree function |
| `age` | Age in years |
| `skin` | Derived skin measurement |

---

## 🔧 Workflow

```
Load Data → Explore → Encode Target → Select Features
     → Train/Test Split (72/28) → Impute Missing Values
         → Train Models → Evaluate → Tune Hyperparameters → Compare
```

### Steps in Detail

1. **Data Loading** — Read `pima-data.csv` with Pandas
2. **Exploration** — `df.head()`, `df.info()`, `df.describe()`
3. **Target Encoding** — Map `True/False` → `1/0`
4. **Train-Test Split** — 72% train, 28% test (`random_state=10`)
5. **Imputation** — `SimpleImputer(strategy='mean')` fitted on train set only
6. **Baseline Training** — Decision Tree (`max_depth=1`), KNN (`k=1`)
7. **Evaluation** — Accuracy, Precision, Recall, F1 Score
8. **Hyperparameter Tuning** — Depth sweep (1–19) and k sweep (1–39)
9. **Visualisation** — F1 score vs. hyperparameter line charts

---

## 📈 Results

### Baseline Comparison

| Metric | Decision Tree (depth=1) | KNN (k=1) |
|---|---|---|
| Accuracy | 0.6944 | 0.6667 |
| Precision | 0.7179 | 0.5932 |
| Recall | 0.3373 | 0.4217 |
| **F1 Score** | **0.4590** | **0.4930** |

> ✅ KNN (k=1) performs better at baseline by F1 score.

---

### After Hyperparameter Tuning

| Model | Best Setting | Best F1 Score |
|---|---|---|
| Decision Tree | `max_depth = 4` | **0.6909** |
| KNN | `n_neighbors = 7` | 0.5594 |

> ✅ **Decision Tree (depth=4) wins** after tuning — a +0.23 improvement over its baseline.

---

## 📉 Visualisations

The notebook generates two plots:

| Chart | What it shows |
|---|---|
| Depth vs F1 Score | F1 peaks at depth=4 for Decision Tree |
| K vs F1 Score | F1 peaks at k=7 for KNN |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

### Run the Notebook

```bash
jupyter notebook assignment.ipynb
```

Make sure `pima-data.csv` is in the same directory as the notebook.

---

## 🧰 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Primary language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| scikit-learn | ML pipeline (split, imputer, classifiers, metrics) |
| Matplotlib | Plotting |
| Jupyter Notebook | Development environment |

---

## 💡 Key Takeaways

- **F1 score > accuracy** for imbalanced datasets — don't be fooled by high accuracy alone.
- **Hyperparameter tuning is critical** — Decision Tree nearly doubled its F1 score by adjusting depth.
- **KNN is scale-sensitive** — applying `StandardScaler` before KNN could further improve its performance.
- **Impute after splitting** — always fit the imputer on training data only to prevent data leakage.

---

## 🔮 Future Improvements

- [ ] Apply feature scaling (StandardScaler) before KNN
- [ ] Explore ensemble methods (Random Forest, Gradient Boosting, XGBoost)
- [ ] Use cross-validation instead of a single train-test split
- [ ] Address class imbalance with SMOTE or class-weight tuning
- [ ] Try advanced imputation strategies (KNN-Imputer, MICE)
- [ ] Add a confusion matrix and ROC-AUC evaluation

---

## 👤 Author

**Ananto Nayan Bala**

---

## 📄 License

This project is for academic/educational purposes.
