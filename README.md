# Rare Genetic Disease Screening — Class Imbalance Strategies

An end-to-end machine learning case study (**Case Study 51**) exploring how class-imbalance strategies and threshold tuning affect rare-event screening at a **1-in-500 (0.20%)** prevalence, accompanied by a Streamlit demonstration app.

> **Simulation Disclaimer:** This project uses a **100% synthetic dataset** (`synthetic_rare_disease_1_in_500.csv`) with 50,000 simulated records (100 simulated positive cases and 49,900 simulated healthy controls). All features are invented assumptions with no real medical units. Results illustrate class-imbalance behavior only and **must not** be interpreted as real clinical performance or medical diagnoses.

---

## Project Highlights

- **Leakage-Free Workflow:** Stratified **60% / 20% / 20%** split (Train: 30,000 | Validation: 10,000 | Test: 10,000) performed **before** any preprocessing or resampling. Imputation (`median`) and scaling (`StandardScaler`) are fit strictly on training data.
- **Fair Strategy Comparison:** Compares five approaches using the same split and classifier (`LogisticRegression`, `max_iter=1000`):
  1. Baseline (No Resampling)
  2. Random Undersampling
  3. Random Oversampling (by duplication)
  4. SMOTE (Synthetic Oversampling)
  5. Class Weighting (`balanced`)
- **Imbalance-Aware Evaluation:** Evaluates with Precision–Recall curves, **PR-AUC**, **Recall at fixed Precision (`>= 0.25`)**, **F1**, **FPR**, and **Confusion Matrices**, illustrating why **Accuracy (~99.6–99.8%)** and **ROC-AUC (~0.975–0.991)** look deceptively optimistic on 1-in-500 data.
- **Validation-Only Threshold Tuning:** Decision thresholds are selected on the validation split only and evaluated once on the untouched test split.

---

## Measured Results on Untouched Simulated Test Split (`n = 10,000`: `20` cases, `9,980` controls)

Thresholds were tuned on the validation split (`n = 10,000`, `20` cases) for `Precision >= 0.25`:

| Strategy | Val Threshold | Precision | Recall | F1 | FPR | Accuracy | PR-AUC | ROC-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (No Resampling)** *(Selected)* | **0.0484** | **0.2745** | **0.7000** | **0.3944** | **0.0037** | **0.9957** | **0.6442** | **0.9912** | **9943 / 37 / 6 / 14** |
| Random Undersampling | 0.9996 | 0.4091 | 0.4500 | 0.4286 | 0.0013 | 0.9976 | 0.3859 | 0.9746 | 9967 / 13 / 11 / 9 |
| Random Oversampling | 0.9789 | 0.3023 | 0.6500 | 0.4127 | 0.0030 | 0.9963 | 0.6121 | 0.9892 | 9950 / 30 / 7 / 13 |
| SMOTE | 0.9823 | 0.3250 | 0.6500 | 0.4333 | 0.0027 | 0.9966 | 0.6193 | 0.9886 | 9953 / 27 / 7 / 13 |
| Class Weighting (Balanced) | 0.9794 | 0.3095 | 0.6500 | 0.4194 | 0.0029 | 0.9964 | 0.6136 | 0.9891 | 9951 / 29 / 7 / 13 |

---

## Repository Structure

```text
├── rare_disease_screening.ipynb        # Main notebook: EDA, split, training, evaluation, plots & artifact export
├── app.py                              # Streamlit frontend for interactive CSV screening demo
├── synthetic_rare_disease_1_in_500.csv # Simulated 50,000-row dataset (100 cases, 49,900 controls)
├── synthetic_demo_input_template.csv   # 10-row sample input CSV (target column omitted)
├── artifacts/
│   └── screening_bundle.joblib         # Saved preprocessor, selected classifier, and validation threshold
├── assets/
│   └── bg_dna.jpg                      # Background image used by the Streamlit app
├── .streamlit/
│   └── config.toml                     # Streamlit theme configuration
└── requirements.txt                    # Python package dependencies
```

---

## Getting Started

### 1. Set Up Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
Open `rare_disease_screening.ipynb` in VS Code or Jupyter (select the `.venv` Python kernel) and run all cells:
```bash
jupyter notebook rare_disease_screening.ipynb
```
Running the notebook reproduces all tables/plots and regenerates `artifacts/screening_bundle.joblib` and `synthetic_demo_input_template.csv`.

### 3. Launch the Streamlit Demo App
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser. In the app, you can:
- Download `synthetic_demo_input_template.csv`
- Upload a CSV (or click **Run predictions** directly to test the included sample)
- View row-by-row model scores, predicted labels (`Simulated case (1)` / `Simulated control (0)`), summary counts, and download the predictions as a CSV.
