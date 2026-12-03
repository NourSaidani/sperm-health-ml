# Prediction of Altered Sperm Quality Using Machine Learning

Exploratory academic machine-learning study using the **Fertility** dataset from the UCI Machine Learning Repository (Dataset ID 244).

## Project overview

This project explores whether selected demographic, health, environmental and lifestyle-related factors can be used by machine-learning models to classify the dataset's sperm-quality label as **Normal (0)** or **Altered (1)**.

The dataset contains 100 observations, 9 predictor variables and a binary target. The class distribution in the project data is 88 Normal observations (88%) and 12 Altered observations (12%).

> **Important:** This is an exploratory academic experiment, not a medical diagnostic system. The dataset is small and strongly imbalanced; model performance is not sufficient to support clinical use.

## Dataset and provenance

- Source: [UCI Machine Learning Repository – Fertility (ID 244)](https://archive.ics.uci.edu/dataset/244/fertility)
- DOI: [10.24432/C5Z01Z](https://doi.org/10.24432/C5Z01Z)
- Source documentation describes observations from 100 volunteers and semen analysis according to WHO 2010 criteria.
- The original dataset is observational, not artificially generated.
- The local raw CSV was checked for dimensions and class counts (100 rows, 10 columns; 88 Normal and 12 Altered). This check is not a row-by-row provenance checksum of every processed file.

## Predictor variables

1. Season
2. Age
3. Childish diseases
4. Accident or trauma
5. Surgical intervention
6. High fevers
7. Alcohol consumption
8. Smoking habit
9. Sitting hours

## Models and evaluation

The final two-model comparison focuses on **XGBoost** and **Random Forest**. Evaluation includes stratified five-fold cross-validation and pooled out-of-fold (OOF) predictions.

Metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Stratified five-fold cross-validation

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.790 ± 0.037 | 0.197 ± 0.167 | 0.300 ± 0.267 | 0.237 ± 0.205 | 0.687 ± 0.091 |
| Random Forest | 0.850 ± 0.063 | 0.200 ± 0.400 | 0.133 ± 0.267 | 0.160 ± 0.320 | 0.704 ± 0.083 |

Random Forest has higher mean accuracy and ROC-AUC in this comparison, while XGBoost has higher mean recall and F1-score. The standard deviations show variation across folds.

### Pooled out-of-fold results at the default threshold

| Model | TN | FP | FN | TP | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 75 | 13 | 8 | 4 | 0.790 | 0.235 | 0.333 | 0.276 | 0.697 |
| Random Forest | 83 | 5 | 10 | 2 | 0.850 | 0.286 | 0.167 | 0.211 | 0.692 |

At the default threshold, XGBoost identifies 4 of the 12 Altered observations and Random Forest identifies 2. XGBoost produces more false positives; Random Forest is more conservative but misses more Altered observations.

## Results files

- [Cross-validation comparison](results/tables/final_cv_comparison.csv)
- [Pooled OOF comparison](results/tables/final_oof_comparison.csv)
- [Feature importance values](results/tables/final_feature_importance.csv)
- [Threshold analysis](results/tables/final_threshold_analysis.csv)
- [Confusion analysis](results/tables/confusion_analysis.csv)

See the [results directory](results/) for supporting material.

## Threshold analysis: interpretation caution

Thresholds were explored using pooled OOF probabilities. At threshold 0.20, both models identify 8 of 12 Altered observations, with many false positives. These thresholds are exploratory and were not independently validated; none should be described as clinically optimal.

**Known consistency issue requiring verification:** the supplied pooled OOF comparison reports Random Forest TN=83, FP=5, FN=10, TP=2, while the threshold-analysis CSV reports at threshold 0.50 TN=83, FP=5, FN=9, TP=3. These cannot both describe the same set of pooled predictions. The discrepancy is intentionally documented rather than silently reconciled. Verify the prediction arrays and regenerate the affected outputs before final submission.

## Feature importance

Feature importance was extracted from models fitted on the complete cleaned dataset. It describes how each fitted model used the predictors; it does not establish causation or clinical significance.

The final XGBoost and Random Forest feature-importance charts should be stored in [results/figures](results/figures/).

## Repository structure

```text
sperm-health-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py
├── index.html
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── xgboost_sperm_health.json
├── notebooks/
│   └── sperm_health_analysis.ipynb
├── figures/                 # Existing exploratory figures
├── results/
│   ├── figures/             # Final comparison figures
│   ├── tables/              # Exported experimental results
│   └── reports/             # Final written report
└── presentation/            # Presentation source file, when added
```

## Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Open and run the analysis notebook in `notebooks/`. Check the notebook's data paths and package versions before reproducing the experiments.

## Limitations

- Only 100 observations are available.
- The target is imbalanced (88 Normal versus 12 Altered).
- Minority-class precision, recall and F1-score are unstable with so few positive observations.
- The models show limited ability to identify Altered cases.
- Feature importance is not causal evidence.
- Threshold exploration is not independent validation.
- These experiments do not establish clinical effectiveness or diagnostic reliability.

## Conclusion

XGBoost identifies more Altered observations at the default threshold, while Random Forest produces fewer false positives and higher mean accuracy in cross-validation. Neither model demonstrates sufficiently reliable performance for medical use. Larger, more representative data and independent validation are required before stronger conclusions can be drawn.

## Reference

Gil, D., & Girela, J. (2012). *Fertility* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5Z01Z
