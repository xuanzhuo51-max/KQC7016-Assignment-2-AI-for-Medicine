# Diabetes Risk Prediction & Patient Phenotyping

**KQC 7016 — AI for Medicine · Assignment 2 · Semester 2, 2025/2026**

An end-to-end AI pipeline on the Pima Indians Diabetes dataset that combines three
analytics methods:

1. **Supervised classification** — predict diabetes onset (Logistic Regression vs.
   Random Forest vs. Gradient Boosting).
2. **Unsupervised clustering** — K-Means patient phenotyping into clinically
   distinct subgroups.
3. **Association rule mining** — Apriori IF-THEN rules linking clinical-feature
   combinations to a diabetes diagnosis.

## Key results

| Stage | Result |
|-------|--------|
| Best classifier | Random Forest — ROC-AUC **0.83**, Accuracy 0.77, Recall 0.74 |
| Top predictors | Glucose (33%), BMI (18%), Age (13%) |
| Phenotypes (k=3) | C0 older/high-risk (53% diabetic), C1 young/low-risk (10%), **C2 young-obese hidden high-risk (47%)** |
| Top association rule | Obese + Prediabetic glucose → Diabetes (**conf 80%, lift 2.3** vs 35% base rate) |

The standout clinical insight: cluster **C2** is young (mean age 28) yet severely
obese and insulin-resistant, carrying nearly the same diabetes burden as much older
patients — a high-risk group that age-based screening would miss.

## Repository structure

```
diabetes-ai/
├── data/pima.csv          # dataset (768 patients, 8 features)
├── src/analysis.py        # classification + clustering: EDA → preprocessing → models
├── src/association_rules.py  # Apriori association rule mining (Method 3)
├── figures/               # all 15 generated figures
├── results/               # metrics.json + rules.json (machine-readable results)
├── build_report.js        # generates the technical report (.docx)
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/analysis.py            # classification + clustering → figures + metrics.json
python src/association_rules.py   # association rules → fig14/15 + rules.json
```

## Methodology notes

- Physiologically impossible zeros (Glucose, BloodPressure, SkinThickness, Insulin,
  BMI) are recoded as missing and median-imputed.
- Outliers handled by IQR winsorisation; features standardised.
- **All preprocessing is fitted on the training split only** (no data leakage).
- Classifiers evaluated with 5-fold stratified CV + a held-out 20% test set.
- `k` for K-Means chosen via elbow + silhouette; `k=3` selected for clinical
  interpretability.

## Data source

Smith, J.W., et al. (1988). *Using the ADAP learning algorithm to forecast the onset
of diabetes mellitus.* Proc. Annual Symposium on Computer Application in Medical Care.
