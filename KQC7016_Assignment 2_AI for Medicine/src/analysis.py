"""
End-to-end AI-for-Medicine pipeline
Diabetes Risk Prediction (classification) + Patient Phenotyping (clustering)
Dataset: Pima Indians Diabetes (768 patients, 8 clinical features)

Run:  python src/analysis.py
Outputs: figures/*.png  and  results/metrics.json
"""
import json, warnings, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             classification_report, silhouette_score)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_style("whitegrid")
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
results = {}

# ----------------------------------------------------------------------------
# 1. LOAD
# ----------------------------------------------------------------------------
cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"]
df = pd.read_csv(os.path.join(HERE, "data", "pima.csv"), header=None, names=cols)
print("Loaded:", df.shape)
results["n_samples"], results["n_features"] = int(df.shape[0]), int(df.shape[1] - 1)
results["class_balance"] = df["Outcome"].value_counts().to_dict()

# ----------------------------------------------------------------------------
# 2. DATA QUALITY  -- physiologically impossible zeros are hidden missing values
# ----------------------------------------------------------------------------
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
miss_report = {}
for c in zero_as_missing:
    n0 = int((df[c] == 0).sum())
    miss_report[c] = {"zeros": n0, "pct": round(100 * n0 / len(df), 1)}
    df[c] = df[c].replace(0, np.nan)
results["missing_report"] = miss_report
print("Hidden-missing report:", miss_report)

# ----------------------------------------------------------------------------
# 3. EDA FIGURES
# ----------------------------------------------------------------------------
# 3a. class balance
fig, ax = plt.subplots(figsize=(5, 4))
vc = df["Outcome"].value_counts().sort_index()
ax.bar(["No diabetes (0)", "Diabetes (1)"], vc.values, color=[PALETTE[0], PALETTE[1]])
for i, v in enumerate(vc.values):
    ax.text(i, v + 5, f"{v}\n({100*v/len(df):.1f}%)", ha="center", fontweight="bold")
ax.set_ylabel("Number of patients"); ax.set_title("Class Distribution")
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_class_balance.png", dpi=140); plt.close()

# 3b. missingness
fig, ax = plt.subplots(figsize=(6, 4))
mp = pd.Series({k: v["pct"] for k, v in miss_report.items()}).sort_values()
ax.barh(mp.index, mp.values, color=PALETTE[3])
for i, v in enumerate(mp.values):
    ax.text(v + 0.5, i, f"{v}%", va="center")
ax.set_xlabel("% missing (hidden zeros)"); ax.set_title("Missing Values by Feature")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_missingness.png", dpi=140); plt.close()

# 3c. distributions by outcome
feats = cols[:-1]
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, c in zip(axes.ravel(), feats):
    for o, col in zip([0, 1], [PALETTE[0], PALETTE[1]]):
        ax.hist(df[df.Outcome == o][c].dropna(), bins=20, alpha=0.55, color=col,
                label=f"Outcome={o}", density=True)
    ax.set_title(c); ax.legend(fontsize=7)
plt.suptitle("Feature Distributions by Diabetes Outcome", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_distributions.png", dpi=140); plt.close()

# 3d. correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": .8}, ax=ax)
ax.set_title("Correlation Matrix"); plt.tight_layout()
plt.savefig(f"{FIG}/fig4_correlation.png", dpi=140); plt.close()

# 3e. boxplots (outlier view)
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, c in zip(axes.ravel(), feats):
    ax.boxplot(df[c].dropna(), vert=True, patch_artist=True,
               boxprops=dict(facecolor=PALETTE[2], alpha=.6))
    ax.set_title(c)
plt.suptitle("Outlier Inspection (Boxplots)", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_boxplots.png", dpi=140); plt.close()
print("EDA figures saved.")

# ----------------------------------------------------------------------------
# 4. PREPROCESSING (fit on train only -> no leakage)
# ----------------------------------------------------------------------------
X = df[feats].copy()
y = df["Outcome"].copy()

# IQR-based winsorization (capping) for outliers, computed on full feature ranges
def winsorize(frame):
    f = frame.copy()
    for c in f.columns:
        q1, q3 = f[c].quantile(.25), f[c].quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        f[c] = f[c].clip(lo, hi)
    return f

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

imputer = SimpleImputer(strategy="median").fit(X_train)
X_train_i = pd.DataFrame(imputer.transform(X_train), columns=feats, index=X_train.index)
X_test_i = pd.DataFrame(imputer.transform(X_test), columns=feats, index=X_test.index)
X_train_w = winsorize(X_train_i)
X_test_w = X_test_i.clip(X_train_w.min(), X_train_w.max(), axis=1)

scaler = StandardScaler().fit(X_train_w)
X_train_s = scaler.transform(X_train_w)
X_test_s = scaler.transform(X_test_w)
print("Preprocessing done.")

# ----------------------------------------------------------------------------
# 5. CLASSIFICATION  (Method 1)
# ----------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6,
                                             class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                     random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
clf_results = {}
roc_data = {}
for name, m in models.items():
    cv_auc = cross_val_score(m, X_train_s, y_train, cv=cv, scoring="roc_auc")
    m.fit(X_train_s, y_train)
    proba = m.predict_proba(X_test_s)[:, 1]
    pred = m.predict(X_test_s)
    clf_results[name] = {
        "cv_auc_mean": round(float(cv_auc.mean()), 3),
        "cv_auc_std": round(float(cv_auc.std()), 3),
        "test_accuracy": round(accuracy_score(y_test, pred), 3),
        "test_precision": round(precision_score(y_test, pred), 3),
        "test_recall": round(recall_score(y_test, pred), 3),
        "test_f1": round(f1_score(y_test, pred), 3),
        "test_auc": round(roc_auc_score(y_test, proba), 3),
    }
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_data[name] = (fpr, tpr, clf_results[name]["test_auc"])
    print(f"{name}: {clf_results[name]}")
results["classification"] = clf_results

# best model
best_name = max(clf_results, key=lambda k: clf_results[k]["test_auc"])
best_model = models[best_name]
results["best_model"] = best_name

# 5a. model comparison bar
fig, ax = plt.subplots(figsize=(9, 5))
metrics_to_plot = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_auc"]
xlabels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
w = 0.25
for i, (name, col) in enumerate(zip(models, PALETTE)):
    vals = [clf_results[name][m] for m in metrics_to_plot]
    ax.bar(np.arange(len(metrics_to_plot)) + i * w, vals, w, label=name, color=col)
ax.set_xticks(np.arange(len(metrics_to_plot)) + w); ax.set_xticklabels(xlabels)
ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.legend()
ax.set_title("Classifier Performance Comparison (Test Set)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_model_comparison.png", dpi=140); plt.close()

# 5b. ROC curves
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), PALETTE):
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC={auc})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_roc.png", dpi=140); plt.close()

# 5c. confusion matrix (best)
pred_best = best_model.predict(X_test_s)
cm = confusion_matrix(y_test, pred_best)
fig, ax = plt.subplots(figsize=(5, 4.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout(); plt.savefig(f"{FIG}/fig8_confusion.png", dpi=140); plt.close()

# 5d. feature importance (RF)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=feats).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color=PALETTE[0])
ax.set_xlabel("Importance"); ax.set_title("Feature Importance (Random Forest)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig9_feature_importance.png", dpi=140); plt.close()
results["feature_importance"] = {k: round(float(v), 3) for k, v in imp.sort_values(ascending=False).items()}
print("Classification figures saved.")

# ----------------------------------------------------------------------------
# 6. CLUSTERING  (Method 2) -- patient phenotyping on full preprocessed data
# ----------------------------------------------------------------------------
X_all_i = pd.DataFrame(imputer.transform(X), columns=feats, index=X.index)
X_all_w = winsorize(X_all_i)
X_all_s = StandardScaler().fit_transform(X_all_w)

ks = range(2, 9)
inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_all_s)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X_all_s, km.labels_))
results["silhouette_by_k"] = {int(k): round(s, 3) for k, s in zip(ks, sils)}

# elbow + silhouette
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
a1.plot(list(ks), inertias, "o-", color=PALETTE[0]); a1.set_xlabel("k")
a1.set_ylabel("Inertia"); a1.set_title("Elbow Method")
a2.plot(list(ks), sils, "o-", color=PALETTE[1]); a2.set_xlabel("k")
a2.set_ylabel("Silhouette"); a2.set_title("Silhouette Score")
plt.tight_layout(); plt.savefig(f"{FIG}/fig10_k_selection.png", dpi=140); plt.close()

# k=2 and k=3 are tied on silhouette (~0.177); we select k=3 because it yields
# three clinically distinct, actionable phenotypes rather than merely recovering
# the diabetic / non-diabetic split.
best_k = 3
results["chosen_k"] = int(best_k)
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_all_s)
labels = km.labels_

# PCA 2D
pca = PCA(n_components=2).fit(X_all_s)
pcs = pca.transform(X_all_s)
results["pca_explained_var"] = [round(float(v), 3) for v in pca.explained_variance_ratio_]
fig, ax = plt.subplots(figsize=(7, 5.5))
for c in range(best_k):
    ax.scatter(pcs[labels == c, 0], pcs[labels == c, 1], s=18, alpha=.6,
               color=PALETTE[c], label=f"Cluster {c}")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
ax.set_title(f"Patient Phenotypes (K-Means, k={best_k}, PCA projection)")
ax.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/fig11_clusters_pca.png", dpi=140); plt.close()

# cluster profiling on ORIGINAL (imputed, un-scaled) scale
prof = X_all_i.copy(); prof["Cluster"] = labels; prof["Outcome"] = y.values
cluster_profile = prof.groupby("Cluster").agg(["mean"]).round(1)
diab_rate = prof.groupby("Cluster")["Outcome"].mean().round(3)
size = prof.groupby("Cluster").size()
profile_table = X_all_i.assign(Cluster=labels).groupby("Cluster").mean().round(1)
profile_table["DiabetesRate"] = diab_rate
profile_table["N"] = size
results["cluster_profile"] = profile_table.round(2).to_dict(orient="index")
print(profile_table)

# 6c. heatmap of standardized cluster centroids
centroids = pd.DataFrame(km.cluster_centers_, columns=feats)
fig, ax = plt.subplots(figsize=(9, 4 + best_k * 0.3))
sns.heatmap(centroids, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
            cbar_kws={"label": "standardized value"})
ax.set_ylabel("Cluster"); ax.set_title("Cluster Centroids (standardized features)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig12_cluster_centroids.png", dpi=140); plt.close()

# 6d. diabetes rate per cluster
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([f"C{c}\n(n={size[c]})" for c in range(best_k)], diab_rate.values,
       color=[PALETTE[c] for c in range(best_k)])
for i, v in enumerate(diab_rate.values):
    ax.text(i, v + 0.01, f"{v*100:.0f}%", ha="center", fontweight="bold")
ax.set_ylabel("Diabetes prevalence"); ax.set_ylim(0, 1)
ax.set_title("Diabetes Prevalence by Phenotype Cluster")
plt.tight_layout(); plt.savefig(f"{FIG}/fig13_cluster_diabetes_rate.png", dpi=140); plt.close()
print("Clustering figures saved.")

with open(os.path.join(RES, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nAll results saved to results/metrics.json")
