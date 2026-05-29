"""
Method 3 -- Association Rule Mining (Apriori)
Discretises clinical features into clinically meaningful bands and mines
interpretable IF-THEN rules that co-occur with a diabetes diagnosis.

Run: python src/association_rules.py
Outputs: figures/fig14_*.png, figures/fig15_*.png, results/rules.json
"""
import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]

cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"]
df = pd.read_csv(os.path.join(HERE, "data", "pima.csv"), header=None, names=cols)

# recode physiologically impossible zeros as missing, then median-impute
for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    df[c] = df[c].replace(0, np.nan)
feat = cols[:-1]
df[feat] = SimpleImputer(strategy="median").fit_transform(df[feat])

# ---------------------------------------------------------------------------
# Clinically meaningful discretisation -> categorical "items"
# ---------------------------------------------------------------------------
items = pd.DataFrame(index=df.index)
items["Glucose"] = pd.cut(df.Glucose, [0, 140, 199, 1000],
                          labels=["Glucose=Normal", "Glucose=Prediabetic", "Glucose=DiabeticRange"])
items["BMI"] = pd.cut(df.BMI, [0, 25, 30, 1000],
                      labels=["BMI=Normal", "BMI=Overweight", "BMI=Obese"])
items["Age"] = pd.cut(df.Age, [0, 30, 50, 200],
                      labels=["Age=Young", "Age=Middle", "Age=Older"])
items["BP"] = pd.cut(df.BloodPressure, [0, 80, 90, 300],
                     labels=["BP=Normal", "BP=Elevated", "BP=High"])
items["Insulin"] = pd.cut(df.Insulin, [0, 100, 200, 5000],
                          labels=["Insulin=Low", "Insulin=Normal", "Insulin=High"])
items["Pregnancies"] = pd.cut(df.Pregnancies, [-1, 1, 4, 100],
                              labels=["Preg=Few", "Preg=Some", "Preg=Many"])
items["Pedigree"] = pd.cut(df.DiabetesPedigree, [0, 0.5, 100],
                           labels=["Pedigree=Low", "Pedigree=High"])
items["Diabetes"] = df.Outcome.map({0: "Diabetes=No", 1: "Diabetes=Yes"})

# one-hot encode into a transaction (boolean) matrix
trans = pd.get_dummies(items.astype(str), prefix="", prefix_sep="").astype(bool)
print("Transaction matrix:", trans.shape)

# ---------------------------------------------------------------------------
# Apriori + rule generation
# ---------------------------------------------------------------------------
freq = apriori(trans, min_support=0.05, use_colnames=True)
rules = association_rules(freq, metric="confidence", min_threshold=0.5)

def name_set(s):
    return ", ".join(sorted(x for x in s))

# rules whose RIGHT-hand side is exactly "Diabetes=Yes" (actionable risk rules)
mask = rules["consequents"].apply(lambda s: s == frozenset({"Diabetes=Yes"}))
risk = rules[mask].copy()
# drop trivial antecedents that already contain a diabetes flag
risk = risk[~risk["antecedents"].apply(lambda s: any("Diabetes=" in x for x in s))]
risk["antecedent_str"] = risk["antecedents"].apply(name_set)
risk = risk.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

base_rate = (df.Outcome == 1).mean()
print(f"Base diabetes rate: {base_rate:.3f}")
top = risk.head(10)[["antecedent_str", "support", "confidence", "lift"]].round(3)
print("\nTop diabetes-risk rules:")
print(top.to_string(index=False))

# protective rules (Diabetes=No)
maskn = rules["consequents"].apply(lambda s: s == frozenset({"Diabetes=No"}))
prot = rules[maskn].copy()
prot = prot[~prot["antecedents"].apply(lambda s: any("Diabetes=" in x for x in s))]
prot["antecedent_str"] = prot["antecedents"].apply(name_set)
prot = prot.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

# save results
out = {
    "n_transactions": int(trans.shape[0]),
    "n_items": int(trans.shape[1]),
    "min_support": 0.05,
    "n_frequent_itemsets": int(len(freq)),
    "n_rules_total": int(len(rules)),
    "base_diabetes_rate": round(float(base_rate), 3),
    "top_risk_rules": [
        {"antecedents": r.antecedent_str, "support": round(r.support, 3),
         "confidence": round(r.confidence, 3), "lift": round(r.lift, 3)}
        for r in risk.head(8).itertuples()
    ],
    "top_protective_rules": [
        {"antecedents": r.antecedent_str, "support": round(r.support, 3),
         "confidence": round(r.confidence, 3), "lift": round(r.lift, 3)}
        for r in prot.head(4).itertuples()
    ],
}
with open(os.path.join(RES, "rules.json"), "w") as f:
    json.dump(out, f, indent=2)

# ---------------------------------------------------------------------------
# Figure 14: support vs confidence scatter (size/colour = lift)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"],
                s=40 + rules["lift"] * 60, cmap="viridis", alpha=.75, edgecolor="k", linewidth=.3)
ax.axhline(base_rate, ls="--", color="grey", lw=1)
ax.text(rules["support"].max() * 0.6, base_rate + 0.01, f"base diabetes rate = {base_rate:.2f}",
        color="grey", fontsize=8)
plt.colorbar(sc, label="Lift")
ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
ax.set_title("Association Rules: Support vs Confidence (size/colour = Lift)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig14_rules_scatter.png", dpi=140); plt.close()

# ---------------------------------------------------------------------------
# Figure 15: top-8 risk rules by lift (horizontal bar)
# ---------------------------------------------------------------------------
t = risk.head(8).iloc[::-1]
labels = [a.replace("Glucose=", "Glu=").replace("Diabetic", "Diab")
           .replace("Prediabetic", "Pre").replace("Overweight", "OW")
           .replace("Pregnancies", "Preg") for a in t["antecedent_str"]]
labels = [f"{a}  =>  Diabetes" for a in labels]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(range(len(t)), t["lift"], color=PALETTE[1], alpha=.85)
ax.set_yticks(range(len(t))); ax.set_yticklabels(labels, fontsize=8)
ax.axvline(1.0, ls="--", color="grey", lw=1)
for i, (lf, cf) in enumerate(zip(t["lift"], t["confidence"])):
    ax.text(lf + 0.02, i, f"lift={lf:.2f}, conf={cf:.0%}", va="center", fontsize=7.5)
ax.set_xlabel("Lift"); ax.set_xlim(0, t["lift"].max() + 0.6)
ax.set_title("Top Association Rules Predicting Diabetes (by Lift)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig15_top_rules.png", dpi=140); plt.close()

print("\nSaved fig14, fig15 and results/rules.json")
