# %% [markdown]
# # Task A1 — Breast Cancer Diagnosis from Cell-Nucleus Measurements
# AI-101 ML Assignment, Pool A (numerical data).
#
# **Goal:** predict whether a breast mass is malignant (positive class = 1) or benign from 30
# real-valued cell-nucleus features. A missed malignancy (false negative) is much more costly than a
# false alarm, so recall on the malignant class is the main metric, together with F1 and ROC-AUC.
#
# Sections follow the report: 1–2 problem, 3–4 dataset & statistics, 5 methodology, 6 results & analysis.

# %%
import time, platform, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     cross_val_score, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, precision_recall_curve, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
FIG = "figures"
sns.set_theme(style="whitegrid", context="paper")
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__, "| seed", SEED)
print("Hardware:", platform.processor() or platform.machine())

# %% [markdown]
# ## 3. Dataset
# Breast Cancer Wisconsin (Diagnostic), UCI id 17, loaded with `sklearn.datasets.load_breast_cancer`.
# In scikit-learn the target is 0 = malignant, 1 = benign. I flip it so that **1 = malignant**
# (the positive class we care about).

# %%
raw = load_breast_cancer(as_frame=True)
X = raw.data.copy()
y = (raw.target == 0).astype(int).rename("malignant")   # 1 = malignant
print(X.shape)
print(y.value_counts().rename({0: "benign", 1: "malignant"}))
print("Missing values:", int(X.isna().sum().sum()))
print("Duplicate rows:", int(X.duplicated().sum()))

# %% [markdown]
# ## 4. Exploratory data analysis

# %%
fig, ax = plt.subplots(figsize=(3.4, 2.4))
counts = y.value_counts().sort_index()
ax.bar(["Benign (0)", "Malignant (1)"], counts.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 5, f"{v} ({v/len(y):.1%})", ha="center", fontsize=8)
ax.set_ylabel("Number of samples"); ax.set_title("Class distribution")
plt.tight_layout(); plt.savefig(f"{FIG}/class_distribution.png", dpi=200); plt.show()

# %%
# summary statistics of the ten "mean" features, split by class
summary = X.filter(like="mean").assign(y=y).groupby("y").agg(["mean", "std"]).T.round(3)
summary.columns = ["benign", "malignant"]
summary

# %%
X.describe().T[["mean", "std", "min", "max"]].round(3)

# %%
corr = X.corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Pearson r"},
            xticklabels=True, yticklabels=True)
ax.tick_params(labelsize=6); ax.set_title("Feature correlation matrix")
plt.tight_layout(); plt.savefig(f"{FIG}/correlation_heatmap.png", dpi=200); plt.show()

# %%
# groups of strongly correlated features (|r| > 0.9)
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
         .rename("r").reset_index().query("abs(r) > 0.9").sort_values("r", ascending=False))
print(f"{len(pairs)} feature pairs with |r| > 0.9")
pairs.head(25)

# %% [markdown]
# Radius, perimeter and area (mean and worst versions) are almost perfectly correlated (r ≈ 0.99),
# which is expected because perimeter ≈ 2πr and area ≈ πr². Concavity, concave points and compactness
# form a second correlated group.

# %%
fig, axes = plt.subplots(1, 3, figsize=(7, 2.3))
for ax, f in zip(axes, ["worst concave points", "worst radius", "mean texture"]):
    sns.kdeplot(x=X[f], hue=y.map({0: "benign", 1: "malignant"}), fill=True, ax=ax, common_norm=False,
                palette={"benign": "#4C72B0", "malignant": "#C44E52"}, legend=(ax is axes[0]))
    ax.set_title(f, fontsize=8); ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout(); plt.savefig(f"{FIG}/feature_kde.png", dpi=200); plt.show()

# %% [markdown]
# ## 5. Methodology
# ### 5.2 Split
# Stratified 80/20 train/test split with seed 42. All scaling is inside a `Pipeline`, so in
# cross-validation the scaler is refit on each training fold and never sees the test data.

# %%
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("train", X_tr.shape, "malignant rate %.3f" % y_tr.mean())
print("test ", X_te.shape, "malignant rate %.3f" % y_te.mean())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% [markdown]
# ### 5.1 / 5.3 Models and hyper-parameter tuning
# * Logistic Regression — linear baseline (tuned C)
# * SVM with RBF kernel (tuned C, gamma)
# * k-NN (tuned k, weights)
# * Random Forest (tuned n_estimators, max_depth, max_features)
# * MLP (optional, small grid)
#
# Every model is tuned with 5-fold stratified `GridSearchCV` on the training set only, scoring = F1
# of the malignant class (it balances recall and precision; recall alone would pick trivial models).

# %%
models = {
    "Logistic Regression": (
        Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=SEED))]),
        {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM (RBF)": (
        Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
        {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1]}),
    "k-NN": (
        Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier())]),
        {"clf__n_neighbors": [3, 5, 7, 9, 11, 15], "clf__weights": ["uniform", "distance"]}),
    "Random Forest": (
        Pipeline([("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
        {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10],
         "clf__max_features": ["sqrt", 0.3]}),
    "MLP": (
        Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(max_iter=2000, early_stopping=True,
                                                                  random_state=SEED))]),
        {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32)], "clf__alpha": [1e-4, 1e-3, 1e-2]}),
}

searches, rows = {}, []
for name, (pipe, grid) in models.items():
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr)
    searches[name] = gs
    i = gs.best_index_
    rows.append({"model": name, "best_params": gs.best_params_,
                 "cv_f1_mean": gs.cv_results_["mean_test_score"][i],
                 "cv_f1_std": gs.cv_results_["std_test_score"][i],
                 "fit_s": round(time.time() - t0, 1)})
cv_table = pd.DataFrame(rows).set_index("model")
pd.set_option("display.max_colwidth", 120)
cv_table.round(4)

# %%
# CV recall and ROC-AUC (mean ± std) of each tuned model, still on the training set only
cv_more = []
for name, gs in searches.items():
    r = cross_val_score(gs.best_estimator_, X_tr, y_tr, cv=cv, scoring="recall")
    a = cross_val_score(gs.best_estimator_, X_tr, y_tr, cv=cv, scoring="roc_auc")
    cv_more.append({"model": name, "cv_recall": f"{r.mean():.4f} ± {r.std():.4f}",
                    "cv_roc_auc": f"{a.mean():.4f} ± {a.std():.4f}",
                    "cv_f1": f"{cv_table.loc[name,'cv_f1_mean']:.4f} ± {cv_table.loc[name,'cv_f1_std']:.4f}"})
pd.DataFrame(cv_more).set_index("model")

# %% [markdown]
# ## 6. Results — evaluated once on the test set (default threshold 0.5)

# %%
def evaluate(model, Xt, yt, thr=0.5):
    p = model.predict_proba(Xt)[:, 1]
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(yt, pred), "precision": precision_score(yt, pred),
            "recall": recall_score(yt, pred), "f1": f1_score(yt, pred), "roc_auc": roc_auc_score(yt, p)}

test_table = pd.DataFrame({n: evaluate(gs.best_estimator_, X_te, y_te) for n, gs in searches.items()}).T
test_table.round(4)

# %%
fig, axes = plt.subplots(1, len(searches), figsize=(12, 2.6))
for ax, (n, gs) in zip(axes, searches.items()):
    ConfusionMatrixDisplay.from_estimator(gs.best_estimator_, X_te, y_te, ax=ax, colorbar=False,
                                          display_labels=["B", "M"], cmap="Blues")
    ax.set_title(n, fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrices_all.png", dpi=200); plt.show()

# %%
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for n, gs in searches.items():
    p = gs.best_estimator_.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p)
    ax.plot(fpr, tpr, lw=1.2, label=f"{n} (AUC={roc_auc_score(y_te, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves (test set)"); ax.legend(fontsize=6, loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG}/roc_curves.png", dpi=200); plt.show()

# %% [markdown]
# **Choosing the best model.** I choose the best model by CV F1 on the training set (not by the
# test numbers, which would be a form of test-set tuning).

# %%
best_name = cv_table["cv_f1_mean"].idxmax()
best = searches[best_name].best_estimator_
print("Best model by CV F1:", best_name, searches[best_name].best_params_)

# %% [markdown]
# ### Threshold study
# The threshold is chosen from **out-of-fold CV probabilities on the training set** (so the test set
# is still used only once). I pick the largest threshold whose CV recall on the malignant class is
# ≥ 0.95, then report what that threshold does on the test set.

# %%
oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
grid_t = np.round(np.arange(0.05, 0.951, 0.01), 2)
thr_rows = []
for t in grid_t:
    pr = (oof >= t).astype(int)
    thr_rows.append({"thr": t, "cv_recall": recall_score(y_tr, pr), "cv_precision": precision_score(y_tr, pr, zero_division=0)})
thr_df = pd.DataFrame(thr_rows)
ok = thr_df[thr_df.cv_recall >= 0.95]
chosen_thr = float(ok.thr.max())
print("Chosen threshold (largest with CV recall >= 0.95):", chosen_thr)
thr_df[thr_df.thr.isin([0.1, 0.2, 0.3, chosen_thr, 0.4, 0.5, 0.6])].round(4)

# %%
p_te = best.predict_proba(X_te)[:, 1]
cmp_rows = []
for label, t in [("default 0.5", 0.5), (f"tuned {chosen_thr}", chosen_thr)]:
    pred = (p_te >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    cmp_rows.append({"threshold": label, "accuracy": accuracy_score(y_te, pred),
                     "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
                     "f1": f1_score(y_te, pred), "FN": fn, "FP": fp, "TP": tp, "TN": tn})
thr_cmp = pd.DataFrame(cmp_rows).set_index("threshold")
thr_cmp.round(4)

# %% [markdown]
# The CV-chosen threshold does not move any test prediction, and test recall stays below 0.95 (the
# three missed tumours have low scores). For a **descriptive** view (not used to pick anything), the
# cell below sweeps the threshold on the test set and shows how far it must drop before test recall
# reaches 0.95, and what that costs in precision.

# %%
sweep = []
for t in grid_t:
    pr = (p_te >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pr).ravel()
    sweep.append({"thr": t, "test_recall": recall_score(y_te, pr), "test_precision": precision_score(y_te, pr),
                  "FN": fn, "FP": fp})
sweep = pd.DataFrame(sweep)
first95 = sweep[sweep.test_recall >= 0.95].thr.max()
print("Largest threshold with TEST recall >= 0.95:", first95)
sweep[sweep.thr.isin([0.05, 0.1, 0.15, 0.2, 0.3, first95, 0.5])].round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
ax = axes[0]
ax.plot(thr_df.thr, thr_df.cv_recall, label="recall (CV)"); ax.plot(thr_df.thr, thr_df.cv_precision, label="precision (CV)")
ax.plot(sweep.thr, sweep.test_recall, ls="--", lw=0.9, label="recall (test)")
ax.plot(sweep.thr, sweep.test_precision, ls="--", lw=0.9, label="precision (test)")
ax.axvline(chosen_thr, color="k", ls="--", lw=0.8); ax.axhline(0.95, color="grey", ls=":", lw=0.8)
ax.set_xlabel("Decision threshold"); ax.set_ylabel("score"); ax.set_title("Threshold study", fontsize=8)
ax.legend(fontsize=5)
for ax, t, ttl in [(axes[1], 0.5, "thr = 0.5"), (axes[2], float(first95), f"thr = {first95}")]:
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_te >= t).astype(int)),
                           display_labels=["Benign", "Malig."]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{best_name}, {ttl} (test)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/threshold_study.png", dpi=200); plt.show()

# %% [markdown]
# ### Feature importance
# Logistic-regression coefficients (on standardised features) and permutation importance of the best model.

# %%
lr = searches["Logistic Regression"].best_estimator_
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=X.columns).sort_values(key=np.abs, ascending=False)
print("Top-10 |LR coefficients| (positive = pushes towards malignant):")
print(coef.head(10).round(3))
perm = permutation_importance(best, X_te, y_te, scoring="f1", n_repeats=30, random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
print(f"\nTop-10 permutation importance ({best_name}, test F1 drop):")
print(perm_s.head(10).round(4))
rf = searches["Random Forest"].best_estimator_.named_steps["clf"]
rf_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop-10 Random-Forest impurity importance:")
print(rf_imp.head(10).round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
coef.head(10)[::-1].plot.barh(ax=axes[0], color=["#C44E52" if v > 0 else "#4C72B0" for v in coef.head(10)[::-1]])
axes[0].set_title("LR coefficients (top 10)", fontsize=8); axes[0].tick_params(labelsize=6)
rf_imp.head(10)[::-1].plot.barh(ax=axes[1], color="#55A868")
axes[1].set_title("Random-Forest importance (top 10)", fontsize=8); axes[1].tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/feature_importance.png", dpi=200); plt.show()

# %% [markdown]
# ### Does dropping highly correlated features change performance?
# Greedy removal on the **training set**: walk through features and drop any feature with |r| > 0.9
# to a feature already kept. Then re-tune and re-evaluate the same model family.

# %%
corr_tr = X_tr.corr().abs()
keep = []
for f in X_tr.columns:
    if all(corr_tr.loc[f, k] <= 0.9 for k in keep):
        keep.append(f)
dropped = [f for f in X_tr.columns if f not in keep]
print(f"Kept {len(keep)} / 30 features. Dropped {len(dropped)}: {dropped}")

abl = []
for name in ["Logistic Regression", best_name]:
    pipe, grid = models[name]
    for fs_name, cols in [("all 30", list(X.columns)), (f"reduced {len(keep)}", keep)]:
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr[cols], y_tr)
        res = evaluate(gs.best_estimator_, X_te[cols], y_te)
        abl.append({"model": name, "features": fs_name, "cv_f1": gs.best_score_, **res})
corr_ablation = pd.DataFrame(abl).drop_duplicates(subset=["model", "features"]).set_index(["model", "features"])
corr_ablation.round(4)

# %% [markdown]
# ### Error analysis: the test-set mistakes of the best model at the tuned threshold

# %%
pred_t = (p_te >= chosen_thr).astype(int)
err = X_te.assign(true=y_te, p_malignant=p_te.round(3), pred=pred_t)
err = err[err.true != err.pred][["true", "pred", "p_malignant", "worst radius", "worst concave points",
                                 "worst texture", "mean concavity"]]
err

# %%
print("Median values for reference (train set):")
print(X_tr.assign(y=y_tr).groupby("y")[["worst radius", "worst concave points", "worst texture", "mean concavity"]]
      .median().round(3))

# %% [markdown]
# ### Summary
# All numbers in the report come from the cells above. Accuracy is misleading because a classifier
# that always predicts "benign" already gets ~63% accuracy and 0 recall on the malignant class.

# %%
print("Majority-class (always benign) test accuracy: %.4f" % (1 - y_te.mean()))
