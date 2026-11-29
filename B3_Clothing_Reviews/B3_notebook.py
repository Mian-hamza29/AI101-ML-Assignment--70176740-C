# %% [markdown]
# # Task B3 — Predicting Star Ratings of E-Commerce Clothing Reviews
# AI-101 ML Assignment, Pool B (numerical + text).
#
# Predict the 1–5 star rating of a review from its title + text, the reviewer's age, the
# positive-feedback count and the product categories. Primary metric: **macro-F1** (the classes are
# heavily skewed towards 5 stars, so every class must count equally).
#
# **Leakage rule:** `Recommended IND` is *not* used as an input. The customer fills it in at the same
# moment as the rating, so it would not exist when we need the prediction; it is almost a copy of the label.

# %%
import time, platform, warnings, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn, lightgbm
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, f1_score, recall_score, precision_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
FIG = "figures"
sns.set_theme(style="whitegrid", context="paper")
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__,
      "| lightgbm", lightgbm.__version__, "| seed", SEED)

# %% [markdown]
# ## 3. Dataset and cleaning
# Women's E-Commerce Clothing Reviews (Kaggle: `nicapotato/womens-ecommerce-clothing-reviews`).
# See `data/README.md` for download instructions.

# %%
df_raw = pd.read_csv("data/Womens Clothing E-Commerce Reviews.csv", index_col=0)
print("raw shape:", df_raw.shape)
print((df_raw.isna().mean() * 100).round(2).rename("missing %"))

# %%
df = df_raw.dropna(subset=["Review Text"]).copy()
print(f"Dropped {len(df_raw) - len(df)} rows with empty review text -> {len(df)} rows")
df["Title"] = df["Title"].fillna("")
df["text"] = (df["Title"] + ". " + df["Review Text"]).str.strip(". ").str.strip()
df["review_len"] = df["text"].str.split().str.len()
df["log_pos_fb"] = np.log1p(df["Positive Feedback Count"])
for c in ["Division Name", "Department Name", "Class Name"]:
    df[c] = df[c].fillna("Missing")
print("rows with missing category after fill:", (df["Division Name"] == "Missing").sum())
df = df.drop(columns=["Recommended IND"])   # leakage: never used as an input
df[["text", "Rating", "Age", "Positive Feedback Count", "Division Name", "Department Name", "Class Name"]].head(3)

# %% [markdown]
# ## 4. EDA

# %%
rc = df["Rating"].value_counts().sort_index()
print(pd.DataFrame({"count": rc, "share %": (rc / len(df) * 100).round(2)}))
print("\nAge: mean %.1f, sd %.1f, range %d-%d" % (df.Age.mean(), df.Age.std(), df.Age.min(), df.Age.max()))
print("Review length (words): mean %.1f, median %d, max %d" % (df.review_len.mean(), df.review_len.median(), df.review_len.max()))
print(df.groupby("Rating")["review_len"].agg(["mean", "median"]).round(1))

# %%
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
axes[0].bar(rc.index, rc.values, color=sns.color_palette("RdYlGn", 5))
axes[0].set_xlabel("Rating"); axes[0].set_ylabel("Reviews"); axes[0].set_title("Rating distribution", fontsize=8)
sns.boxplot(data=df, x="Rating", y="review_len", ax=axes[1], palette="RdYlGn", fliersize=1)
axes[1].set_ylabel("Words"); axes[1].set_title("Review length per rating", fontsize=8)
axes[2].hist(df.Age, bins=40, color="#4C72B0"); axes[2].set_xlabel("Age"); axes[2].set_title("Age distribution", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/eda_overview.png", dpi=200); plt.show()

# %%
dept = pd.crosstab(df["Department Name"], df["Rating"], normalize="index") * 100
print(dept.round(1))
print("\nmean rating by department:\n", df.groupby("Department Name").Rating.mean().round(3).sort_values())
fig, ax = plt.subplots(figsize=(3.4, 2.4))
dept.plot.barh(stacked=True, ax=ax, color=sns.color_palette("RdYlGn", 5), width=0.8)
ax.set_xlabel("% of reviews"); ax.set_ylabel(""); ax.legend(title="Rating", fontsize=6, title_fontsize=6, ncol=5, loc="upper center", bbox_to_anchor=(0.45, 1.25))
plt.tight_layout(); plt.savefig(f"{FIG}/ratings_by_department.png", dpi=200); plt.show()

# %%
print("Correlation of numeric features with rating (Spearman):")
print(df[["Age", "log_pos_fb", "review_len", "Rating"]].corr(method="spearman")["Rating"].round(4))
vocab = TfidfVectorizer(min_df=1).fit(df.text).vocabulary_
print("Vocabulary size (all words, min_df=1):", len(vocab))

# %% [markdown]
# ## 5. Methodology
# ### 5.2 Split — stratified 70/15/15 with seed 42

# %%
y = df["Rating"].values
idx = np.arange(len(df))
i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=SEED)
tr, va, te = df.iloc[i_tr], df.iloc[i_va], df.iloc[i_te]
print("train/val/test:", len(tr), len(va), len(te))
print(pd.DataFrame({s: d.Rating.value_counts(normalize=True).sort_index().round(3) for s, d in
                    [("train", tr), ("val", va), ("test", te)]}))

# %% [markdown]
# ### Feature pipeline
# One `ColumnTransformer`, fitted on the training split only:
# * numeric: `Age`, `log(1+Positive Feedback)`, `review_len` → median imputer + StandardScaler
# * categorical: Division / Department / Class → one-hot (unknown categories ignored)
# * text: TF-IDF on word uni+bi-grams (20k features, sublinear tf) + TF-IDF on character 2–5-grams (30k)
#
# `feature_set` selects the ablation variant: structured only, text only, or both.

# %%
NUM = ["Age", "log_pos_fb", "review_len"]
CAT = ["Division Name", "Department Name", "Class Name"]

def make_features(feature_set="combined", char_ngrams=True):
    parts = []
    if feature_set in ("structured", "combined"):
        parts += [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
                  ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)]
    if feature_set in ("text", "combined"):
        parts += [("word", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2,
                                           sublinear_tf=True, strip_accents="unicode"), "text")]
        if char_ngrams:
            parts += [("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=30000,
                                               min_df=3, sublinear_tf=True), "text")]
    return ColumnTransformer(parts, sparse_threshold=1.0)

def scores(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "ordinal_mae": np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true)))}

# features are fitted once on train and reused, so tuning is cheap
t0 = time.time()
feats = make_features("combined").fit(tr)
Xtr, Xva, Xte = feats.transform(tr), feats.transform(va), feats.transform(te)
print("combined feature matrix:", Xtr.shape, f"({time.time()-t0:.1f}s)")

# %% [markdown]
# ### 5.3 Tuning on the validation set (macro-F1), with and without class weighting

# %%
def tune(make_model, grid, Xa, ya, Xb, yb):
    best, rows = None, []
    for params in grid:
        m = make_model(**params).fit(Xa, ya)
        f = f1_score(yb, m.predict(Xb), average="macro")
        rows.append({**params, "val_macro_f1": round(f, 4)})
        if best is None or f > best[0]:
            best = (f, params, m)
    return best, pd.DataFrame(rows)

ytr, yva, yte = tr.Rating.values, va.Rating.values, te.Rating.values
grids = {
    "Logistic Regression": (lambda C, class_weight: LogisticRegression(C=C, class_weight=class_weight, max_iter=3000,
                                                                       solver="saga" if False else "lbfgs", random_state=SEED),
                            [{"C": c, "class_weight": w} for w in [None, "balanced"] for c in [0.5, 1, 2, 4, 8]]),
    "Linear SVM": (lambda C, class_weight: LinearSVC(C=C, class_weight=class_weight, random_state=SEED),
                   [{"C": c, "class_weight": w} for w in [None, "balanced"] for c in [0.02, 0.05, 0.1, 0.3]]),
    # LightGBM is the slowest model on 50k sparse features (5 classes x n_estimators trees), so on the
    # 2-vCPU machine its grid is kept small: 300 trees, learning rate 0.1, two leaf sizes x class weighting.
    "LightGBM": (lambda num_leaves, learning_rate, class_weight: LGBMClassifier(
                     n_estimators=300, num_leaves=num_leaves, learning_rate=learning_rate, class_weight=class_weight,
                     colsample_bytree=0.2, subsample=0.8, subsample_freq=1, min_child_samples=20,
                     random_state=SEED, n_jobs=-1, verbose=-1),
                 [{"num_leaves": nl, "learning_rate": 0.1, "class_weight": w}
                  for w in [None, "balanced"] for nl in [15, 31]]),
}
tuned, tune_logs = {}, {}
for name, (mk, grid) in grids.items():
    t0 = time.time()
    (f, p, m), log = tune(mk, grid, Xtr, ytr, Xva, yva)
    tuned[name] = (p, m); tune_logs[name] = log
    print(f"{name:20s} best val macro-F1 {f:.4f} with {p}  ({time.time()-t0:.0f}s)")

# %%
# effect of class weighting: best val macro-F1 for each weighting option and model
cw = pd.concat({n: l.assign(class_weight=l.class_weight.fillna("None")).groupby("class_weight").val_macro_f1.max()
                for n, l in tune_logs.items()}, axis=1).T
cw

# %% [markdown]
# ## 6. Results — every tuned model evaluated once on the test set

# %%
test_rows = {}
for name, (p, m) in tuned.items():
    test_rows[name] = scores(yte, m.predict(Xte))
# effect of class weighting on test for the same model family (other params at their best values)
for name in ["Logistic Regression", "Linear SVM"]:
    p = dict(tuned[name][0]); alt = None if p["class_weight"] == "balanced" else "balanced"
    p["class_weight"] = alt
    m_alt = grids[name][0](**p).fit(Xtr, ytr)
    test_rows[f"{name} (class_weight={alt})"] = scores(yte, m_alt.predict(Xte))
results = pd.DataFrame(test_rows).T
results.round(4)

# %%
best_name = max(tuned, key=lambda n: f1_score(yva, tuned[n][1].predict(Xva), average="macro"))
best_params, best_model = tuned[best_name]
print("Best model (by validation macro-F1):", best_name, best_params)
pred_te = best_model.predict(Xte)
print(classification_report(yte, pred_te, digits=4))
per_class = pd.DataFrame({"precision": precision_score(yte, pred_te, average=None),
                          "recall": recall_score(yte, pred_te, average=None),
                          "f1": f1_score(yte, pred_te, average=None)}, index=[1, 2, 3, 4, 5])
per_class.round(4)

# %%
cm = confusion_matrix(yte, pred_te)
fig, axes = plt.subplots(1, 2, figsize=(7, 3.0))
ConfusionMatrixDisplay(cm, display_labels=[1, 2, 3, 4, 5]).plot(ax=axes[0], colorbar=False, cmap="Blues", values_format="d")
axes[0].set_title(f"{best_name}: counts (test)", fontsize=8)
cmn = cm / cm.sum(axis=1, keepdims=True)
ConfusionMatrixDisplay(cmn, display_labels=[1, 2, 3, 4, 5]).plot(ax=axes[1], colorbar=False, cmap="Blues", values_format=".2f")
axes[1].set_title("row-normalised (recall)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix_5class.png", dpi=200); plt.show()

# %%
off = cm.copy(); np.fill_diagonal(off, 0)
pairs = sorted([((i + 1, j + 1), off[i, j]) for i in range(5) for j in range(5) if i != j], key=lambda t: -t[1])
print("Most frequent confusions (true -> predicted):", pairs[:6])
print("Share of errors that are off by exactly one star: %.3f" %
      (np.mean(np.abs(pred_te - yte)[pred_te != yte] == 1)))

# %% [markdown]
# ### Ablation: structured only vs text only vs combined
# Same model family and hyper-parameters as the best model; each variant has its own feature pipeline
# fitted on the training split. For the structured-only variant the regularisation is re-tuned on the
# validation set because it has only ~30 features.

# %%
abl_rows = {}
for fs in ["structured", "text", "combined"]:
    ft = make_features(fs).fit(tr)
    A, B, C = ft.transform(tr), ft.transform(va), ft.transform(te)
    mk, grid = grids[best_name]
    (f, p, m), _ = tune(mk, grid, A, ytr, B, yva)
    abl_rows[fs] = {"n_features": A.shape[1], "val_macro_f1": f, **scores(yte, m.predict(C)), "params": p}
ablation = pd.DataFrame(abl_rows).T
ablation

# %%
# also: majority-class baseline for reference
maj = pd.Series(ytr).mode()[0]
print("Majority class baseline (always %d):" % maj, {k: round(v, 4) for k, v in scores(yte, np.full_like(yte, maj)).items()})

# %% [markdown]
# ### Most indicative words (best linear model, word TF-IDF block)

# %%
lin_name = best_name if best_name != "LightGBM" else "Logistic Regression"
lin = tuned[lin_name][1]
names = feats.get_feature_names_out()
coefs = lin.coef_
for k, cls in enumerate(lin.classes_):
    if cls in (1, 3, 5):
        order = np.argsort(coefs[k])[::-1]
        top = [names[i].split("__", 1)[1] for i in order if names[i].startswith("word__")][:12]
        print(f"rating {cls}: {top}")
struct_idx = [i for i, n in enumerate(names) if n.startswith(("num__", "cat__"))]
s = pd.DataFrame(coefs[:, struct_idx].T, index=[names[i] for i in struct_idx], columns=lin.classes_)
print("\nStructured-feature coefficients of numeric columns:")
print(s.loc[[f"num__{c}" for c in NUM]].round(3))

# %% [markdown]
# ### Re-framing as 3 classes (negative 1–2, neutral 3, positive 4–5)

# %%
to3 = lambda r: np.where(r <= 2, 0, np.where(r == 3, 1, 2))
y3tr, y3va, y3te = to3(ytr), to3(yva), to3(yte)
mk, grid = grids[best_name]
(f3, p3, m3), _ = tune(mk, grid, Xtr, y3tr, Xva, y3va)
pred3 = m3.predict(Xte)
three = {"3-class model": {"accuracy": accuracy_score(y3te, pred3), "macro_f1": f1_score(y3te, pred3, average="macro"),
                           "weighted_f1": f1_score(y3te, pred3, average="weighted")},
         "5-class model collapsed to 3": {"accuracy": accuracy_score(y3te, to3(pred_te)),
                                          "macro_f1": f1_score(y3te, to3(pred_te), average="macro"),
                                          "weighted_f1": f1_score(y3te, to3(pred_te), average="weighted")}}
print("3-class params:", p3)
print("per-class recall (neg, neu, pos):", recall_score(y3te, pred3, average=None).round(4))
pd.DataFrame(three).T.round(4)

# %%
fig, ax = plt.subplots(figsize=(2.6, 2.4))
ConfusionMatrixDisplay(confusion_matrix(y3te, pred3), display_labels=["neg", "neu", "pos"]).plot(
    ax=ax, colorbar=False, cmap="Blues", values_format="d")
ax.set_title("3-class model (test)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix_3class.png", dpi=200); plt.show()

# %% [markdown]
# ### Misclassified reviews

# %%
pd.set_option("display.max_colwidth", 400)
mis = te.assign(pred=pred_te)
mis = mis[mis.pred != mis.Rating]
rng = np.random.RandomState(SEED)
examples = pd.concat([mis[(mis.Rating == 5) & (mis.pred == 4)].sample(2, random_state=SEED),
                      mis[(mis.Rating == 3) & (mis.pred == 4)].sample(2, random_state=SEED),
                      mis[(mis.Rating <= 2) & (mis.pred >= 4)].sample(2, random_state=SEED)])
examples[["Rating", "pred", "text"]]
