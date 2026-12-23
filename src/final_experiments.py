"""Final experiments on the fixed day-based split.

Protocol (TA feedback):
  * the same split for every model and experiment (src/common.py)
  * all choices (hyperparameters, class-imbalance handling) are made on VALIDATION macro-F1
    over the classes present there (0, 2, 3)
  * the selected configuration of each model is then scored once on the TEST day
  * leave-one-day-out is a diagnostic only

Models: Logistic Regression, Random Forest, XGBoost, MLP (scikit-learn).
Experiments: tuning, final comparison (with seed spread), class imbalance, sensor ablation,
Gaussian noise, missing sensors with different imputation strategies, efficiency, leave-one-day-out.
Writes results/final_results.json.
"""
import itertools
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from common import LABELS, RES_DIR, TARGET, feature_columns, get_split, load_data

warnings.filterwarnings("ignore", category=ConvergenceWarning)
VAL_LABELS = [0, 2, 3]
SEL_SEEDS = [0, 1, 2]          # seeds averaged during tuning for the random models
FINAL_SEEDS = [0, 1, 2, 3, 4]  # seeds for the final test comparison

df = load_data()
F = feature_columns(df)
S = get_split(df)
X = {k: v[F] for k, v in S.items()}
y = {k: v[TARGET].to_numpy() for k, v in S.items()}
GROUPS = {"Temperature": [c for c in F if "Temp" in c], "Light": [c for c in F if "Light" in c],
          "Sound": [c for c in F if "Sound" in c], "CO2": [c for c in F if "CO2" in c],
          "PIR": [c for c in F if "PIR" in c]}
CONT = [c for c in F if "PIR" not in c]


def mf1(yt, yp, labels=LABELS):
    return float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))


# ------------------------------------------------------------------ model factories
def make(name, p, seed=0):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], class_weight=p["cw"], max_iter=5000))
    if name == "RF":
        return RandomForestClassifier(n_estimators=p["n"], max_depth=p["depth"], min_samples_leaf=p["leaf"],
                                      class_weight=p["cw"], random_state=seed, n_jobs=-1)
    if name == "XGB":
        return XGBClassifier(n_estimators=p["n"], max_depth=p["depth"], learning_rate=p["lr"], subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, n_jobs=8, tree_method="hist",
                             eval_metric="mlogloss")
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=p["h"], alpha=p["alpha"],
                                                             learning_rate_init=1e-3, max_iter=300,
                                                             early_stopping=True, random_state=seed))
    raise ValueError(name)


GRIDS = {
    "LR": [dict(C=C, cw=cw) for C in (0.01, 0.1, 1, 10, 100) for cw in (None, "balanced")],
    "RF": [dict(n=n, depth=d, leaf=l, cw=cw) for n in (100, 300) for d in (None, 4, 8) for l in (1, 10, 50)
           for cw in (None, "balanced")],
    "XGB": [dict(n=n, depth=d, lr=lr, cw=cw) for n in (100, 300) for d in (2, 4, 6) for lr in (0.05, 0.3)
            for cw in (None, "balanced")],
    "MLP": [dict(h=h, alpha=a, cw=None) for h in ((16,), (64,), (64, 32)) for a in (1e-4, 1e-2, 1.0)],
}
RANDOM = {"LR": False, "RF": True, "XGB": True, "MLP": True}


def fit(name, p, Xtr, ytr, seed=0):
    m = make(name, p, seed)
    if name == "XGB" and p.get("cw") == "balanced":
        m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        m.fit(Xtr, ytr)
    return m


def seeds_for(name, seeds):
    return seeds if RANDOM[name] else [0]


def label(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


out = {"protocol": {"val_labels": VAL_LABELS, "selection_seeds": SEL_SEEDS, "final_seeds": FINAL_SEEDS,
                    "n_features": len(F), "groups": GROUPS}}

# ------------------------------------------------------------------ 1. tuning on validation
print("== 1. tuning on validation ==", flush=True)
best = {}
out["tuning"] = {}
for name, grid in GRIDS.items():
    rows = []
    t0 = time.perf_counter()
    for p in grid:
        v = [mf1(y["val"], fit(name, p, X["train"], y["train"], s).predict(X["val"]), VAL_LABELS)
             for s in seeds_for(name, SEL_SEEDS)]
        rows.append({"params": label(p), "val_macro_f1": round(float(np.mean(v)), 6),
                     "val_std": round(float(np.std(v)), 6)})
    rows.sort(key=lambda r: -r["val_macro_f1"])
    best[name] = next(p for p in grid if label(p) == rows[0]["params"])
    out["tuning"][name] = {"n_configs": len(grid), "seconds": round(time.perf_counter() - t0, 1), "top": rows[:5],
                           "all": rows, "selected": rows[0]["params"]}
    print(name, len(grid), "configs, best", rows[0], f"{time.perf_counter() - t0:.0f}s", flush=True)

# default (untuned) configurations for reference
DEFAULT = {"LR": dict(C=1, cw=None), "RF": dict(n=100, depth=None, leaf=1, cw=None),
           "XGB": dict(n=100, depth=6, lr=0.3, cw=None), "MLP": dict(h=(100,), alpha=1e-4, cw=None)}

# ------------------------------------------------------------------ 2. final comparison on test
print("\n== 2. final comparison ==", flush=True)
out["final"] = {}
for name in GRIDS:
    for tag, p in (("tuned", best[name]), ("default", DEFAULT[name])):
        r = {"params": label(p), "val": [], "test": [], "test_acc": [], "val_acc": [], "train": []}
        for s in seeds_for(name, FINAL_SEEDS):
            m = fit(name, p, X["train"], y["train"], s)
            pv, pt = m.predict(X["val"]), m.predict(X["test"])
            r["val"].append(mf1(y["val"], pv, VAL_LABELS)); r["val_acc"].append(accuracy_score(y["val"], pv))
            r["test"].append(mf1(y["test"], pt)); r["test_acc"].append(accuracy_score(y["test"], pt))
            r["train"].append(mf1(y["train"], m.predict(X["train"])))
            if s == seeds_for(name, FINAL_SEEDS)[0]:
                r["test_confusion"] = confusion_matrix(y["test"], pt, labels=LABELS).tolist()
                r["val_confusion"] = confusion_matrix(y["val"], pv, labels=LABELS).tolist()
                r["test_per_class_f1"] = [round(x, 6) for x in f1_score(y["test"], pt, labels=LABELS, average=None,
                                                                         zero_division=0)]
        summ = {k: {"mean": round(float(np.mean(v)), 6), "std": round(float(np.std(v)), 6),
                    "min": round(float(np.min(v)), 6), "max": round(float(np.max(v)), 6)}
                for k, v in r.items() if isinstance(v, list) and v and isinstance(v[0], float)}
        out["final"][f"{name}_{tag}"] = {"params": r["params"], **summ, "test_confusion": r["test_confusion"],
                                         "val_confusion": r["val_confusion"],
                                         "test_per_class_f1": r["test_per_class_f1"]}
        print(name, tag, {k: summ[k]["mean"] for k in summ}, flush=True)

# ------------------------------------------------------------------ 3. class imbalance (validation, test reported)
print("\n== 3. class imbalance ==", flush=True)
rng = np.random.default_rng(0)


def oversample(Xtr, ytr, seed):
    r = np.random.default_rng(seed)
    # keep every original sample; add random copies of the minority classes until each matches the largest class
    counts = np.bincount(ytr)
    n = counts.max()
    extra = [r.choice(np.where(ytr == c)[0], n - counts[c], replace=True) for c in np.unique(ytr) if counts[c] < n]
    idx = np.concatenate([np.arange(len(ytr))] + extra)
    return Xtr.iloc[idx], ytr[idx]


out["imbalance"] = {}
for name in GRIDS:
    base = {k: v for k, v in best[name].items()}
    variants = {"none": dict(base, cw=None), "class_weight": dict(base, cw="balanced"), "oversampling": dict(base, cw=None)}
    if name == "MLP":
        variants.pop("class_weight")  # MLPClassifier has no class weights
    res = {}
    for vname, p in variants.items():
        v, t = [], []
        # oversampling is random, so it uses seeds 0-2 even for the deterministic Logistic Regression
        for s in (SEL_SEEDS if vname == "oversampling" else seeds_for(name, SEL_SEEDS)):
            Xtr, ytr = (oversample(X["train"], y["train"], s) if vname == "oversampling" else (X["train"], y["train"]))
            m = fit(name, p, Xtr, ytr, s)
            v.append(mf1(y["val"], m.predict(X["val"]), VAL_LABELS)); t.append(mf1(y["test"], m.predict(X["test"])))
        res[vname] = {"val": round(float(np.mean(v)), 6), "test": round(float(np.mean(t)), 6)}
    out["imbalance"][name] = res
    print(name, res, flush=True)

# ------------------------------------------------------------------ 4. sensor ablation (validation only)
print("\n== 4. sensor ablation ==", flush=True)
out["ablation_val"] = {}
sets = {"All": F}
sets.update({f"Without {g}": [c for c in F if c not in cols] for g, cols in GROUPS.items()})
sets.update({f"Only {g}": cols for g, cols in GROUPS.items()})
for name in GRIDS:
    res = {}
    for sname, cols in sets.items():
        v = [mf1(y["val"], fit(name, best[name], X["train"][cols], y["train"], s).predict(X["val"][cols]), VAL_LABELS)
             for s in seeds_for(name, SEL_SEEDS)]
        res[sname] = round(float(np.mean(v)), 6)
    out["ablation_val"][name] = res
    print(name, res, flush=True)

# ------------------------------------------------------------------ 5. robustness: noise and missing sensors
print("\n== 5. robustness ==", flush=True)
std = X["train"][CONT].std()
mean_tr = X["train"].mean()
LEVELS = [0, 0.1, 0.25, 0.5, 1.0]
models = {name: [fit(name, best[name], X["train"], y["train"], s) for s in seeds_for(name, SEL_SEEDS)] for name in GRIDS}
out["noise"] = {}
for name, ms in models.items():
    res = {}
    for lv in LEVELS:
        sc = {"val": [], "test": []}
        for rep in range(3):
            r = np.random.default_rng(100 + rep)
            for k, labs in (("val", VAL_LABELS), ("test", LABELS)):
                Xn = X[k].copy()
                Xn[CONT] = Xn[CONT] + r.normal(0, 1, Xn[CONT].shape) * (lv * std.to_numpy())
                sc[k] += [mf1(y[k], m.predict(Xn), labs) for m in ms]
        res[str(lv)] = {k: round(float(np.mean(v)), 6) for k, v in sc.items()}
    out["noise"][name] = res
    print(name, res, flush=True)

knn = KNNImputer(n_neighbors=5).fit(StandardScaler().fit(X["train"]).transform(X["train"]))
scaler_imp = StandardScaler().fit(X["train"])


def impute_knn(Xk, cols):
    Z = pd.DataFrame(scaler_imp.transform(Xk), columns=F, index=Xk.index)
    Z[cols] = np.nan
    Z = pd.DataFrame(knn.transform(Z), columns=F, index=Xk.index)
    return pd.DataFrame(scaler_imp.inverse_transform(Z), columns=F, index=Xk.index)


out["missing"] = {}
imputed = {}
for k in ("val", "test"):
    for g, cols in GROUPS.items():
        Xm = X[k].copy(); Xm[cols] = mean_tr[cols].to_numpy()
        imputed[(k, g, "mean")] = Xm
        imputed[(k, g, "knn")] = impute_knn(X[k], cols)
for name, ms in models.items():
    res = {}
    for g, cols in GROUPS.items():
        row = {}
        for k, labs in (("val", VAL_LABELS), ("test", LABELS)):
            for strat in ("mean", "knn"):
                row[f"{k}_{strat}"] = round(float(np.mean([mf1(y[k], m.predict(imputed[(k, g, strat)]), labs) for m in ms])), 6)
            keep = [c for c in F if c not in cols]
            row[f"{k}_retrain"] = round(float(np.mean([mf1(y[k], fit(name, best[name], X["train"][keep], y["train"], s)
                                                            .predict(X[k][keep]), labs)
                                                        for s in seeds_for(name, SEL_SEEDS)])), 6)
        res[g] = row
    out["missing"][name] = res
    print(name, res, flush=True)

# ------------------------------------------------------------------ 6. efficiency
print("\n== 6. efficiency ==", flush=True)
out["efficiency"] = {}
for name in GRIDS:
    t0 = time.perf_counter(); m = fit(name, best[name], X["train"], y["train"], 0); tt = time.perf_counter() - t0
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        m.predict(X["test"])
    inf = (time.perf_counter() - t0) / reps / len(X["test"]) * 1e6
    out["efficiency"][name] = {"train_s": round(tt, 3), "inference_us_per_sample": round(inf, 2),
                               "size_kb": round(len(pickle.dumps(m)) / 1024, 1),
                               "test_macro_f1_tuned": out["final"][f"{name}_tuned"]["test"]["mean"]}
    print(name, out["efficiency"][name], flush=True)

# ------------------------------------------------------------------ 7. leave-one-day-out (diagnostic)
print("\n== 7. leave-one-day-out ==", flush=True)
out["lodo"] = {}
for name in GRIDS:
    res = {}
    for d in ["2017/12/22", "2017/12/23", "2018/01/10"]:
        tr, te = df[df.Date != d], df[df.Date == d]
        labs = sorted(te[TARGET].unique())
        res[d] = round(float(np.mean([mf1(te[TARGET], fit(name, best[name], tr[F], tr[TARGET].to_numpy(), s)
                                          .predict(te[F]), labs) for s in seeds_for(name, SEL_SEEDS)])), 6)
    res["mean"] = round(float(np.mean(list(res.values()))), 6)
    out["lodo"][name] = res
    print(name, res, flush=True)

(RES_DIR / "final_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print("wrote", RES_DIR / "final_results.json")
