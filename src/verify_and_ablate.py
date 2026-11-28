"""Split verification, second model (Logistic Regression) and sensor ablation.

Ablation is scored on VALIDATION only, so the test day is not used to choose sensors.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABELS, RES_DIR, SPLIT_DAYS, TARGET, feature_columns, get_split, load_data

df = load_data()
F = feature_columns(df)
S = get_split(df)
VAL_LABELS = [0, 2, 3]
out = {}


def rf(seed=42):
    return RandomForestClassifier(random_state=seed, n_jobs=-1)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def mf1(y, p, labels=LABELS):
    return round(float(f1_score(y, p, labels=labels, average="macro", zero_division=0)), 4)


print("== 1. day overlap ==")
days = {k: set(v.Date) for k, v in S.items()}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    print(a, b, "shared days:", days[a] & days[b])

print("\n== 2. smallest time gap between splits ==")
for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
    ta, tb = S[a].Timestamp.sort_values(), S[b].Timestamp.sort_values()
    m = pd.merge_asof(tb.to_frame("t"), ta.to_frame("n").assign(t=lambda d: d.n), on="t", direction="nearest")
    print(a, b, "min gap:", (m.t - m.n).abs().min())
print("exact duplicate feature rows: test rows also in train =",
      int(S["test"][F].apply(tuple, axis=1).isin(set(S["train"][F].apply(tuple, axis=1))).sum()), "of", len(S["test"]))

print("\n== 3. RF with boundary removed ==")
te = S["test"]
for name, tr in {
    "current split": S["train"],
    "train without 24 Dec": S["train"][S["train"].Date != "2017/12/24"],
    "train minus 1 h around test day": S["train"][(S["train"].Timestamp < te.Timestamp.min() - pd.Timedelta("1h"))
                                                   | (S["train"].Timestamp > te.Timestamp.max() + pd.Timedelta("1h"))],
}.items():
    p = rf().fit(tr[F], tr[TARGET]).predict(te[F])
    print(f"{name}: n={len(tr)} test macro-F1={mf1(te[TARGET], p)}")
occ = te[te.Timestamp.dt.hour.between(11, 19)]
p = rf().fit(S["train"][F], S["train"][TARGET]).predict(occ[F])
print("test 11:00-19:59 only (occupied hours): n", len(occ), "macro-F1", mf1(occ[TARGET], p))

print("\n== 4. other day-based splits (which could give ~74%?) ==")
for d in ["2017/12/22", "2017/12/23", "2018/01/10"]:
    tr, t = df[df.Date != d], df[df.Date == d]
    labs = sorted(t[TARGET].unique())
    p = rf().fit(tr[F], tr[TARGET]).predict(t[F])
    print("leave out", d, "macro-F1 (present classes", labs, ")=", mf1(t[TARGET], p, labs), "| 4 classes =", mf1(t[TARGET], p))
tr, t = df[df.Date < "2018"], df[df.Date >= "2018"]
p = rf().fit(tr[F], tr[TARGET]).predict(t[F])
print("train Dec, test Jan: 4-class", mf1(t[TARGET], p), "present-class", mf1(t[TARGET], p, VAL_LABELS))

print("\n== 5. models and seeds ==")
seeds = {k: [] for k in ("val", "test")}
for s in range(10):
    m = rf(s).fit(S["train"][F], S["train"][TARGET])
    seeds["val"].append(mf1(S["val"][TARGET], m.predict(S["val"][F]), VAL_LABELS))
    seeds["test"].append(mf1(S["test"][TARGET], m.predict(S["test"][F])))
for k, v in seeds.items():
    print(f"RF 10 seeds {k}: mean {np.mean(v):.3f} min {min(v):.3f} max {max(v):.3f}")
out["rf_seeds"] = seeds
for name, mk in (("RF", rf), ("LR", lr)):
    m = mk().fit(S["train"][F], S["train"][TARGET])
    r = {}
    for k, labs in (("train", LABELS), ("val", VAL_LABELS), ("test", LABELS)):
        pr = m.predict(S[k][F])
        r[k] = {"macro_f1": mf1(S[k][TARGET], pr, labs), "accuracy": round(accuracy_score(S[k][TARGET], pr), 4)}
        if k != "train":
            r[k]["confusion"] = confusion_matrix(S[k][TARGET], pr, labels=LABELS).tolist()
    out[name] = r
    print(name, r)

print("\n== 6. sensor ablation (VALIDATION, classes 0/2/3) ==")
G = {"temp": [c for c in F if "Temp" in c], "light": [c for c in F if "Light" in c],
     "sound": [c for c in F if "Sound" in c], "co2": [c for c in F if "CO2" in c], "pir": [c for c in F if "PIR" in c]}
sets = {"all": F}
sets.update({f"without {g}": [c for c in F if c not in cols] for g, cols in G.items()})
sets.update({f"only {g}": cols for g, cols in G.items()})
out["ablation_val"] = {}
for name, cols in sets.items():
    row = {}
    v = [mf1(S["val"][TARGET], rf(s).fit(S["train"][cols], S["train"][TARGET]).predict(S["val"][cols]), VAL_LABELS)
         for s in range(5)]
    row["RF_mean"], row["RF_min"], row["RF_max"] = round(float(np.mean(v)), 3), min(v), max(v)
    row["LR"] = mf1(S["val"][TARGET], lr().fit(S["train"][cols], S["train"][TARGET]).predict(S["val"][cols]), VAL_LABELS)
    out["ablation_val"][name] = row
    print(f"{name:14s}", row)

print("\n== 7. val class 2/3 light, by hour ==")
v = S["val"][S["val"][TARGET] > 0]
print(v.groupby([TARGET, v.Timestamp.dt.hour])[["S1_Light", "S2_Light", "S5_CO2"]].mean().round(1))
print(v.groupby(TARGET)[["S1_Light"]].describe().round(1).to_string())
RES_DIR.joinpath("verify_and_ablate.json").write_text(json.dumps(out, indent=2))
