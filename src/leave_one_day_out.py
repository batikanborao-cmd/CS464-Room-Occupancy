"""Leave-one-occupied-day-out check (diagnostic; never used to choose models or hyperparameters).

Each occupied day is held out in turn and the model is trained on all other days.
"preliminary" repeats the setup behind the ~74% in the proposal (300 trees, seed 0).
Macro-F1 is given over the classes present on the held-out day and, as in the preliminary run,
over the union of true and predicted classes (the scikit-learn default).
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RES_DIR, TARGET, feature_columns, load_data

MODELS = {
    "RF preliminary (300 trees, seed 0)": lambda: RandomForestClassifier(300, random_state=0, n_jobs=-1),
    "RF baseline (100 trees, seed 42)": lambda: RandomForestClassifier(random_state=42, n_jobs=-1),
    "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
}

df = load_data()
F = feature_columns(df)
out = {}
for name, make in MODELS.items():
    rows = {}
    for d in ["2017/12/22", "2017/12/23", "2018/01/10"]:
        tr, te = df[df.Date != d], df[df.Date == d]
        p = make().fit(tr[F], tr[TARGET]).predict(te[F])
        y = te[TARGET]
        rows[d] = {
            "macro_f1_present": round(float(f1_score(y, p, labels=sorted(y.unique()), average="macro", zero_division=0)), 4),
            "macro_f1_default": round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y, p)), 4),
        }
    rows["mean"] = {k: round(float(np.mean([rows[d][k] for d in list(rows)])), 4) for k in rows["2017/12/22"]}
    out[name] = rows
    print(name, json.dumps(rows))
(RES_DIR / "leave_one_day_out.json").write_text(json.dumps(out, indent=2))
