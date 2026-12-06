"""Step 5 variant: the step 5 job moved into the PyTorch container, with more models.

The same e-bike data, split, cleaning and preprocessing as 05_agent_job/train.py,
but four models instead of one: the RBF SVM of step 5, logistic regression,
random forest and k-nearest neighbours. For each: 5-fold CV accuracy on the
training trips and accuracy on the held-out test trips.

    python train.py ebikes.csv results/

Writes results/metrics.json (all models, the node and the PBS job) and
results/report.txt (a table and the confusion matrix of each model).
"""
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC = ["capacity_wh", "charge_pct", "battery_age_years", "distance_km",
           "ascent_m", "temperature_c", "headwind_kmh", "payload_kg"]
CATEGORICAL = ["surface", "bike_type", "assistance"]
N_JOBS = int(os.environ.get("OMP_NUM_THREADS", "1"))   # only the cores PBS gave us

MODELS = {
    "RBF SVM (C=10, gamma=0.1)": SVC(kernel="rbf", C=10.0, gamma=0.1),
    "logistic regression (C=1)": LogisticRegression(C=1.0, max_iter=2000),
    "random forest (300 trees)": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=N_JOBS),
    "kNN (k=15)": KNeighborsClassifier(n_neighbors=15),
}

data_path, out = sys.argv[1], sys.argv[2]
start = time.time()
ebikes = pd.read_csv(data_path)
X = ebikes[NUMERIC + CATEGORICAL].copy()
# Impossible readings become missing (a fixed rule, it learns nothing).
X.loc[~X["charge_pct"].between(0, 100), "charge_pct"] = np.nan
X.loc[X["distance_km"] <= 0, "distance_km"] = np.nan
X_train, X_test, y_train, y_test = train_test_split(
    X, ebikes["runs_out"], test_size=0.25, stratify=ebikes["runs_out"], random_state=42)

numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
folds = StratifiedKFold(5, shuffle=True, random_state=0)

results, report = [], []
for name, clf in MODELS.items():
    t0 = time.time()
    model = Pipeline([("prep", prep), ("model", clf)])
    cv = cross_val_score(model, X_train, y_train, cv=folds)
    pred = model.fit(X_train, y_train).predict(X_test)
    row = {"model": name, "cv_accuracy_mean": round(float(cv.mean()), 4),
           "cv_accuracy_std": round(float(cv.std()), 4),
           "test_accuracy": round(float((pred == y_test).mean()), 4),
           "seconds": round(time.time() - t0, 1)}
    results.append(row)
    report.append(f"{name}\n  CV {cv.mean():.4f} +- {cv.std():.4f}, test {row['test_accuracy']:.4f}\n"
                  f"  confusion matrix (rows true 0/1, columns predicted 0/1)\n"
                  f"  {confusion_matrix(y_test, pred).tolist()}\n")
    print(json.dumps(row), flush=True)

metrics = {"models": results, "n_train": len(y_train), "n_test": len(y_test),
           "node": socket.gethostname(), "pbs_job": os.environ.get("PBS_JOBID", "local"),
           "seconds": round(time.time() - start, 1)}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
with open(os.path.join(out, "report.txt"), "w") as f:
    f.write(f"e-bike data, {len(y_train)} training / {len(y_test)} test trips, "
            f"on {metrics['node']} (PBS job {metrics['pbs_job']})\n\n")
    f.write(f"{'model':30s} {'CV accuracy':>16s} {'test accuracy':>14s}\n")
    for r in results:
        f.write(f"{r['model']:30s} {r['cv_accuracy_mean']:.4f} +- {r['cv_accuracy_std']:.4f} "
                f"{r['test_accuracy']:14.4f}\n")
    f.write("\n" + "\n".join(report))
print(f"written {out}/metrics.json and {out}/report.txt")
