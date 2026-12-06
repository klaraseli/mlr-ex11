"""Refit the best pipeline of the study on all training jobs and predict the test jobs.

    python refit.py study/journal.log <train table> <test table> predictions.csv

Reads the study (read only), takes the best trial's parameters, trains the
pipeline on ALL training rows (fixed random_state, so the result is
reproducible) and writes job_id,pred with pred = predicted log1p(wait_s).
"""
import sys

import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileSymlinkLock

import pipeline

journal, train_path, test_path, out = sys.argv[1:5]
storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileSymlinkLock(journal)))
study = optuna.load_study(study_name="ex11_wait", storage=storage)
best = study.best_trial
print(f"best trial {best.number}: validation MAE {best.value:.4f}\n{best.params}", flush=True)

train, test = pipeline.load(train_path), pipeline.load(test_path)
cols = pipeline.columns(train, best.params)
model = pipeline.make_model(best.params).fit(train[cols], pipeline.target(train))
pred = pd.DataFrame({"job_id": test["job_id"], "pred": model.predict(test[cols])})
pred.to_csv(out, index=False)
print(f"written {out}: {len(pred)} rows, {len(cols)} features", flush=True)
