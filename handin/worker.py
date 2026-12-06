"""One worker of the shared Optuna study. Run by worker.pbs (many copies at once).

    python worker.py <journal.log> <train table> <time budget in seconds>

All workers share one journal file on the home storage (JournalFileBackend with
the symlink lock, which works on the network file system). TPE with
constant_liar, so that parallel workers do not all try the same point.
Every trial records the node and the PBS job it ran in.
"""
import os
import socket
import sys
import time

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileSymlinkLock
from optuna.study import MaxTrialsCallback
from optuna.trial import TrialState

import pipeline

STUDY = "ex11_wait"
MAX_TRIALS = 600            # budget of the whole study (complete trials)
MAX_TRAIN_ROWS = 120_000    # subsample per validation fold, keeps a trial short

journal, train_path, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
df = pipeline.load(train_path)
print(f"loaded {len(df)} rows", flush=True)

storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileSymlinkLock(journal)))
sampler = optuna.samplers.TPESampler(constant_liar=True, n_startup_trials=20)
for attempt in range(10):   # many workers start at once: one creates the study, the rest load it
    try:
        study = optuna.create_study(study_name=STUDY, storage=storage, direction="minimize",
                                    sampler=sampler, load_if_exists=True)
        break
    except optuna.exceptions.DuplicatedStudyError:
        time.sleep(1 + attempt)

node, job = socket.gethostname(), os.environ.get("PBS_JOBID", "local")


def objective(trial):
    trial.set_user_attr("node", node)
    trial.set_user_attr("pbs_job", job)
    params = pipeline.suggest(trial)
    t0 = time.time()
    mae, months = pipeline.validate(df, params, MAX_TRAIN_ROWS)
    for m, v in months.items():
        trial.set_user_attr(f"mae_{m}", round(v, 4))
    trial.set_user_attr("seconds", round(time.time() - t0, 1))
    return mae


study.optimize(objective, timeout=budget,
               callbacks=[MaxTrialsCallback(MAX_TRIALS, states=(TrialState.COMPLETE,))])
print(f"done; study has {len(study.trials)} trials, best {study.best_value:.4f}", flush=True)
