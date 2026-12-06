# Lab 11 hand-in: predicting the queue wait of MetaCentrum jobs

Target `log1p(wait_s)`, metric MAE.

## What is tuned

One Optuna study (`study/journal.log`, study name `ex11_wait`) tunes the whole
pipeline (`pipeline.py`):

- feature-group switches `use_cal`, `use_uid`, `use_sys`, `use_que`, `use_usr`,
  `use_w1h`, `use_w6h`, `use_w24h`, `use_w7d` (`req_` is always on;
  `job_id` and `t_submit_s` are never features),
- `HistGradientBoostingRegressor(loss="absolute_error")`: `learning_rate`,
  `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`
  (`random_state=0`).

Objective: the mean MAE over three time-based validation months (August,
September, October 2023), each trained on all jobs submitted before the month.
To keep a trial at tens of seconds, each training set is a fixed random
subsample of 120,000 rows (seed 0); the final refit uses all training rows.

Sampler: `TPESampler(constant_liar=True)` (no fixed seed). Storage:
`JournalStorage(JournalFileBackend(..., lock_obj=JournalFileSymlinkLock(...)))`
on the home storage, shared by all workers. Budgets: `MaxTrialsCallback(600)`
for the whole study, `timeout=` 480 s per worker (walltime 20 min). Every
trial sets the user attributes `node` and `pbs_job`.

## Files

| File | What it is |
| --- | --- |
| `pipeline.py` | the pipeline, its search space and the time-based validation (shared) |
| `worker.py`, `worker.pbs` | one worker of the study (2 CPUs, 4 GB, 20 min) |
| `submit_workers.sh` | submission method: `N` independent `qsub worker.pbs` |
| `refit.py`, `refit.pbs` | best trial refit on all training rows, predicts the test jobs |
| `requirements.txt` | installed by `uv` into each job's scratch |
| `study/journal.log` | the study, as the workers wrote it |
| `predictions.csv` | `job_id,pred` (pred = predicted `log1p(wait_s)`), 112,109 rows |

## Commands run (on the frontend, in `~/MLR-metacentrum-starter/handin`)

```bash
bash submit_workers.sh 16        # 16 workers at once (BUDGET 480 s each)
python3 ../check_study.py study/journal.log     # watched once a minute
qsub refit.pbs                   # after the workers ended -> predictions.csv
```

Reproduce the predictions:

```bash
python refit.py study/journal.log ../data/ex11_jobs_train.csv.gz ../data/ex11_jobs_test.csv.gz predictions.csv
```

## Result

- 298 complete trials (0 failed) from 16 PBS jobs on 10 machines, all running
  at the same time (23:02-23:11 CET, 6 Dec 2026); `check_study.py` -> `OK (16)`.
- Best trial 282, validation MAE (mean of Aug/Sep/Oct) **1.0582**: all feature
  groups except `sys_` and `w24h_`; `learning_rate=0.111`, `max_iter=300`,
  `max_leaf_nodes=126`, `min_samples_leaf=88`, `l2_regularization=0.114`.
- Refit (job 26347894, 54 features, all 536,043 training rows) wrote
  `predictions.csv` with 112,109 rows.
