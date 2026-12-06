# Lab 11: guided steps

## Step 1: CPU job

| Job | Samples | Rate | Error | Run time |
| --- | --- | --- | --- | --- |
| `pi_small` (26206760) | 2,000,000 | 1.96 M samples/s | 1.28e-03 | 1.0 s |
| `pi_big` (26206883) | 20,000,000 | 2.64 M samples/s | 4.25e-04 | 7.6 s |

The slower rate (used in step 3): **1.96 M samples/s**.

## Step 2: interactive job

Outputs in `step2/step2_outputs.txt` (job 26206916, `qsub -I -l select=1:ncpus=2:mem=2gb:scratch_local=1gb -l walltime=0:15:00`).

1. **Which node did I get?** `tarkil16.grid.cesnet.cz` (`hostname`), not the
   frontend `skirit`; `exec_host = tarkil16/4*2`.
2. **Do `nproc` and `free -g` show my request or the whole machine?** Neither
   shows the request. `free -g` shows the whole machine (`Mem: total 125` GB,
   I asked for 2 GB) and `nproc --all` shows all `48` cores of the node.
   Plain `nproc` prints `1`, because it obeys `OMP_NUM_THREADS`, which PBS set
   to `1`. My request (2 CPUs, 2 GB) is only visible in PBS:
   `Resource_List.ncpus = 2`, `Resource_List.mem = 2gb`.
3. **Where is my scratch?** `$SCRATCHDIR = /scratch/local/klara257041/job_26206916.pbs-m1`,
   on the node's local disk `/scratch/local` (`/dev/md2`, 7.1T, 6.8T free,
   shared by all jobs on the node; my share is `scratch_local = 1gb`).
4. **Which PyTorch containers exist?** In `/cvmfs/singularity.metacentrum.cz/NGC/`:
   NVIDIA images `PyTorch:20.09-py3.SIF` to `PyTorch:26.06-py3.SIF` (27
   versions, newest `PyTorch:26.06-py3.SIF`), plus `opencv-NGC-PyTorch21.0{2,3,4}.SIF`
   and `JupyterLabPyTorch_Job.sh`.

## Step 3: broken job

1. **Which line reveals the cause?** In `pi_precise.e26207169`:
   `=>> PBS: job killed: walltime 126 exceeded limit 120`
   (the first try, 26207159: `walltime 153 exceeded limit 120`). The `.o` file
   stops at `30 % done after 117.8 s`, with no `finished` line and no
   `results/` folder.
2. **What did I change and why?** `#PBS -l walltime=0:02:00` to
   `#PBS -l walltime=0:20:00`. 10^9 samples at the slower rate of step 1
   (1.96 M samples/s) need about 510 s (8.5 min), much more than 120 s; 20 min
   leaves a safety margin for a slower node. The fixed job 26333997 used
   `resources_used.walltime = 00:06:31`, ended with `Exit_status = 0` and
   `finished Sun Dec 6 15:42:31`, and its error is `3.76e-05` (vs `1.28e-03`
   for 2 M samples).

## Step 4: container job

Job 26334115 ran `PyTorch:26.06-py3.SIF` on the CPU (`elmo2-1`): validation
accuracy `0.8933` after 300 epochs (`step4/results/26334115/metrics_0.json`).

## Step 5: first job via the agent

Job 26347686 (RBF SVM, C=10, gamma=0.1, `uv` environment): CV accuracy
`0.9289 +- 0.0100`, test accuracy `0.9356`.

Variant (`step5/variant/`, job 26347697): the same job moved into the PyTorch
container of step 4 (`pip --user` adds scikit-learn and pandas), with four models:

| Model | CV accuracy | Test accuracy |
| --- | --- | --- |
| RBF SVM (C=10, gamma=0.1) | 0.9289 | 0.9356 |
| logistic regression (C=1) | 0.9319 | 0.9333 |
| random forest (300 trees) | 0.9081 | 0.8978 |
| kNN (k=15) | 0.8496 | 0.8511 |

## Step 6: job array

`qsub -J 1-8 job.pbs` (array 26347707[]): best `C = 3`, CV accuracy `0.9309`;
the smallest `C = 0.01` gives `0.6126` (`step6/results/summary.csv`).
