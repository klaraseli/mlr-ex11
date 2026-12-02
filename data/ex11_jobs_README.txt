ex11_jobs_train.csv.gz / ex11_jobs_test.csv.gz - MetaCentrum queue waits, 2023
==========================================================================

Derived from the MetaCentrum 2023 workload trace of D. Klusáček
(https://jsspp.org/workload/index.php?page=meta23). If you use this data, cite:

  D. Klusáček, V. Chlumský: Real-life HPC Workload Trace Featuring Refined Job
  Runtime Estimates. JSSPP 2024, Springer, doi:10.1007/978-3-031-74430-3_1.

and acknowledge, as the trace's page asks: "The workload trace from
MetaCentrum system was graciously provided by the e-INFRA CZ project
(ID:90254), supported by the Ministry of Education, Youth and Sports of the
Czech Republic."

Built by exercises/data/make_ex11_jobs.py (course MPA-MLR, lab 11).

Rows
  train: jobs submitted 15 Jan - 31 Oct 2023, a 6.5 % deterministic subsample,
         with the target column wait_s (seconds in the queue).
  test:  jobs submitted 1 Nov - 31 Dec 2023, an 8 % deterministic subsample,
         without the target.
  Task: predict log1p(wait_s) of the test jobs; metric MAE.
  536,043 train rows and 112,109 test rows (plus one header line each).

Every feature was computed on the FULL trace (10.1 M jobs) before subsampling,
and only from information available when the job was submitted (time t): the
job's own request, and other jobs that were submitted, started or finished
strictly before t. Counts are therefore counts in the whole MetaCentrum, not in
this sample.

Columns (prefix = feature group)
  job_id        row id (renumbered, not the id of the original trace)
  t_submit_s    submission time, seconds since 2023-01-01 00:00 CET
                (day d starts at d * 86400: 1 Aug = day 212, 1 Sep = 243,
                1 Oct = 273, 1 Nov = 304, where the test jobs start)
  req_*         the request: queue (categorical id), cores, nodes, walltime_h,
                ram_gb, ram_per_core_gb
  cal_*         hour, weekday (0 = Monday), Europe/Prague local time
  uid_user      anonymised user id of the trace (integer)
  sys_*         the whole system at t: jobs and cores queued and running, mean
                age of the queued jobs (hours), jobs submitted in the last 1 h
                and 24 h, jobs started / finished in the last 1 h
  que_*         the same inside the job's queue, plus the median log1p(wait)
                of the last 50 jobs of the queue that started before t and the
                log1p(wait) of the last one
  usr_*         the same for the job's user: queued/running jobs and cores,
                mean age of the queued jobs, jobs submitted in the last
                1 h / 24 h / 7 d, core-hours of the user's jobs that finished in
                the last 7 days, median log1p(wait) of the user's last 20
                started jobs
  w1h_ w6h_ w24h_ w7d_
                waits observed in a window before t: over the jobs that STARTED
                in [t - window, t), in the whole system (_all_) and in the
                job's queue (_q_): count n, mean and std of log1p(wait), and
                the fraction that waited more than 1 hour (gt1h). Empty where
                no job started in the window.
  wait_s        (train only) the target: seconds between submission and start
