#!/bin/bash
# Submit N independent worker jobs (default 20) of the shared study; run in handin/ on a frontend.
#   bash submit_workers.sh 20
N="${1:-20}"
cd "$(dirname "$0")" || exit 1
mkdir -p study
for i in $(seq 1 "$N"); do qsub worker.pbs; done
