#!/bin/bash
# The release comparison's items under beamfeat 0.8.2 with three denominator rules (guard.py):
# default, fix and none, on 1,430 items. Results go to results/<study>_0.8.2_<part>.jsonl;
# a stopped job resumes at its next fit.
set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JOBS=${JOBS:-4}
mkdir -p logs results
{
  for part in 1/4 2/4 3/4 4/4; do echo "designs $part"; done
  for study in stress feynman suite highdim junk; do echo "$study 1/1"; done
} | xargs -P "$JOBS" -L 1 sh -c \
  'venv/bin/python -I -B harness.py --study $0 --part $1 > "logs/$0_$(echo $1 | tr / _).log" 2>&1'
echo "release comparison done"
