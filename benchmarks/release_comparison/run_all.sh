#!/bin/bash
# Rerun the whole comparison: about 46,000 fits.
# Needs venvs/<version> for 0.4.2, 0.5.0, 0.6.0, 0.6.1, 0.7.0, 0.8.0, 0.8.2, 0.8.3, 0.10.0 and 0.11.0,
# and venvs/0.9.0-gaps for 0.9.0 (PROVENANCE.md).
# New records go to results/<study>_<version>_<part>.jsonl and take
# precedence over the archived results/<study>.jsonl.gz in report.py.
set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JOBS=${JOBS:-3}
mkdir -p logs

# Every job stops itself, recording the fit that ran, if its memory passes
# 3 GB (harness.py --limit-mb).
{
  for v in 0.4.2 0.5.0 0.6.0 0.6.1 0.7.0 0.8.0 0.8.2 0.8.3; do
    for part in 1/4 2/4 3/4 4/4; do echo "$v designs $part"; done
    for study in stress feynman suite highdim junk knockoff; do echo "$v $study 1/1"; done
  done
} | xargs -P "$JOBS" -L 1 sh -c \
  'venvs/$0/bin/python -I harness.py --version $0 --study $1 --part $2 > "logs/$0_$1_$(echo $2 | tr / _).log" 2>&1'

# 0.9.0 at its default and its two re-test settings; the knockoff selector is
# 0.8.3's, so 0.9.0 skips the knockoff designs.
{
  for part in 1/4 2/4 3/4 4/4; do echo "designs $part"; done
  for study in stress feynman suite highdim junk; do echo "$study 1/1"; done
} | xargs -P "$JOBS" -L 1 sh -c \
  'venvs/0.9.0-gaps/bin/python -I harness.py --version 0.9.0 --study $0 --part $1 \
     --configs gaps,gaps_whole_conditional,gaps_alpha_conditional > "logs/0.9.0_$0_$(echo $1 | tr / _).log" 2>&1'

# 0.10.0 at its default, size_light and frequency; knockoff is unchanged.
{
  for part in 1/4 2/4 3/4 4/4; do echo "designs $part"; done
  for study in stress feynman suite highdim junk; do echo "$study 1/1"; done
} | xargs -P "$JOBS" -L 1 sh -c \
  'venvs/0.10.0/bin/python -I harness.py --version 0.10.0 --study $0 --part $1 > "logs/0.10.0_$0_$(echo $1 | tr / _).log" 2>&1'

# 0.11.0 at its default, no_exact_form and exact_tested; knockoff is unchanged.
{
  for part in 1/4 2/4 3/4 4/4; do echo "designs $part"; done
  for study in stress highdim suite; do echo "$study 1/2"; echo "$study 2/2"; done
  for study in feynman junk; do echo "$study 1/1"; done
} | xargs -P "$JOBS" -L 1 sh -c \
  'venvs/0.11.0/bin/python -I harness.py --version 0.11.0 --study $0 --part $1 > "logs/0.11.0_$0_$(echo $1 | tr / _).log" 2>&1'

# input_test on California housing, alone. 0.6.0's passes 7 GB on every split
# (fixed in 0.6.1); to record that, run it too, with
#   venvs/0.6.0/bin/python -I harness.py --version 0.6.0 --study suite --heavy --limit-mb 7000
venvs/0.6.1/bin/python -I harness.py --version 0.6.1 --study suite --heavy > logs/0.6.1_suite_heavy.log 2>&1

# Splits with held-out rows some model cannot predict, scored on the rows all predict.
for v in 0.4.2 0.5.0 0.6.0 0.6.1 0.7.0 0.8.0 0.8.2 0.8.3 0.10.0 0.11.0; do venvs/$v/bin/python -I rescore.py fit $v; done
venvs/0.9.0-gaps/bin/python -I rescore.py fit 0.9.0 gaps,gaps_whole_conditional,gaps_alpha_conditional
venvs/0.11.0/bin/python -I rescore.py combine > logs/rescore.log

# Speed and memory, one fit at a time.
venvs/0.7.0/bin/python -I perf.py > logs/perf.log
venvs/0.7.0/bin/python -I perf.py --settings 0.4.2:default,0.5.0:default perf_042.jsonl > logs/perf_042.log
venvs/0.7.0/bin/python -I perf.py --settings 0.6.1:default,0.7.0:default,0.7.0:no_magnitude_slots perf_070.jsonl \
    > logs/perf_070.log
venvs/0.8.0/bin/python -I perf.py --settings 0.7.0:default,0.8.0:default,0.8.0:residual_slots perf_080.jsonl \
    > logs/perf_080.log
venvs/0.8.2/bin/python -I perf.py --settings 0.8.0:default,0.8.2:default,0.8.2:sin_cos perf_082.jsonl \
    > logs/perf_082.log
venvs/0.8.3/bin/python -I perf.py --settings 0.8.2:default,0.8.3:default perf_083.jsonl > logs/perf_083.log
venvs/0.9.0-gaps/bin/python -I perf.py --settings 0.8.3:default,0.9.0:gaps,0.8.3:alpha_conditional,0.9.0:gaps_alpha_conditional \
    perf_090.jsonl > logs/perf_090.log
venvs/0.10.0/bin/python -I perf.py --settings 0.9.0:gaps,0.10.0:default,0.10.0:size_light,0.10.0:frequency \
    perf_0100.jsonl > logs/perf_0100.log
venvs/0.11.0/bin/python -I perf.py --settings 0.10.0:default,0.11.0:default,0.11.0:no_exact_form,0.11.0:exact_tested \
    perf_0110.jsonl > logs/perf_0110.log

venvs/0.11.0/bin/python -I report.py > TABLES.md
