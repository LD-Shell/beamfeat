# Provenance

`run.py` fits each release in its own environment, those of
`benchmarks/release_comparison/` (PROVENANCE.md there): Python 3.12,
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0, sympy 1.14.0,
joblib 1.6.0; 0.8.0 from PyPI, 0.8.2 as 0.8.2.dev0 from commit f7410e3, whose
code fits as the release does. One BLAS thread, on a 22-core machine running
other work, so the recorded seconds are not timings.

The laws, their variable order and their sampling ranges are those of the AI
Feynman database's `FeynmanEquations.csv`, read from the copy at
<https://huggingface.co/spaces/MilesCranmer/PySR/resolve/cd54791900a69bb48515f3b51b8575bd9c56cf1c/datasets/FeynmanEquations.csv>
and written out by hand in `run.py`, so a rerun needs no download. They are
the 19 of its 100 laws whose formula uses sin, cos, arcsin or tanh. Each
law's data are drawn from `numpy.random.default_rng` seeded by the CRC-32 of
`"<law>:<draw>"`; every setting other than those named is the panel's
(`max_depth=3, beam_width=40, random_state=0`), and beamfeat is deterministic
given `random_state`, so a rerun in the same environment reproduces every
record. California housing is read, split and fitted as the release
comparison's `suite` study does (`harness.load_item`), with latitude and
longitude, columns 6 and 7, converted to radians.

```bash
../release_comparison/venvs/0.8.0/bin/python -I run.py --version 0.8.0
../release_comparison/venvs/0.8.2/bin/python -I run.py --version 0.8.2
../release_comparison/venvs/0.8.2/bin/python -I run.py --report > TABLES.md
../release_comparison/venvs/0.8.3/bin/python -I run.py --version 0.8.3
../release_comparison/venvs/0.11.0/bin/python -I run.py --version 0.11.0
```

0.8.3 ran as 0.8.3.dev0, whose package is the release's but for its version
string, with every thread of the machine in use. Its records differ from
0.8.2's in nine fits: eight on California housing, the same with and
without latitude and longitude named, and one draw of I.18.12 that neither
release solved. No table changes (`../rerun_0.8.3/`).

0.11.0 ran as 0.11.0.dev0, from commit e1139b1, at its default and with
`angle_columns`. Repeated on commit b8007a1, which settles ties between two
forms of one law, 4 of the 200 fits print the other form; those records were
replaced, and no table changed.

`run.py` skips the fits whose records are already in `results/`; move that folder
away first to run them again.

`results/records_<version>.jsonl` holds one record per fit, with the printed
formulas and the argument of every printed sin and cos. A law's form counts
as exact when its printed terms match the law's terms one to one, each
proportional to its counterpart, or when a single printed term is proportional
to the whole law (`feynman_panel.py`'s `_exact_form`).
