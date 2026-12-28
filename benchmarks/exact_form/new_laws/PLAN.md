# Should `exact_form` be on by default? A test on laws not used to choose its lists

Written 2026-12-28, before any fit.

**Laws.** Every law of two published collections, none picked by hand:
the classic symbolic regression problems (`benchmarks.csv` of the DSO repository: Keijzer, Korns, Koza,
Nguyen, Livermore, Livermore2, Vladislavleva, Jin, ...) and ODEBench (each component of its 63 systems).
Left out by rule (`laws.py` prints the list): laws with the form of one of SRBench's 130, up to constants
and the order of the inputs; repeats within the collections, by the same rule; `y = x` alone; laws that
are finite on fewer than 5% of the rows of their published range; `harmonic`.

**Data.** Inputs uniform over the published range (ODEBench: the box its two published trajectories span).
All the columns the collection lists are given, used by the law or not. 1,000 training rows, 1,000 test
rows without noise. Noise 0, 1% and 10% of the target's root mean square. Five seeds.
Also 200 training rows.

**Settings.** The package default, and the default search with SRBench's settings (`max_depth=3`, fitted
frequencies). Each with nothing, whole equations only, rounding only, and `exact_form`.

**Measures.** *Exact*: SRBench's rule (constants rounded to three decimals, here three significant digits
below 1; equal up to a constant or a factor), checked numerically, law and model rounded alike.
*Right terms*: the noise-free law is a combination of the printed terms, all needed.
*Test R²* on the noise-free rows.

**Turned on by default in 0.11.0 only if all hold,** at the package default and 1,000 rows:

1. Exact formulas, averaged over the three noise levels, rise by at least 5 points, and the 95% interval
   (resampling laws) is above zero.
2. At most 1% of splits lose an exact formula the default had.
3. At each noise level, no more laws lose than gain over 0.005 in test R² (mean over seeds).
4. On real tables with more than seven inputs, not measured before: no more tables lose than gain over
   0.005 in held-out R², and none loses more than 0.01.
5. Median fit time at most 1.5 times the default's.

Otherwise the defaults stay as they are.

Details fixed after a 21-law pilot that showed only times and errors: tables are cut to 10,000 rows at random;
`fri_*` tables, which are simulated, are reported apart from the rest; the default-search runs use five seeds,
the runs with SRBench's search settings and with 200 rows three.
Tables with missing values (auto_insurance_price, auto_insurance_losses) are fitted on their complete rows.

## Second run, 2026-12-28 (written before it)

The first run met every condition but time: 2.11 times. Since then the same fits were made faster, a denominator
with a pole at the edge of the training rows is refused, and settings `exact_form` had ignored are respected. The
term lists are unchanged. The five conditions, laws, splits and scoring are the same, and all fits are repeated.
One thing is not blind: the pole check was found on one of these laws
(Livermore2-Vars4-22 at 200 rows). The conditions are judged at 1,000 rows, where that law is one of 246.
