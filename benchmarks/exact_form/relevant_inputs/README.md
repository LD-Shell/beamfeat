# exact_form: the relevant inputs tried first

**With 20 extra columns beside 45 published formulas, one of them correlated with a true input, equations of the right form rose from 18.5% to 42.2% without noise and
from 14.8% to 32.6% at 10% noise, and none was lost. All conditions set beforehand held, so `exact_form` does it.** The conditions
were written before any fit ([`PLAN.md`](PLAN.md)); every table is in [`TABLES.md`](TABLES.md).

The lists of whole equations shorten as inputs are added, so unrelated columns can hide a law of two or three. A smooth fit in the
ranks of the search rows now picks the inputs the target depends on given the others, among any number of columns. These get the
lists; of more than three or four, the most useful few are also tried on their own; all inputs follow only when something is left
that an input left out is associated with. This replaced the step of [`../few_inputs/`](../few_inputs/README.md), "before" here.

| condition | result |
| :-- | :-- |
| (a) 45 formulas with three added columns: more equations of the right form, 95% interval above 0, at most 1% of fits lose it | +5.2 points (1.1 to 10.4); 2 of 270 lost |
| the same with 20 added columns: at most 1% lose it | +20.7 points; 0 of 270 lost |
| (b) SRBench's laws with three added columns: no fewer exact formulas, at most 1% of splits lose one | 47.3% instead of 38.2%; 0 of 780 lost |
| (c) no added columns: at most 0.5% of splits lose the form | 0 of 1,050 |
| (d) 105 PMLB tables: no more lose than gain 0.005 of R², none over 0.02 | 48 up and 3 down, by 0.019 at most |
| (e) false discovery rate at most the nominal 10% | at most 2.5%, as before |
| (f) median fit time at most that of before | 0.99 times over all fits; see below |

- **This is the second design.** The first failed (d) and narrowly (a), so the second was judged on formulas and seeds the first
  was not. They are not untouched data: 242 of the 315 table splits and most SRBench cases had been fitted in earlier studies here,
  and three formulas are proportional to one of the first design's. `PLAN.md` says what changed; the first design's records are in `results/first_design/`.
- **Tables that gained are mostly simulated:** 44 of the 48 are Friedman simulations (`fri`). The three that fell are too.
- **The limit on the largest fall held for these three splits, not for every three.** On seeds 26 to 28
  `606_fri_c2_1000_10` fell by 0.10 of mean R², and on seeds 20 to 22 `557_analcatdata_apnea1` by 0.06.
- **Time depends on the table.** A fit takes 0.88 to 0.98 times as long on the laws and formulas with up to three added columns, but
  1.15 times on the PMLB tables and 1.13 with 20 added columns, where the step before did little or nothing.
- **An unrelated column can still be read:** by 26% of the equations at 10% noise with three added columns, 42% before. One of the
  three follows a true input. `input_test="equation"` tests the columns.

```bash
python run.py second_3 second_20 second_0 srbench_3 srbench_0 tables null
python run.py --report > TABLES.md
```

`tables` takes its tables from the files in `$PMLB_CACHE`: put there those named in `results/tables.csv.gz` and no others, since a
classification table with more than ten classes would be fitted as well.
