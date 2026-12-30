# exact_form: a search on a few of the inputs

> Replaced by [`../relevant_inputs/`](../relevant_inputs/README.md), which was measured against this step. The code measured here is
> that of commit 12796e5. The next one, b56ef3c, cancels an input that divides itself out of a formula and prints 293 of the 774
> formulas below exactly instead of 284.

**With three junk columns added to SRBench's laws, trying the leading two to four of five to twelve inputs on their own raised
exact formulas from 31.8% to 36.7%, and no split lost one. All conditions set beforehand held, so `exact_form` does it.** The
conditions were written before any fit ([`PLAN.md`](PLAN.md)); every table is in [`TABLES.md`](TABLES.md).

The lists of whole equations shorten as inputs are added, so irrelevant columns can hide a law of two or three.

| condition | result |
| :-- | :-- |
| (a) SRBench's laws with junk: more exact formulas, 95% interval above 0, at most 1% of splits lose one | +4.9 points (2.1 to 8.4), 0 of 774 lost |
| (b) laws without junk: at most 0.5% of splits lose one, no more laws lose than gain 0.005 of test R² | 0 of 730 lost; 14 laws up and 0 down on the new laws, 1 and 0 on SRBench's |
| (c) PMLB tables with 5 to 12 inputs: no more lose than gain 0.005, none over 0.02 | 9 up and 0 down of 59; all 9 that rose are simulated |
| (d) false discovery rate at most the nominal 10% | at most 2.1%, as without the step |
| (e) median fit time at most 1.15 times | 1.11; by panel from 1.00 to 1.18; on the 13 tables above 5,000 rows 1.35, at most 1.58 |
| (f) nothing changes below 5 or above 12 inputs, or under 200 search rows | by construction, and tested |

- **The new laws with junk columns** are where the idea was developed, so they were not judged: exact formulas rose from 7.2% to
  10.3%, none lost, and test R² rose by more than 0.005 on 48 law and noise pairs and fell on 3, by 0.36 at most.
- **Also tried, and left out:** taking the inputs from the search's own best formulas instead. On SRBench's laws with junk it gained
  20 exact formulas and lost 1 of 774, but on the new laws with junk it gained 4 and lost 5 of 1,186 and lowered R² on more laws
  than it raised.

```bash
python run.py srbench_junk new_laws_junk srbench new_laws tables null
python run.py --report > TABLES.md
```
