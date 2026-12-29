# The relevant inputs tried first: conditions, written before any fit of this study (2026-12-29)

**Before** (commit b56ef3c): with 5 to 12 inputs and 200 search rows, the two to four most associated with the target get the lists
of whole equations as well as all the inputs. **After:** with any number of inputs, those a smooth fit finds relevant given the
others get the lists first, and all inputs only when something is left that an input left out is associated with. Sines are taken of
the columns `angle_columns` names, if it names any. Constants as they are; nothing is tuned after this.

It was developed on 50 physics laws and the 246 laws of `../new_laws/`, with and without added columns: these are not judged.

"exact_form" does it by default only if all hold; otherwise it stays as before.

(a) 50 formulas of chemistry, engineering, biology and finance that played no part (`formulas.py`), 500 rows, noise 0 and 10%,
    3 seeds, three added columns (one follows a true input): more equations of the right form, 95% interval over formulas above 0,
    at most 1% of fits lose it. The same with 20 added columns: reported, and at most 1% lose it.
(b) SRBench's laws with three junk columns, noise 0 and 10%, 3 seeds: at least as many exact formulas, at most 1% of splits lose one.
(c) No added columns, on the 50 formulas and SRBench's laws: at most 0.5% of splits lose the form (the exact formula).
(d) PMLB tables with 2 to 100 inputs, 3 splits: no more tables lose than gain 0.005 of held-out R2, none loses over 0.02.
(e) Pure noise and laws beside unrelated columns, 3, 8 and 20 inputs, 200 replicates each: false discovery rate at most the nominal 10%.
(f) Median fit time at most that of before.

## Second design, written before any fit of it (2026-12-29)

The first design failed (d), and (a) narrowly (`results/first_design/`): seven of the 105 tables lost over 0.005, three of them 0.47, and
4 of 300 fits lost the right form. Two causes: five relevant inputs get shorter lists than the three or four before; and under noise
a longer look-alike could win, such as `sin(y)` for a small `y`. So now:

- of more than four (three) relevant inputs, the four (three) most useful are also tried on their own;
- each operator of an equation adds 1 to its BIC;
- the scan of denominators and the elimination work on many fits at once: same results, less time.

The conditions stay. What has been looked at is no longer judged, so (a) and (c) use the 45 formulas of `SECOND`, written now, and
(d) three new splits of the tables. SRBench's laws and the null designs had not been read. Nothing is tuned after this.

The run was stopped after a few minutes, before any result was read, and started again: tests on unusual tables had shown that a
0/1 column with as many zeros as ones stopped the smooth fit, and that a copy of a relevant column could be kept beside it.
