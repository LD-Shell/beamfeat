# An extra search on a few of the inputs: conditions, written before any fit of the port (2026-12-28)

With 5 to 12 inputs and at least 200 search rows, rank the inputs by a two-way table of octiles against the
target, take the leading 2 to 4, build the same lists on them alone, charge 2*log(comb(p, k)) in the extended
BIC, and keep the result only when it beats the full-input proposal and is of full rank. Constants as proposed.
"exact_form" stays on by default with it only if all hold; otherwise it is left out.

(a) SRBench's laws with 3 added junk columns, noise 0 and 10%, 3 seeds: more exact formulas, 95% interval over laws
    above 0, and at most 1% of splits lose one.
(b) The new laws and SRBench's laws without added columns, noise 0 and 10%, 3 seeds: at most 0.5% of splits lose an
    exact formula, and no more laws lose than gain 0.005 of test R2.
(c) PMLB tables with 5 to 12 inputs, 5 splits: no more tables lose than gain 0.005 of held-out R2 (raw), none loses
    over 0.02.
(d) Pure noise and laws beside unrelated columns, 5 to 12 inputs: false discovery rate at most the nominal 10%.
(e) Median fit time at most 1.15 times.
(f) Identical output below 5 or above 12 inputs, or under 200 search rows.

The new laws with junk columns are where the idea was developed: reported, not judged.
