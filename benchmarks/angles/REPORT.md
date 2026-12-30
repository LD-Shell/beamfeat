# Laws with an angle: `sin`, `cos` and `angle_columns`

A targeted study of the options 0.8.2 adds, both off by default: the `sin`
and `cos` operators, which apply to every expression when listed in
`unary_ops`, and `angle_columns`, which applies them to the input columns it
names and to nothing else. 0.8.2's default fits as 0.8.0's does and gives
the same records here, 100 of 100. The full tables are in `TABLES.md`; how
they were made is in `PROVENANCE.md`.

## The laws

The 19 laws of the AI Feynman database whose formula uses sin, cos, arcsin
or tanh, at its sampling ranges: 500 rows, 0.1% noise, five draws each, at
the Feynman panel's settings (`max_depth=3, beam_width=40`). `angle_columns`
names each law's input angles, and none where the angle is a product of
inputs (`ω t`, `k d`) or the law's output. Solved means a held-out R² above
0.999; the exact form, that the printed terms match the law's one to one.

| | default (0.8.0, 0.8.2) | `sin`, `cos` in `unary_ops` | `angle_columns` |
| :-- | --: | --: | --: |
| 12 laws that `sin` and `cos` can build: exact law printed | 0 of 60 | 27 of 60 | 27 of 60 |
| the same 60 fits: solved | 0 of 60 | 30 of 60 | 29 of 60 |
| 7 laws they cannot build (arcsin, tanh, or a sine or cosine of a combination of inputs): solved | 5 of 35 | 5 of 35 | 5 of 35 |
| `sin` or `cos` of anything but a named column, occurrences over 95 fits | — | 280 | 0 |

Five laws were printed exactly in every draw, as one term, by either
setting: `r F sin θ` (I.18.12), `m r v sin θ` (I.18.14), `−μ B cos θ`
(II.15.4), `−p E cos θ` (II.15.5) and `β (1 + α cos θ)` (III.17.37), the
last as `x0 + cos(x2)*x0*x1`. The default printed 7 to 28 terms for them.
`p cos θ / (4π ε r²)` (II.6.11) was exact in 2 of 5 draws; in the other
three, on θ in [1, 3], `log(x2 - 0.5)` stood in for `cos(x2)`, at R² 0.993
to 0.996.

What neither setting reached:

- **An angle that is a product of inputs.** `2U (1 − cos k d)` (III.15.12)
  and `x1 (cos ωt + α cos² ωt)` (I.50.26) were not solved. `angle_columns`
  names input columns only; with `sin` and `cos` on every expression,
  `cos(x1 * x2)` appeared in fits of I.50.26, but not the law.
- **Terms of five or six factors**, deeper than `max_depth=3`:
  `3 p cos θ sin θ / (4π ε r³)` (II.6.15b) and `n0 (1 + p E cos θ / (k T))`
  (II.11.17), at R² 0.95 to 0.997.
- **Laws of two or three terms with an angle in one**, `q (Ef + B v sin θ)`
  (I.12.11) and `I1 + I2 + 2 sqrt(I1 I2) cos δ` (I.37.4): solved in 2 and
  0 of 5 draws with `angle_columns`, never in exact form.

The one solve `angle_columns` lost against `sin` and `cos` everywhere is a
draw of I.37.4 (R² 0.9992 against 0.9961). Its terms there take the cosine
of the angle only, as with `angle_columns`, in other combinations: with a
sine and cosine of every expression among the candidates, the search kept a
different set of them.

## With 0.11.0's default

0.11.0's default also fits whole equations from fixed lists of terms, and on
up to three relevant inputs the lists include the sine and cosine of each, or
of the named angles only, then on four inputs as well
(`exact_form`, `../exact_form/`). Its default prints the exact law in 29 of
the 60 fits: the five laws above in every draw and `p cos θ / (4π ε r²)` in
4 of 5. With the angles named it prints 30, one draw of `q (Ef + B v sin θ)`
more, whose five inputs are beyond the lists. It solves 34 fits, 36 with the
angles named, the two more being draws of that law. `I1 + I2 + 2 sqrt(I1 I2) cos δ` is now solved in
4 of 5 draws, by seven terms that are not the law's. In two of its draws the
whole equation takes the cosine of an amplitude, which is not an angle: the
lists try every input, where `angle_columns` tells the search which to use.
With `exact_form=False` it solves and prints exactly as many laws as above.

## Real data

California housing's latitude and longitude are angles. Converted to
radians and named, they changed no fit on any of the release comparison's
five splits: no `sin` or `cos` was printed, and every equation was the one
fitted without them named. Over the state's span of about ten degrees, the
sine and cosine of either are close to linear in it.

Listing `sin` and `cos` in `unary_ops` instead applies them to every column
of every dataset. `benchmarks/release_comparison/` measures that setting on
all of its data (`REPORT.md` there, the options): on real data it printed
them around columns that are not angles in radians, such as longitude in
degrees, and lowered held-out score. `angle_columns` does not reach a column
it does not name, so with nothing named its fits are the default's.
