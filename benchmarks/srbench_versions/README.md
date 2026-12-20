# Beamfeat 0.9.0 and 0.9.1 on SRBench 2025

> **Note for 0.10.0.** 0.9.1.dev0 was the development name of 0.10.0.
> The expanded grid's compact and minimal settings were presets removed
> before the release (`531ad82`); write them as `beam_width=25` and
> `node_penalty=0.0003, beam_penalty=0.005`.
> [`srbench_2021_gt/`](../srbench_2021_gt/README.md) runs 0.10.0 on
> SRBench 2021's ground-truth problems.

**The six-setting grid gave the same test predictions on all 125
paired splits.** Offering six additional settings reduced median
black-box size by 26% and increased total CPU time by 53% across
both tracks. The accuracy changes were mixed.

We compared the released 0.9.0 tag with 0.9.1.dev0 at d0a741a on
the local 2025 panel. Five new 75/25 splits per dataset used SRBench
seeds 11–15. These are familiar datasets and the results are exploratory.
We froze the [selection rules](PROTOCOL.md) before test scoring.
See the [reproduction instructions](REPRODUCE.md) for the wrapper,
versions, split checks and timing repeat.

## Results

Take the median of five splits per dataset, then the median across
datasets. The mean R² column averages the dataset medians. Nodes count
the whole unrounded wrapper equation. CPU seconds cover the final fit
alone or training-fold tuning plus the final fit. The two timing columns
take separate medians.

### Black box, 12 datasets

| Version and rule | Median R² | Mean R² | Nodes | Terms | Fit s | CV + fit s |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 default | 0.4989 | 0.5125 | 57 | 10 | 0.430 | 0.430 |
| 0.9.1 default | 0.4989 | 0.5125 | 57 | 10 | 0.416 | 0.416 |
| 0.9.0 shared 6 | 0.6707 | 0.6190 | 184.5 | 13 | 1.090 | 35.22 |
| 0.9.1 shared 6 | 0.6707 | 0.6190 | 184.5 | 13 | 1.081 | 36.91 |
| 0.9.1 shared 6, smaller | 0.6835 | 0.6233 | 133 | 12.5 | 0.934 | 37.11 |
| 0.9.1 expanded 12 | 0.6702 | 0.6244 | 137 | 12 | 0.784 | 56.42 |
| 0.9.1 expanded 12, smaller | 0.6696 | 0.6242 | 114 | 11.5 | 0.784 | 56.61 |
| 0.9.1 shallow 6 | 0.6370 | 0.6113 | 103.5 | 11.5 | 0.477 | 16.65 |

### First principles, 13 datasets

| Version and rule | Median R² | Mean R² | Nodes | Terms | Fit s | CV + fit s |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 default | 0.9754 | 0.8308 | 15 | 2 | 0.101 | 0.101 |
| 0.9.1 default | 0.9754 | 0.8308 | 15 | 2 | 0.101 | 0.101 |
| 0.9.0 shared 6 | 0.9754 | 0.8393 | 16 | 2 | 0.159 | 0.774 |
| 0.9.1 shared 6 | 0.9754 | 0.8393 | 16 | 2 | 0.139 | 1.031 |
| 0.9.1 shared 6, smaller | 0.9754 | 0.8378 | 18 | 2 | 0.132 | 1.075 |
| 0.9.1 expanded 12 | 0.9809 | 0.8147 | 18 | 2 | 0.167 | 3.253 |
| 0.9.1 expanded 12, smaller | 0.9809 | 0.8141 | 17 | 2 | 0.136 | 3.357 |
| 0.9.1 shallow 6 | 0.9859 | 0.8384 | 16 | 2 | 0.108 | 1.286 |

The shared grid varies depth, width and automatic category detection.
The expanded grid adds compact, minimal and fitted sine and cosine at
depths 2 and 3. The shallow grid keeps one depth-3 setting and five
depth-2 options. The smaller rule prefers the smallest mean full
equation within 0.005 training-fold R² of the best. Applied to the
shared grid it also gave identical predictions on both versions.
This is an external selection rule available to either version.

## Paired evidence

Compare 0.9.1 expanded 12 with 0.9.0 shared 6. A gain or loss must
exceed 0.005 R². The intervals resample whole datasets 10,000 times
within each track, keeping their five splits together.

| Track | Mean paired ΔR² | 95% interval | Median paired ΔR² | Gains / ties / losses | Unchanged predictions |
| :-- | --: | :-- | --: | --: | --: |
| Black box | +0.0047 | [−0.0161, +0.0274] | 0 | 17 / 33 / 10 | 25 / 60 |
| First principles | −0.0065 | [−0.0277, +0.0135] | 0 | 11 / 43 / 11 | 37 / 65 |

The median score on first principles rose while the mean paired change
fell. Eight splits across the two tracks lost more than 0.10. The
largest loss with the shared grid's smaller rule was 0.0186. Its
largest improvement was 0.0494. These comparisons support testing
the smaller rule on new data. They give little reason to replace
the default or to adopt all 12 settings for every problem.

- **Friedman c2, 1,000 rows.** The expanded sweep selected depth 3
  with fitted frequencies and retained a trigonometric term on all
  five splits. All improved. Median R² rose from 0.8285 to 0.9398.
  Excluding this dataset changes the black-box mean paired gain from
  +0.0047 to −0.0043.
- **Small black-box tables.** The three largest split losses came
  with minimal at depth 2, on visualizing environmental (−0.2085),
  cloud (−0.1976) and USCrime (−0.1310). Across the seven black-box
  splits selecting minimal, the mean change was −0.0951. Choosing
  a preset depends on the training folds, so this is a selected subset.
- **Planck.** One large regression moved the dataset median from
  0.9859 to 0.6864. On seed 21575 the fitted-frequency setting beat
  the shared winner in cross-validation, 0.8581 against 0.6631.
  Its 104-node equation scored 0.5573 on test. The 14-node shared
  winner scored 0.9958. On two other seeds the expanded grid improved.
- **Absorption.** The three splits selecting fitted frequencies all
  lost accuracy. The other two matched the baseline. This dataset
  has ten training rows per split.

## Extreme scores and verification

Both primary comparisons fell back to the training mean on one of
65,810 black-box and four of 1,045 first-principles test predictions.
These are counts across repeated splits. Both scored below zero on
one black-box split and six first-principles splits.

Bode seed 21575 has two test rows. The exponential in the selected
equation overflowed at the input −1000. Replacing that prediction
by 6.5017 when the target was 0.39 gave a test R² of −199.77 on
both versions. Including it, mean R² over all 65 individual splits
was −2.272 for shared 6 and −2.278 for expanded 12.

The untuned defaults differed only on Kepler seed 11284. With four
training rows the original screen retained a logarithm and the new
one selected no terms. The estimated permutation p-value for the
logarithm changed from 1/2001 to 86/2001. One of 24 permutations
meets or exceeds the observed absolute correlation. Counting numerical
ties is important here. Neither estimator claimed screening control
on this tiny sample. The [tests](test_sweep.py) replay both exceptions.

Reparsing an unrounded equation changed its size on 218 of 662
distinct refits. The corresponding black-box medians were 198.5 and
152.5 nodes. We retained the counts before text conversion. On the
three explicit laws in the [equation audit](equations.csv) both
primary methods matched the Kepler shape once in five splits.
Neither matched Bode or Hubble. This checks shape up to scale and
offset on a limited subset. It gives no overall exact recovery rate.

## Cost

We ran 4,800 distinct training-fold fits and 662 final refits.
The 0.9.0 shared grid used 9,111 CPU seconds across all 125 splits.
The 0.9.1 expanded grid used 13,931. The corresponding shared and
shallow grids in 0.9.1 used 9,261 and 3,658 seconds. These are costs
for each strategy on its own. Adding them would count reused fits twice.

In the first run the 570 common first-principles validation fits
took 67.54 and 109.49 CPU seconds. The versions reached these short
fits under different loads. In a [balanced repeat](repeat.csv) with
three workers each, the totals were 54.21 and 54.74 seconds. The
median paired ratio was 1.033. All predictions and sizes repeated.
Small timing differences in the main tables should be interpreted
cautiously.

The [track](summary.csv), [dataset](datasets.csv) and [split](splits.csv)
tables include the timing, memory and error measures. The
[archive](results.json.gz) contains every fold, choice, test equation
and prediction digest.
