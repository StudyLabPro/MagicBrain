# When sensor-count thresholds stop working

**The 5% limit failed in 75 of 96 groups on new recordings.** In MagicBrain's
gated reconstruction arm the count-specific cutoffs accepted 1,003 of
11,424 unfamiliar attempts (8.78%). The single strict cutoff declined all
34,464 attempts. Direct matching also declined everything with either rule.
No policy met both the error criterion and a useful gain in identifications.

## What changed since [stage 11](../sensor-loss/README.md)?

This is a transfer experiment on a different electronic nose. We applied
the same ranking, missing-channel masks and recognition kernel to raw
data from Julius Wörner, Jonas Eimler and Miriam Pein-Hackelbusch,
[Long-Term Drift Behavior of Electronic Nose](https://doi.org/10.5281/zenodo.15681119),
CC BY 4.0. See the [measurement paper](https://doi.org/10.1038/s41597-025-05993-8).
The 700 cycles in the archive span 39 numbered days. There is no day 14
folder. Each cycle supplies a single observation of the first 16 sensors.
The eight features per channel summarise exposure and recovery relative
to its own baseline. We simulated missing readings by masking blocks.

The [protocol](protocol.md) was recorded at `adc901a`. The first joint
calibration stopped on nonconvergence at the original kernel's iteration
limit (`1c489f8`). Before fitting any cutoffs or scoring the held-out data,
we specified the [amendment](protocol.md)
at `26a8ecb`. Direct matching uses only observed channels. Gated filling
always declines when recall fails. We retained the original convergence
test. **Unconditional reconstruction failed its prerequisite.**

- Training used days 1–10, 180 cycles. The 120 known recordings formed
  four distinct prototypes of diacetyl and phenylethanol at two
  concentrations each. Ethanol supplied no template.
- Days 11–20 supplied 161 calibration cycles, including 53 ethanol
  recordings. The [cutoffs](calibration.json) were frozen at `846bef0`,
  before opening the test split for scoring.
- Days 21–40 supplied 359 new observations (22 August 2024 to 5 February
  2025), including 119 ethanol cycles. Ethanol was already represented in
  calibration. This measures repeat exposure to a held-out class, without
  establishing generalisation to a novel chemical.
- Each observation produces 16 balanced masks at each of six loss depths.
  A group is a loss depth and the first sensor hidden. All attempts from
  a given recording are dependent. At a fixed depth the unknown denominator
  is 119 × 16 = 1,904. A group breaks the limit at six or more false
  accepts out of 119. No observations were removed.

## The price of accepting an answer

Every row uses the same 23,040 known and 11,424 unfamiliar attempts.
For a known observation the label must include the right concentration.
A refusal on an unfamiliar attempt is counted as an abstention.

| Method and cutoff | Correct known | Wrong known | False accepts | Declined, all | Groups above 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct, all three policies | 0 | 0 | 0 | 34,464 | 0 |
| Gated fill, global strict | 0 | 0 | 0 | 34,464 | 0 |
| Gated fill, count-specific | 592 | 1,168 | 1,003 | 31,701 | 75 |
| Gated fill, pooled diagnostic | 649 | 1,406 | 1,141 | 31,268 | 85 |

The global and count-specific cutoffs were subject to the same cap in
each calibration group. In that split, the count-specific filling policy
crossed the cap in zero groups and made 56 false accepts in 5,088
unfamiliar attempts (1.10%). Requiring the limit only on pooled calibration
attempts already left 12 groups above 5%. All direct cutoffs and the
strict global filling cutoff selected 1001, beyond the maximum score of
1000. The tie rule therefore made these comparisons very conservative.

### Gated filling with a separate cutoff per visible count

| Hidden of 16 | Cutoff | Correct | Wrong known | False / 1,904 | Declined / 5,744 | Groups above 5% / 16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 531 | 152 | 269 | 242 | 5,081 | 16 |
| 2 | 562 | 145 | 258 | 245 | 5,096 | 16 |
| 4 | 531 | 132 | 255 | 226 | 5,131 | 16 |
| 8 | 546 | 98 | 220 | 194 | 5,232 | 16 |
| 12 | 703 | 65 | 166 | 96 | 5,417 | 11 |
| 15 | 1001 | 0 | 0 | 0 | 5,744 | 0 |

Of 31,701 declines, 31,267 followed a failed convergence check. The
other 434 came from the score cutoff. Refusals therefore dominate the
result. Greater loss cannot be taken as evidence of better recognition.
On days 21–30 there were 544 correct known identifications and 364
false accepts out of 5,760 unfamiliar attempts. On days 31–40, with the
same cutoffs, there were 48 correct identifications and 639 false accepts
out of 5,664. The analysis does not separate instrumental drift, feature
sensitivity or the convergence of memory dynamics.

A next test should compare the existing recall budget with a longer one
on training and calibration data first. Track convergence, useful
coverage, wrong labels, false accepts and computational cost together.
Keep a separate future series for confirmation. The present test cannot
substitute for such a series.

## Reproduce from the published data

Use Python 3.12 and NumPy 1.26.4. The runner verifies the exact archive,
kernel and code. The [trial table](test.csv.gz) stores scores and mask
identifiers. A failed fill is marked by label 0 and score −1. The
[report](test.json) stores separate counts for each group, depth and
time period. The CSV digest refers to decompressed bytes. Original
recordings are not included.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
ref=docs/sensor-cutoffs
curl -fL 'https://zenodo.org/api/records/15681119/files/Dataset.zip/content' -o "$out/Dataset.zip"
python -m scripts.sensor_cutoffs "$out/Dataset.zip" --out "$out" --workers 4
cmp "$out/calibration.json" "$ref/calibration.json"
python -m scripts.sensor_cutoffs "$out/Dataset.zip" --out "$out" --workers 4 --frozen "$out/calibration.json"
cmp "$out/test.json" "$ref/test.json"
for part in calibration test; do
  gzip -dc "$out/$part.csv.gz" > "$out/check.csv"
  gzip -dc "$ref/$part.csv.gz" | cmp - "$out/check.csv"
done
python -m pytest tests/test_sensor_cutoffs.py tests/test_sensor_loss.py tests/test_sensor_dropout.py
```
