# With one sensor left, almost every unknown looks familiar

Direct matching falsely accepted 21,398 of 21,440 unfamiliar attempts
(99.80%) when 15 of 16 sensors were hidden. It declined just 0.95% of
all attempts. Filling the missing blocks cut the unfamiliar acceptance
rate to 46.61% but also lost 10,753 correct labels in net terms. Neither
result supports operation with a single sensor.

## Why the single-failure result needs limits

In the [previous study](../sensor-dropout/README.md) both methods stayed
under the 5% unfamiliar-accept limit for each of the 16 possible single
failures. The same cutoffs failed as missing measurements accumulated.
With two hidden sensors, filling passed the aggregate 5% check (4.03%)
while three of the 16 starting-sensor groups already exceeded it. With
four hidden, filling exceeded it in **every** group. For direct matching
all groups exceeded it at eight hidden, the next depth tested after four.
The design does not locate the first crossing between sampled depths.

| Hidden / 16 | Method | Correct known | Wrong known | False accepts | False rate | Declined, all | Groups above 5% |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Direct | 11,226 | 8,645 | 3 | 0.01% | 84.43% | 0 |
| 1 | Fill | 11,335 | 10,501 | 147 | 0.69% | 82.78% | 0 |
| 2 | Direct | 9,147 | 6,330 | 13 | 0.06% | 87.86% | 0 |
| 2 | Fill | 13,866 | 14,951 | 863 | 4.03% | 76.75% | 3 |
| 4 | Direct | 10,632 | 8,772 | 291 | 1.36% | 84.57% | 0 |
| 4 | Fill | 16,803 | 21,248 | 3,607 | 16.82% | 67.36% | 16 |
| 8 | Direct | 15,085 | 17,232 | 2,151 | 10.03% | 72.99% | 16 |
| 8 | Fill | 19,178 | 29,246 | 6,428 | 29.98% | 57.02% | 16 |
| 12 | Direct | 21,705 | 36,498 | 8,241 | 38.44% | 47.94% | 16 |
| 12 | Fill | 18,690 | 34,325 | 8,494 | 39.62% | 51.81% | 16 |
| 15 | Direct | 25,211 | 79,809 | 21,398 | 99.80% | 0.95% | 16 |
| 15 | Fill | 14,458 | 39,438 | 9,993 | 46.61% | 49.94% | 16 |

Each depth contains 106,192 attempts on known labels and 21,440 on
unfamiliar class 1. The false rate uses only the latter. The decline
rate uses all 127,632 attempts. Direct matching compares only observed
blocks. Fill replaces only the missing blocks. Whole-pattern recall
declined all inputs by its frozen cutoff. No kernel calls failed to
converge.

At four hidden sensors filling recovered 8,027 correct labels and lost
1,856. This net gain of 6,171 came with 12,476 additional wrong known
labels and 3,316 additional false accepts. At twelve hidden it lost a
net 3,015 correct labels, with losses in each of the four batches.
Filling failed the prespecified comparison rule at all six depths.

## What was fixed

The [protocol](protocol.md) was recorded at `e0c6577`. Data by A. Vergara
(2012), [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W),
UCI 224. We reused 7,977 readings in batches 7–10. The cutoffs from
batches 2–6 stayed fixed for each first hidden sensor as further sensors
were removed. The alternative intact cutoff of 734 for both primary
methods produced the same sign for the difference in correct counts at
each depth. It moved the two-loss false rate for filling to 5.72%.
The apparent point at which a method crosses the limit thus depends on
threshold policy.

A single sensor leaves four active bits out of eight per template and
query. Possible direct cosine scores then step by 0.25. Three matched
active bits suffice to clear 0.733. This coarse scale helps explain why
a score can stay high even when much of the evidence has disappeared.

These 765,792 comparisons reuse the same rows across depths and masks.
The failures are simulated on real archival measurements. Only one
balanced rotation set was sampled per reading. Drift, class mix and the
choice of templates may all matter. There is no independent replication
on another site or time period here. A next test should calibrate by
visible sensor count on earlier batches, freeze at each time boundary,
and compare against these cutoffs on a fresh subsequent batch, keeping
unknown-class errors and declines separate.

## Reproduction

Use Python 3.12, NumPy 1.26.4 and the stage 2 archive. The [runner](../../scripts/sensor_loss.py)
checks hashes before fitting. It calls the same read-only scorer once per
distinct pair of mask and visible input (368,440 pairs), restoring all
row occurrences before computing counts. Every one-loss prediction,
inferred block, score and convergence flag matched the saved stage 2
table. The [tests](../../tests/test_sensor_loss.py) independently recount
each level from the CSV. The hexadecimal mask sets bit zero for hidden
sensor 1, bit fifteen for sensor 16. Score columns use thousandths.
[JSON results](report.json) include thresholds, per-batch summaries,
paired changes and the digest of the uncompressed [scores](scores.csv.gz).
Raw sensor readings are excluded.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
curl -fL 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip' -o "$out/uci.zip"
python -m scripts.sensor_loss "$out/uci.zip" --out "$out" --workers 4
cmp "$out/report.json" docs/sensor-loss/report.json
gzip -dc "$out/scores.csv.gz" > "$out/check.csv"
gzip -dc docs/sensor-loss/scores.csv.gz | cmp - "$out/check.csv"
python -m pytest tests/test_sensor_loss.py tests/test_sensor_dropout.py
```
