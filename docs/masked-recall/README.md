# Screening the original cue under missing features

**Keep direct matching for this workload.** Testing the original signal
before using the recalled label avoids the all-abstain result seen after
reconstruction. It gave exactly the same counts as direct matching at
every level. The prespecified requirement for an improvement failed.

[Protocol](protocol.md) frozen at `44177ba`, code at `6a91a22`, calibration
at `fd229f9`. Each of 30 fresh libraries provides 16 sources and five noisy
queries per source. Each query has four nested masks. We calibrated on ten
libraries and tested on the other twenty. At each level the test consists
of 800 familiar and 800 unfamiliar cases. Masks of the same query are paired.

| Hidden bits of 128 | Original cutoff | Correct familiar / 800 | False accepts / 800 | Declined / 1,600 |
|---:|---:|---:|---:|---:|
| 0 | 0.875 | 800 (100%) | 5 (0.625%) | 795 (49.69%) |
| 32 | 0.864 | 582 (72.75%) | 29 (3.625%) | 989 (61.81%) |
| 64 | 0.879 | 372 (46.50%) | 46 (5.750%) | 1,182 (73.88%) |
| 96 | 0.909 | 224 (28.00%) | 37 (4.625%) | 1,339 (83.69%) |

These counts apply to direct matching and to the memory label screened by
the original signal. Both use the best cosine similarity on the visible
subset. Neither made a wrong-label assignment on a familiar accepted query.
A cutoff on similarity **after** recall required 1.001 across all levels,
declining every query. Two test calls reached the iteration limit.
We retained their predictions according to the protocol.

At 64 missing features, 19 of 400 unfamiliar calibration queries passed
the original screen. On held-out libraries the corresponding rate was
46/800, above the 5% calibration limit. The threshold is not a guarantee.
Do not deploy it as a bound on unseen signals. Individual sensor failures
still require a separate experiment with the corresponding observation model.

## Reproduce

Use Python 3.12, NumPy 1.26.4 and pytest in a clean environment at the
recorded revision. A 1 in the exported mask denotes an observed bit.
Hidden bits are zero in the export, excluded from both vectors for direct
matching and assigned neutral bipolar evidence for recall. The raw
direct and memory scores are in thousandths, rounded down.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest tests/test_masked_recall.py tests/test_memory_rejection.py
out=$(mktemp -d)
python -m scripts.masked_recall --out "$out"
cmp "$out/calibration.json" docs/masked-recall/calibration.json
python -m scripts.masked_recall --out "$out" --frozen "$out/calibration.json"
for file in calibration.csv.gz test.json test.csv.gz; do
    cmp "$out/$file" "docs/masked-recall/$file"
done
```

The [calibration](calibration.json) and [test report](test.json) include
code and uncompressed CSV digests. The test also records the digest of
the frozen thresholds. A fresh run from the code archive reproduced
both reports and both compressed tables byte for byte.
