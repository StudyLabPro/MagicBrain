# When should memory abstain? Paired results

**Keep direct nearest-template matching for this benchmark.** Associative
recall did not qualify for a partner pilot. The [protocol](protocol.md)
was committed at `0aa556e`, the runner at `b996f5b`, and the calibration
answers and thresholds at `7ab83cb` before the held-out run.

## Decision

We compared 9,600 paired queries in 30 libraries. Both approaches received
identical stored templates and corrupted inputs. The ten calibration
libraries fixed the thresholds. All results below use only the other
20 libraries, with 3,200 familiar and 3,200 unfamiliar queries.

| Method | Minimum overlap | Correct familiar | False unfamiliar | Declined out of 6,400 |
|---|---:|---:|---:|---:|
| Direct cosine | 56/64 | 3,200 (100%) | 16 (0.50%) | 3,184 (49.75%) |
| Annealed recall, primary | Decline all | 0 | 0 | 6,400 (100%) |
| k-WTA recall, exploratory | Decline all | 0 | 0 | 6,400 (100%) |

Direct matching accepted 16 of the 1,600 close unfamiliar queries and
none of the 1,600 independently generated unfamiliar queries. There were
no wrong labels on familiar queries. The accepted-error maps at similarity
at least 0.95 are empty for all methods. All 16 direct errors scored 0.875.

Every held-out library had the same gain of −100 percentage points for
primary recall over direct matching. Resampling whole libraries gave
a paired 95% interval of [−100, −100] percentage points. The degenerate
interval reflects identical observed differences across these libraries.
It cannot bound error on real signals.

## Why the memory declined every query

During calibration, even requiring perfect post-recall similarity accepted
1,244 of 1,600 unfamiliar queries in the primary model and 1,134 in the
exploratory model. Both exceeded the limit of 80. The only admissible
choice was to decline every query, represented by minimum overlap 65.
Direct matching accepted six unfamiliar calibration queries at overlap 56
while identifying all 1,600 familiar queries correctly.

Inspecting raw outputs explains the result. Before thresholding, both
models returned the correct label on **all 3,200 familiar test queries**.
They also reconstructed exact stored codes for 2,426 unfamiliar queries
in the primary model and 2,249 in the exploratory model. Similarity after
recall lost the distinction between a stored source and an unfamiliar
signal. One primary and nine exploratory test calls did not satisfy the
convergence criterion. Their returned predictions stayed in the analysis.

The noise generator preserves exactly 56 active positions of every
familiar source. The direct method reached its ceiling under this design.
The findings apply to these balanced synthetic codes, this noise model and
a single threshold on final similarity. A rejection rule using the
original signal would require a new study with fresh libraries.

## Records and cost

* Primary model [calibration](annealed/calibration.json) and
  [test report](annealed/test.json) with per-library counts,
  [calibration answers](annealed/calibration.csv.gz) and
  [test answers](annealed/test.csv.gz).
* Exploratory model [calibration](kwta/calibration.json) and
  [test report](kwta/test.json), [calibration answers](kwta/calibration.csv.gz)
  and [test answers](kwta/test.csv.gz).
* The two versions received identical inputs and produced identical
  direct predictions. CSV records include source and query bits encoded
  as hex (most significant bit first), the close source's parent or −1,
  predictions, overlaps, stopping status and decisions. Each JSON report
  hashes the uncompressed CSV. Library IDs 0–9 are calibration and 10–29
  are test. The test report binds the calibration JSON by SHA-256.

On Linux x86-64 with Python 3.12.14 and NumPy 1.26.4, the 6,400 held-out
calls took 11.275 CPU seconds for [annealed recall](annealed/test-resources.json)
and 0.806 for [k-WTA](kwta/test-resources.json). The corresponding direct
calls took 0.037 and 0.033 CPU seconds. These are single-run timings of
matching or recall including label selection. Imprinting is separate.
The trial wall clock includes generation and validation, excluding output
and bootstrap computation. Timing may vary with hardware and load.

## Reproduce from this checkout

Both Git objects must be available locally. The exploratory version is
from a separate research branch. A shallow checkout may lack it.
Use a fresh directory for each run. From the repository root run the
following with Bash.

```bash
set -eu
work=$(mktemp -d)
root=$PWD
python3.12 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install numpy==1.26.4 pytest
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest tests/test_memory_rejection.py tests/neurogenesis/test_pattern_memory.py
for model in annealed kwta; do
    revision=bff95f11b7b6047d8b4822e8984f8ab70f507f21
    if [ "$model" = kwta ]; then
        revision=a05e791efa32d8c34495c9a8c4a195e45eafd36d
    fi
    mkdir -p "$work/$model/scripts"
    git archive "$revision" -- magicbrain | tar -x -C "$work/$model"
    cp scripts/memory_rejection.py "$work/$model/scripts/"
    out="$work/results/$model"
    (cd "$work/$model" && "$py" -m scripts.memory_rejection --model "$model" --out "$out")
    cmp "$out/calibration.json" "$root/docs/memory-rejection/$model/calibration.json"
done
for model in annealed kwta; do
    out="$work/results/$model"
    (cd "$work/$model" && "$py" -m scripts.memory_rejection --model "$model" --out "$out" \
        --frozen "$out/calibration.json")
    cmp "$out/test.json" "$root/docs/memory-rejection/$model/test.json"
done
```

A clean rerun from the two archived source trees reproduced all four
JSON reports and all four compressed answer tables byte for byte.
Floating-point iteration paths can vary across BLAS implementations.
Review per-query differences before interpreting a mismatch.
