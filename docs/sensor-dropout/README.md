# Recover one failed sensor or use only visible readings?

**Keep direct matching as a baseline. Neither rule is ready for use in the
field.** Filling the gap recovered 1,360 correct identifications but lost
1,251 others. The net gain of 109 was accompanied by 1,856 additional
wrong labels on known cases and 144 additional false accepts of class 1.
The no-increase rule failed even though every individual sensor stayed
inside the 5% false-accept limit. Full-pattern recall calibrated to decline
all inputs.

[Design](protocol.md) fixed in `33efbc6`, implementation in `38b4f00`,
[frozen cutoffs](calibration.json) in `fe36ba5`. Data by A. Vergara (2012),
[Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W), UCI
Machine Learning Repository. We use these archived data for research only.
The 445 initial records were reserved for template fitting (known classes
only). We calibrated on 5,488 later readings and kept the last 7,977 for
testing. We simulated 16 single-sensor failures on each row and kept an
intact control. Each block of eight attributes represents one sensor.

| Test on 127,632 paired dropout trials | Direct | Fill missing only | Full recall |
| --- | ---: | ---: | ---: |
| Correct known / 106,192 | 11,226 | 11,335 | 0 |
| Wrong known | 8,645 | 10,501 | 0 |
| Declined known | 86,321 | 84,356 | 106,192 |
| False accepts / 21,440 unfamiliar | 3 | 147 | 0 |
| Declined unfamiliar | 21,437 | 21,293 | 21,440 |

The intact direct and filled decisions agree on all 7,977 records.
None of the 135,609 test calls reached the iteration limit without
convergence. The apparent gain was not consistent over time. On batch 7
filling helped by 329 correct identifications across masks. On batch 10
it lost 221. On batch 9 both methods had zero correct identifications of
known gases. The design does not isolate drift from class mix, encoding
or prototype choice. Compare recalibration on earlier batches with a
frozen rule at each future time boundary. Preserve a separate unknown
class and never use hidden features in preprocessing the visible ones.

[Machine-readable results](test.json) include all thresholds, counts by
sensor and batch and the digest of the uncompressed CSV. The two CSV.gz
files identify the source batch and row, observation mask (one for
measured), inferred binary block and scores. Zero in the sensor column
means all measurements were visible. No archive of readings is included.

## Reproduction

Use Python 3.12, NumPy 1.26.4 and a clean project checkout. The runner
checks the source ZIP and kernel digests. The separate audit uses only
Python's standard library and the two saved tables.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
curl -fL 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip' -o "$out/uci.zip"
python -m scripts.sensor_dropout "$out/uci.zip" --out "$out"
cmp "$out/calibration.json" docs/sensor-dropout/calibration.json
python -m scripts.sensor_dropout "$out/uci.zip" --out "$out" --frozen "$out/calibration.json"
for file in calibration.csv.gz test.json test.csv.gz; do
  cmp "$out/$file" "docs/sensor-dropout/$file"
done
python -m scripts.audit_sensor_dropout
python -m pytest tests/test_sensor_dropout.py
```
