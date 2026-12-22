"""Recount the published rows without the model, NumPy or the input archive."""

import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(folder):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    raw = (folder / "calibration.json").read_bytes()
    frozen = json.loads(raw)
    calibration_hash = hashlib.sha256(raw).hexdigest()
    for name in ("calibration", "test"):
        path = folder / (name + ".json")
        report = json.loads(path.read_bytes())
        data = gzip.decompress((folder / (name + ".csv.gz")).read_bytes())
        assert hashlib.sha256(data).hexdigest() == report["rows_sha256"]
        if name == "test":
            assert report["thresholds"] == frozen["thresholds"]
            assert report["calibration_sha256"] == calibration_hash
        seen = set()
        totals = defaultdict(Counter)
        gains = Counter()
        missed = 0
        for r in csv.DictReader(io.StringIO(data.decode())):
            sample = int(r["batch"]), int(r["row"])
            truth = int(r["class"])
            s = int(r["sensor"])
            key = sample, s
            assert key not in seen
            seen.add(key)
            assert sample[0] in report["batches"]
            assert bytes.fromhex(r["observed_mask"]) == bytes(
                0 if i == s else 255 for i in range(1, 17)
            )
            assert len(bytes.fromhex(r["inferred_block"])) == int(s != 0)
            missed += int(r["converged"]) == 0
            outcomes = []
            for method in ("direct", "filled", "recall"):
                threshold = report["thresholds"][str(s)][method]
                if int(r[method + "_score"]) < threshold:
                    event = "abstain_unknown" if truth == 1 else "abstain_known"
                elif truth == 1:
                    event = "false"
                elif truth == int(r[method + "_label"]):
                    event = "correct"
                else:
                    event = "wrong"
                outcomes.append(event)
                for group in [s, -1, -sample[0]] if s else [0]:
                    totals[group, method][event] += 1
            if s == 0:
                assert outcomes[0] == outcomes[1]
            elif (outcomes[0] == "correct") != (outcomes[1] == "correct"):
                gains["lost" if outcomes[0] == "correct" else "gained"] += 1
        assert missed == report["nonconverged"] and len(seen) == report["trials"]
        assert len(seen) == 17 * len({sample for sample, s in seen})
        for (group, m), counts in totals.items():
            if group == -1:
                ref = report["pooled_dropouts"]
                for k in ("gained", "lost"):
                    assert gains[k] == ref[k]
            elif group < 0:
                ref = report["dropouts_by_batch"][str(-group)]
            else:
                ref = report["by_sensor"][str(group)]
            assert counts == Counter(ref[m])
            if name == "calibration" and group >= 0:
                assert 19 * counts["false"] <= counts["abstain_unknown"]
        print(name, len(seen), dict(gains))


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[1] / "docs" / "sensor-dropout")
