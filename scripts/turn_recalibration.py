"""Compare frozen and rolling cutoffs on a second, entirely new flight sample."""

import argparse
import csv
import gzip
import io
import json
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

from scripts import turn_warning as study

CALIBRATION = "0fd9a080b8fc2e44263f85260d97c169346842c441137b341004a731b4bde1cc"
EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "turn-warning"


def previous_cutoffs(history, target):
    if [n for n, _, _ in history] != list(range(target - 4, target)):
        raise ValueError("Need exactly the preceding four series")
    labels = np.concatenate([y for _, y, _ in history])
    intact = np.concatenate([scores for _, _, scores in history])
    return {
        name: study.tune(labels, intact[:, i], scalar=name == "speed_mm_s")
        for i, name in enumerate(study.METHODS)
    }


def totals(labels, offsets, predictions):
    report = {}
    for t in study.TIMES:
        selected = offsets == t
        truth = labels[selected]
        scores = predictions[selected]
        report[t] = {}
        for j, method in enumerate(study.METHODS):
            report[t][method] = {}
            for i, mask in enumerate(study.MASKS):
                alerts = scores[:, i, j]
                hits = int(alerts[truth].sum())
                misses = int(truth.sum()) - hits
                false = int(alerts[~truth].sum())
                report[t][method][mask] = {
                    "hits": hits,
                    "false": false,
                    "misses": misses,
                    "errors": false + misses,
                }
    return report


def run(scene, out):
    source = scene.read_bytes()
    raw = (EVIDENCE / "calibration.json").read_bytes()
    frozen = json.loads(raw)
    if (
        study.digest(raw) != CALIBRATION
        or frozen["core"]
        != study.digest(Path(study.pattern_memory.__file__).read_bytes())
        or frozen["numpy"] != np.__version__
        or frozen["node"]
        != subprocess.check_output(["node", "--version"], text=True).strip()
        or any(
            study.digest(study.ADAPTER.with_name(p).read_bytes()) != sha
            for p, sha in frozen["code"].items()
        )
    ):
        raise ValueError("Calibration provenance mismatch")
    fitted = study.fit(study.observe(source, study.TRAIN))
    if (
        fitted[0].tolist() != frozen["quantiles"]
        or [study.bits(x) for x in fitted[1]] != frozen["templates"]
    ):
        raise ValueError("Model differs from original test")

    report = {
        "calibration_sha256": CALIBRATION,
        "fixed_cutoffs": frozen["cutoffs"],
        "rolling_cutoffs": {},
        "nonconverged": 0,
    }
    history = deque(maxlen=4)
    labels, offsets = [], []
    decisions = {"fixed": [], "rolling": []}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([*study.Observation._fields, "mask", *study.METHODS, "converged"])
    for s in range(13, 25):
        if s >= 17:
            cuts = {"fixed": frozen["cutoffs"], "rolling": previous_cutoffs(history, s)}
            report["rolling_cutoffs"][s] = cuts["rolling"]
        rows = study.observe(source, [s])
        y = np.array([r.lead_ms > 0 for r in rows])
        times = np.array([r.offset_ms for r in rows])
        scores = study.predict(rows, *fitted)
        if not (
            np.array_equal(scores[(times < 0) & y], scores[(times < 0) & ~y])
            and np.array_equal(scores[y, 2], scores[~y, 2])
        ):
            raise ValueError("Causal control failed")
        if s >= 17:
            labels.extend(y)
            offsets.extend(times)
            report["nonconverged"] += int((scores[:, :, -1] == 0).sum())
            for key, cut in cuts.items():
                alerts = scores[:, :, :-1] >= [cut[m] for m in study.METHODS]
                alerts[:, 2, 2] = False
                decisions[key].append(alerts)
            for row, scores_i in zip(rows, scores, strict=True):
                for mask, result in zip(study.MASKS, scores_i, strict=True):
                    writer.writerow([*row, mask, *result])
        history.append((s, y, scores[:, 0, :-1]))
    for key, alerts in decisions.items():
        report[key] = totals(
            np.asarray(labels), np.asarray(offsets), np.concatenate(alerts)
        )
    evidence = buf.getvalue().encode()
    report["rows_sha256"] = study.digest(evidence)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "recalibration.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(evidence, mtime=0))
    with (out / "recalibration.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.scene, args.out)
