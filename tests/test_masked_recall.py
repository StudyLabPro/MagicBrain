import json
from itertools import islice

import numpy as np
import pytest

from scripts import masked_recall as run


def test_erased_values_never_reach_matching_or_recall():
    rng = np.random.default_rng(20261222)
    patterns = run.sources(rng)[0][: run.STORED]
    mem = run.pattern_memory.PatternMemory(run.WIDTH, sparsity=0.5)
    mem.imprint_patterns_batch(patterns)
    a = patterns[0].copy()
    visible = np.arange(run.WIDTH) % 3 == 0
    baseline = run.evaluate(mem, patterns, a, visible)
    a[~visible] = np.nan
    assert run.evaluate(mem, patterns, a, visible) == baseline
    assert baseline[:2] == (0, 1000)


def test_normalise_each_observed_template_and_tie_break():
    refs = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [1, 0, 1, 1]])
    cue = np.array([1, 0, 1, 0])
    assert run.masked_match(refs, cue, np.array([1, 1, 0, 0], bool)) == (1, 1000)
    assert run.masked_match(refs, cue, np.zeros(4, bool)) == (0, 0)
    assert run.masked_match(refs[:1], cue, np.ones(4, bool)) == (0, 707)


def test_one_query_has_nested_masks_with_recorded_support():
    rows = list(islice(run.generate(0), 4))
    assert [r.missing for r in rows] == list(run.MISSING)
    for row in rows:
        mask = int(row.mask, 16)
        assert mask.bit_count() == 128 - row.missing
        assert int(row.observed, 16) == int(rows[0].observed, 16) & mask
    for a, b in zip(rows, rows[1:]):
        assert int(a.mask, 16) & int(b.mask, 16) == int(b.mask, 16)


def test_calibration_is_separate_and_thresholds_apply_to_selected_score():
    rows = [
        run.Row(
            lib, source, draw, 32, "", "", 0, 900 if source == 0 else 500, 0, 1000, 1
        )
        for lib in run.CALIBRATION
        for source in (0, 8)
        for draw in range(40)
    ]
    assert run.tune(rows, "direct") == run.tune(rows, "screened") == 900
    assert run.tune(rows, "post") == 1001
    assert run.score(rows, "screened", 900)["correct"] == 400
    assert run.score(rows, "post", 1001)["abstain_unknown"] == 400
    rows[0] = rows[0]._replace(library=10)
    with pytest.raises(ValueError, match="calibration"):
        run.tune(rows, "post")


def test_reject_mismatched_frozen_thresholds():
    sample = dict.fromkeys(run.METHODS, 1001)
    package = {
        "version": {"id": 1},
        "libraries": list(run.CALIBRATION),
        "thresholds": {str(n): sample for n in run.MISSING},
    }
    data = json.dumps(package).encode()
    assert run.frozen_thresholds(data, {"id": 1}) == package["thresholds"]
    with pytest.raises(ValueError):
        run.frozen_thresholds(data, {"id": 2})
    sample["screened"] = -1
    with pytest.raises(ValueError):
        run.frozen_thresholds(json.dumps(package).encode(), {"id": 1})
