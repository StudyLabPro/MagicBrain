import numpy as np
import pytest

from scripts import turn_warning as study


def test_held_out_series_and_unknown_engine_rejected():
    with pytest.raises(ValueError, match="Wrong flight engine"):
        study.observe(b"", study.TRAIN)
    rows = [study.Observation(s, 0, 600, -40, 0, 0, 2, 0) for s in study.TEST]
    with pytest.raises(ValueError, match="Training"):
        study.fit(rows)
    with pytest.raises(ValueError, match="Calibration"):
        study.summarise(rows, np.zeros((len(rows), 3, 4)))


def test_erased_input_and_future_annotations_do_not_affect_results():
    rows = [
        study.Observation(s, 0, 600, 160, 0, y * 100, 2 + y, y)
        for s in study.TRAIN
        for y in (0, 1)
    ]
    fitted = study.fit(rows)
    grid = fitted[0]
    cue = study.encode([[2, 0], [3, 1]], grid)
    assert (cue.reshape(2, 2, 64).sum(axis=2) == 32).all()
    r = rows[0]
    estimates = study.predict(
        [
            r,
            r._replace(
                lead_ms=80, series=12, delay_ms=900, offset_ms=-40, jitter_ms=13
            ),
            r._replace(rhythm_hz=4),
            r._replace(delta_vy=3),
        ],
        *fitted,
    )
    assert np.array_equal(estimates[0], estimates[1])
    for i in (1, 2):
        assert np.array_equal(estimates[0, i], estimates[i + 1, i])
        assert estimates[0, 0, 0] != estimates[i + 1, 0, 0]
    assert estimates[3, 0, 2] == estimates[3, 1, 2] == 3000


def test_budget_tie_break_and_abstention():
    y = np.array([False] * 20 + [True] * 2)
    scores = np.array([0] * 19 + [9, 7, 8])
    assert study.tune(y, scores) == 7
    assert study.tune(y, scores * 100, scalar=True) == 700
    assert study.tune(y, scores * 0) == 65
    assert study.tune(y, scores * 0, scalar=True) == 1


def test_held_out_lag_and_counterfactual_controls():
    rows = [
        study.Observation(s, 0, 600, t, 0, y * (250 - t), 2.3, y if t > 0 else 0)
        for s in study.TEST
        for y in (0, 1)
        for t in study.TIMES
    ]
    pred = np.ones((len(rows), 3, 4), dtype=int)
    for i, r in enumerate(rows):
        pred[i, 0, 0] = int(r.delta_vy)
    cuts = {"direct": 1, "recall": 2, "speed_mm_s": 1}
    result = study.summarise(rows, pred, cuts)
    stats = result["by_window_ms"]["160"]["all"]
    assert stats["direct"]["intact"]["errors"] == 0
    assert stats["direct"]["no_speed"]["lost"] == len(study.TEST)
    assert stats["speed_mm_s"]["no_speed"]["false"] == 0
    pred[4, 0, 1] += 1
    with pytest.raises(ValueError, match="causal control"):
        study.summarise(rows, pred, cuts)


def test_rolling_threshold_rejects_gaps_and_current_outcomes():
    from scripts.turn_recalibration import previous_cutoffs

    y = np.asarray([False, True])
    data = [(i, y, np.asarray([[0, 1, 7], [3, 2, 109]])) for i in range(13, 17)]
    assert previous_cutoffs(data, 17) == {"direct": 3, "recall": 2, "speed_mm_s": 109}
    for target in [16, 18]:
        with pytest.raises(ValueError, match="preceding"):
            previous_cutoffs(data, target)
    with pytest.raises(ValueError, match="preceding"):
        previous_cutoffs(data[1:], 17)
