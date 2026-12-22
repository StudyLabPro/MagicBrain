# Is there an early warning of the owl's ascent?

**No advance signal before motion in this scene.** The flight engine
holds the bird's rhythm and velocity history identical on paired paths
until the command takes effect. All three rules made exactly 1,024
errors on 2,048 paths at both pre-motion windows. Neither the rhythms
nor the predictions establish what happens in a real bird.

The [protocol](protocol.md) was committed in `725a2c6` and the scalar
control in `2f099ec` before implementation `3cab6f5`. We fitted on
series 1–4, froze [calibration](calibration.json) on series 5–8 in
`b83b216` and evaluated [series 9–16](test.json) without retuning.
The experiment uses the same portal engine and two delays as ANU.
Observations are synthetic. Each of the 1,024 paired draws has two
branches, four overlapping observations per branch and three input masks.

## First test with frozen cutoffs

**Neither direct matching nor PatternMemory passed the usefulness test.**
Both abstained throughout, including with intact observations. Even the
highest attained direct score had 347 false warnings on 2,048 calibration
negatives. For recall it was 743. The 5% budget permitted 102 false
warnings. Both methods therefore selected 65, above every possible margin.
Each had 1,024 misses, no true warnings and no false warnings per window
for every mask. No hidden feature increased errors under the primary rule.
All 24,576 recall decisions used converged results.

**Only the separate speed reference detected a turn already in progress.**
The cutoff was a 0.227 m/s change over 200 ms (785 true, 102 false on
intact calibration windows). The event is reaching 0.60 m/s upward within
450 ms. Each test row below has 1,024 ascents and 1,024 straight paths.

| Sample relative to onset, ms (±15) | Lead to crossing, ms | Errors | True warnings | False warnings | Misses |
|---:|---:|---:|---:|---:|---:|
| −140 | 386–416 | 1,024 | 113 | 113 | 911 |
| −40 | 286–316 | 1,024 | 109 | 109 | 915 |
| +60 | 186–216 | 690 | 445 | 111 | 579 |
| +160 | 86–116 | 149 | 965 | 90 | 59 |

Dropping rhythm leaves the speed reference unchanged by construction.
Without speed the reference makes no warning, giving 1,024 errors per
window. At +160 ms the reduction to 149 errors comes with 90 false
warnings out of 1,024 straight paths (8.79%). At nominal noise the
false rate is 26/512 (5.08%) and under stress 64/512 (12.50%). Both
exceed the limit. There is no basis for deploying any of the three rules.

The observed clock intervals to check are +45 to +75 ms and +145 to
+175 ms relative to 60 ms plus the command delay. An offset sweeping
the interval −55 to −25 ms through zero can also expose a spurious
pre-motion warning. A follow-up should vary clock offsets independently
and compare new trajectories with measured wingbeat and motion histories
where a genuine precursor is possible.

## Replay

Use Python 3.12, NumPy 1.26.4 and Node v26.14.0. Point `ECO` to a local
StudyNinja-Eco checkout containing the commit in the protocol. Run from
the MagicBrain root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
git -C "$ECO" show eea29349682a893df436af327e79282683a1b8bf:apps/magic-science/static/perception.js > "$out/perception.js"
python -m scripts.turn_warning "$out/perception.js" --out "$out"
cmp "$out/calibration.json" docs/turn-warning/calibration.json
python -m scripts.turn_warning "$out/perception.js" --out "$out" --frozen docs/turn-warning/calibration.json
cmp "$out/test.json" docs/turn-warning/test.json
for phase in calibration test; do
  gzip -dc "$out/$phase.csv.gz" | cmp - <(gzip -dc "docs/turn-warning/$phase.csv.gz")
done
python -m pytest tests/test_turn_warning.py
```

The compressed [calibration rows](calibration.csv.gz) and
[test rows](test.csv.gz) retain both measurements before masking for
audit, then the mask, signed scores and convergence flag. Compare each
score to its method's cutoff with >=. A zero lead marks the straight
branch. For the scalar rule the no-speed score column is a zero
placeholder and the rule always abstains. In each report `fixed` and
`lost` count corrected and newly wrong decisions versus intact input.
