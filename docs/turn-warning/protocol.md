# Can wingbeat rhythm or recent speed change anticipate a turn?

Stage 3, MagicBrain, basis
`7ef1ddc6bf4c9b03ec919afa3fbf631fdf0b4ee62adfd93fa50037edb5b9a457`.
Stage 1 and 2 motivate a direct search control and counting false alerts.
The range errors measured by ANU on UWB do not estimate flight velocity
noise. Treat the noise levels below as design choices.

## Two distinct questions

Use the portal's synthetic owl ascent, a vertical change of course. Pin
StudyNinja-Eco `eea29349682a893df436af327e79282683a1b8bf`,
`apps/magic-science/static/perception.js` SHA-256
`966b91faffd60d8d202b89f04a8412b88f56b8c572a7b9223c82b7a9ba6c0cbe`.
Call the scene functions directly. Use delays of 600 or 900 ms as in
the ANU experiment. Compare the bird ascending and continuing straight.
The hidden command starts changing the velocity at 60 ms plus delay.
Only the evaluator knows the onset. Use the same reference times for
straight flight. Report every window separately.

* At -140 and -40 ms relative to onset, can we anticipate the command?
  The engine has no pre-command cue. Identical prefixes must give identical
  decisions on the two paths. A difference invalidates the experiment.
* At +60 and +160 ms, does a partial turn warn of a **future** upward
  velocity crossing? This measures early detection during a manoeuvre.
  For all four times assign the label from clean vertical velocity reaching
  0.60 m/s in the next 450 ms at 1 ms resolution. Fail if already reached
  at observation time, or if either branch has the wrong outcome.

## Episodes and information boundary

Use NumPy PCG64 seeded by [20261222, 3, series]. Each series has 128
independent draws. Alternate the two delays within each series. Draw an
independent wing clock offset uniform over [0, 30) seconds and one integer
timing jitter uniform on [-15, 15] ms per draw, shared across its windows.
Record the wing rhythm over the trailing 500 ms (bird phase difference
divided by pi, in Hz) and the change in measured vertical velocity over
the trailing 200 ms. Give every observed velocity sample independent
zero-mean Gaussian noise with standard deviation 0.10 m/s. Reuse the
same sample at a shared timestamp. Never feed the clock, delay, command,
window ID, clean velocity or target to the model.

Use series 1–4 to train on one fair random path per draw, all four windows.
Use series 5–8 for calibration, 9–16 for testing. For calibration and
testing keep both paths paired with identical measurement noise, delay,
timing and phase. In series 13–16 raise the noise to 0.15 m/s as a
stress test. A draw, including all branches and windows, is one cluster.
Do not infer independent sample counts from the number of predictions.

## Freeze before testing

Encode each feature separately at its 32 empirical training quantiles
j/33, j=1..32. Store each comparison (>=) and its complement. Imprint
the two encoded class medians (straight, crossing) in the same 128-unit
annealed PatternMemory as stage 2. Keep the full cue, rhythm hidden,
and velocity change hidden as paired trials. Use neutral 0.5 for missing
bits on recall. Score direct matching by overlap with the crossing
template minus overlap with the straight template on visible bits.
All visible norms are equal. Score the full recalled pattern the same
way on all bits. Record convergence and include every decision.

Per method, choose the integer cutoff from -64 through 65 maximising
hits with at most 5% false warnings on straight flight, pooled across
the four intact calibration windows. Warn at or above the cutoff.
Prefer the highest cutoff in a tie. Freeze templates, encoding, cutoffs,
implementation and calibration evidence in Git before test. Reuse each
cutoff for all masks, windows and noise levels. Include a no-warning
baseline with half the paired labels wrong and no false alarms.

Report errors, false warnings per straight path, misses per ascent,
paired changes of decision and error, by mask, time and noise. Compare
with direct matching as the primary control. Call a feature useful in a
window only if hiding it increases direct errors in both noise strata.
Report any trade-off in false warnings. Require lower errors than the
direct method in both strata and no more false warnings to prefer memory.
Do not recommend a warning rule above 5% false warnings in either stratum
for that window. Supply timing intervals for a clock-offset follow-up.
This experiment cannot establish a biological precursor or validate an
operational warning system.

## Instrument check before running calibration

A two-template overlap margin saturates once a feature exceeds both
class medians. Include a separate scalar reference so that rejection
of every alert cannot be taken as evidence that the measured speed
change lacks information. Quantise delta-v downward to integer mm/s.
Select the largest cutoff giving maximum hits at the same 5% limit on
the same pooled intact calibration windows, considering all observed
values and one above the maximum. Keep it unchanged for the intact
and rhythm-hidden cases. Without speed this reference always abstains.
The primary model comparison and decision rules above remain fixed.
