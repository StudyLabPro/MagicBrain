# Follow-up after series 9–16

The first test (`74dc917`) found too many false warnings under increased
noise at +160 ms. Does updating only the threshold from previous series
help? Keep the [original protocol](protocol.md), scene, templates and
measurements unchanged. Use **new** high-noise series 17–24 (0.15 m/s,
128 paired draws apiece) for a chronological comparison.

Before producing any observation from series s, freeze two sets of cutoffs.

1. Keep the original cutoffs from series 5–8.
2. Reapply the same pooled calibration rule to all intact windows of
   s−4 through s−1, initially series 13–16. Never use a current or future
   observation. Advance by one whole series after scoring both branches.
   Keep cutoffs identical across masks and windows within a series.

Primary comparison at +160 ms, previously selected from series 9–16.
Report all other windows, all masks and all three methods. Count true
warnings, false warnings, misses and errors on the same underlying
observations. Keep the 5% false-warning limit on straight flight. Report
the trade-off even if only one rule meets the limit. Require fewer errors
and no more false warnings to claim uniform improvement. This is a test
under sustained high noise, not a test of a second change of noise level.
