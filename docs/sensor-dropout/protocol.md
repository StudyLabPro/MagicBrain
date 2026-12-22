# One missing sensor under temporal drift

Roadmap stage 2, MagicBrain, basis
`3047787ec696d15fe16bcd11180bed47d648ae9f159fddb4256b1dfe75c0d5ce`.

Use A. Vergara (2012), [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W),
UCI Machine Learning Repository, dataset 224. Research only. Keep the
source archive outside Git. Preserve the published ordering of the ten
batches and contiguous groups of eight features per sensor. Check the
archive checksum and field indices. Do not impute missing labels.

1. Predeclare class 1 as unfamiliar. Fit location and scale (mean,
   population standard deviation, unit divisor if constant) on batch 1
   classes 2–6 only. Never fit on an unfamiliar or later observation.
   Store one pattern per known class in label order. For its mean
   standardised vector, turn on the four largest components within each
   sensor, breaking ties by feature order. Apply the same encoding to
   individual test vectors. This local encoding prevents values at the
   withheld sensor from changing observed bits.
2. Evaluate each later observation intact and with sensors 1 to 16
   individually masked. Give each method the same 120 observed bits on
   dropout trials. Use the annealed PatternMemory from the previous study,
   with missing inputs set to 0.5. Record convergence and keep all trials.
3. Compare direct cosine on observed data to cosine after filling only the
   missing block from recall. Separately report full-pattern recall. Keep
   an explicit observed mask, the inferred block and per-method scores.
   Compute exact rankings with first-label tie breaks. Floor similarities
   to thousandths. A score at least the cutoff means acceptance.
4. Per method and sensor, choose the cutoff maximising correct known
   responses at no more than 5% false accepts on unfamiliar cases in
   batches 2–6 pooled. Prefer stricter thresholds, allowing 1001 for
   abstain-all. Freeze the calibration and source digests before running
   batches 7–10. Do not retune on test data.
5. Report correct known, wrong known, false unfamiliar, and both kinds of
   abstentions, overall and by sensor and test batch. Prefer filling only
   if the aggregate number correct on the 16 masks improves, both error
   counts do not increase, and no sensor exceeds the 5% unfamiliar limit.
   Report paired corrections and losses on the same rows. The intact
   control must give identical direct and filled decisions. Multiple
   masks of a row are dependent. This is a descriptive comparison on an
   archived dataset, not an operational sensor recommendation.
