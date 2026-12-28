# How much missing input can recognition tolerate?

MagicBrain study 11 · 2026-12-23 · basis
`c24256bc270bfab9e7ca90517ba242bf6261d41cad2d076e76aa7597248188d0`.

This stress test revisits the previously inspected [stage 2 panel](../sensor-dropout/README.md).
It is a paired sensitivity analysis, with no new test set. We know the
single-loss result (+109 correct and +144 unfamiliar accepts for filling).
Each of the 7,977 rows contributes repeated measurements.

## Frozen design

* Use A. Vergara (2012), [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W),
  UCI 224. Check the original archive, code, recall kernel and calibration
  against the archived study. Keep the calibration file with SHA-256
  `b0723b8b083c4ee6e9914243a44c3bd271fddcf238733c836f8033afda907eda`.
  Fit on known classes of batch 1. Only batches 2–6 informed the original
  cutoffs. Evaluate 7–10 in order. Never retune thresholds, change
  templates, inject noise or fit on test rows. Preserve class 1 as unknown.
* At each row shuffle the 16 sensor indices once with NumPy PCG64 seeded
  2026122311 at the start of the panel. Use each sensor once as the start
  of a cyclic walk in that row's permutation. Mask the first 1, 2, 4, 8,
  12 or 15 whole sensors in each walk, eight bits per sensor. Every sensor
  is hidden exactly k times among the 16 rotations at depth k. This samples
  nested, equally balanced subsets, without claiming exhaustive coverage
  of intermediate combinations. Require all one-sensor raw predictions
  to equal the archived table. Complete loss is outside scope because
  direct matching needs visible evidence.
* Use the stage 2 implementation for encoding, annealed recall, direct
  matching, filling hidden blocks and whole-pattern recall. Apply each
  method's cutoff for the **first** hidden sensor unchanged throughout
  that walk. Also evaluate sensitivity to the fixed intact cutoffs
  (734 for direct and fill, 1001 for full recall). Full recall therefore
  declines everything by design. Record all convergence failures.
* Count correct, wrong and declined known labels, false accepts and
  declines of unknowns by depth and batch. Report the fraction of all
  attempts declined and the fraction of unfamiliar attempts accepted,
  plus paired gains and losses of correct identifications. Compare
  each depth with the single-loss panel on the same walks. Report
  which first-sensor groups exceed 5% unfamiliar accepts. Prefer filling
  at a depth only if it improves total correct, increases neither kind
  of error and meets the 5% limit in every group. Report reversals in
  later batches. No independence claims across rotations or repeated
  measurements. Keep only scores, decisions' provenance and aggregate
  counts in Git. Do not redistribute the raw source.
