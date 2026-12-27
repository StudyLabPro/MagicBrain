# Can one cutoff per visible sensor count limit false recognition?

MagicBrain stage 12 · 27 December 2026 · basis
`17d534b5eaf7ad04ce5589a36c66dbeb2c129dc87d2d590b76bbbbea0ded1d36`.

## Data and ordering

Use [Wörner, Eimler and Pein-Hackelbusch, Long-Term Drift Behavior of
Electronic Nose](https://doi.org/10.5281/zenodo.15681119), Dataset.zip,
CC BY 4.0. UCI 224 was already inspected. UCI 270 adds concentrations to
those records. This transfer experiment uses another instrument and new
recordings. Only the archive structure and day 1 format were inspected
before specifying this study. No prior MagicBrain score table applies here.

- Order by numeric collection day, then filename. Days 1–10 fit templates
  and standardisation. Days 11–20 calibrate cutoffs. Seal calibration in
  Git before scoring days 21–40. Treat the latter as one future batch and
  report days 21–30 and 31–40 separately as drift diagnostics.
- Hold ethanol (EtOH) out of the four known templates. It supplies
  unfamiliar examples for calibration and testing. Thus future recordings
  are unseen, but the held-out chemical is represented in calibration.
  Known labels in order are diacetyl at 0.1 and 1 ppm and phenylethanol at
  200 and 1000 ppm. Assign numeric codes 1 to ethanol and 2–5 to the four
  known conditions. Correct identification requires the condition, not
  just the chemical family.
- Use physical channels R1–R16 in file order, fixed before testing. Avoid
  non-gas channels and cross-channel imputation in preprocessing. Per
  recording and sensor, divide the mean of each of four successive
  near-equal windows of exposure, then four of recovery, by the mean of
  the last 60 baseline samples and subtract one. Use numpy.array_split.
  Require a complete baseline window, at least four samples in each later
  phase and finite positive resistance. Report any exclusions.
- Standardise features on known training records, using population standard
  deviation (replace zero by one). Within each block of eight use the
  existing top-four encoder. Imprint the encoded mean of each known
  condition with the stage 11 kernel. State if templates collide.

## Paired comparison

Use the same six depths, balanced nested 16 rotations per record, deterministic
seed and scoring rules as [stage 11](../sensor-loss/protocol.md). Index the
rotations by global record order (no restarting the RNG within a split).
One hidden sensor costs eight lost features. No policy can request an extra
measurement. Use identical visible data and report direct matching and
filling by annealed recall separately. Reject a run with failed convergence.

For each method test integer cutoffs 0–1001 on the thousandth score scale,
accepting scores at least the cutoff. Choose the most correct known labels
under the false-accept constraint, breaking ties toward the highest cutoff.
The denominator for false acceptance is unfamiliar trials only.

1. **Global** control fits one threshold for all depths and starts, requiring
   at most 5% false accepts in **each** depth × first-hidden-sensor group.
2. **Count** fits a threshold per number of visible channels under the
   same 5% constraint in each start group at that depth.
3. **Pooled** diagnostic fits one threshold under 5% on pooled attempts
   only, to show what an aggregate constraint can hide.

Report correct, wrong and declined known trials, false accepts and declined
unknowns, overall abstentions, paired gains and losses, and groups over the
limit for each method and depth. The primary endpoint is whether Count stays
within 5% in all 96 groups of the future batch. For a preference over Global
also require more correct labels and no additional wrong known labels or
false accepts in total. State explicitly when this requires refusing all
inputs. Repeat masks do not provide independent observations. This is a
finite-sample check and cannot validate field use.
