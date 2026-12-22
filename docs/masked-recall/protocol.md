# Does the original cue support a match after feature loss?

Additional test `reject-before-recall` for MagicBrain stage 2. Basis
`f8ac25995b13040bf46b67a0b0099b34cdeda1d91d035e8e75872cf9fbf4e754`.
The [earlier study](../memory-rejection/README.md) held overlap fixed and
a threshold on reconstructed similarity rejected every test query.
Here we vary missingness on fresh samples. This does not model a specific
physical sensor or complete the separate sensor-by-sensor study.

## Frozen design

Keep the stage 1 code generator, the annealed PatternMemory implementation
and 128-bit balanced patterns from `aa09986afe939b566ee4caefb3347392fbe9f392`.
Use a new independent NumPy PCG64 stream seeded with [20261222, 2, library]
for each of 30 libraries. Each contains eight known, four nearby unknown
and four independent unknown sources. Imprint only the eight known patterns.
For each source draw five new corruptions, each swapping eight ones and
eight zeros. Draw a separate random permutation of features per corruption.
Mask the first 0, 32, 64 and 96 features in that order. Use the same noisy
values and nested masks for all methods. Keep observed zeros distinct from
missing entries and never expose erased values to either model.

- Direct matching selects the highest cosine on observed features only.
  Restrict both the query and the template to the observed subset.
- A screened memory abstains if the best *observed* cosine falls below
  threshold. Otherwise use the label returned by memory.
- Post-recall screening uses the same memory label and its final cosine.
  Set missing features to 0.5 for recall, i.e. zero bipolar evidence.
  Keep the returned label at the 200-iteration limit and count these cases.

Score a zero-norm comparison as zero. Ties go to the lowest index.
Compute one memory output per query for the two policies. The test compares
decisions, without claiming reduced inference cost through early stopping.

Set four thresholds per method, one per known missing count, on libraries
0–9 only. Among thresholds from 0 to 1.001 in steps of 0.001, keep at most
20 false matches out of 400 unknown queries per level. Maximise the number
of correct known answers, breaking ties in favour of the higher threshold.
Freeze these twelve values before generating libraries 10–29.

On these 20 held-out libraries, report correct known labels, false accepts of
unknowns, and overall abstention per level and method. Each level has 800
known and 800 unknown queries. Keep the direct baseline unless screening
before recall improves correct matches over direct search without additional
false accepts at every nonzero mask level. Treat this as a descriptive
comparison. Nested masks share a query, so pooled rows are not independent.
