# When should memory abstain? Stage 1 protocol

This experiment implements the Magic Science paired comparison from
`apps/magic-science/research/magicbrain.en.md` at portal revision
`ba2dd1e57be71db1719c3208b9a54c47c9ea58e8`. The checkpoint is MagicBrain,
stage 1, with review basis
`f475e36f7fb8242c133c8c51157ecad0a096f66a88bd5d993e8d5ed202918d8f`.

## Question and models

Can recall improve the fraction of familiar queries identified correctly
without raising false recognition of unfamiliar queries? The primary test
uses the default `PatternMemory.recall` linked from the study at
`bff95f11b7b6047d8b4822e8984f8ab70f507f21`. Its implementation is byte
identical at `cd652ed96ee20ae6bf5b04e2b2d2cce31c4c0aa2`. This is the
annealed method. A separate exploratory replication uses the default
k-WTA recall and its own imprinting rule from the image pilot at
`a05e791efa32d8c34495c9a8c4a195e45eafd36d`. Only the primary test decides
whether to start a partner pilot. Comparing versions does not isolate the
effect of the update rule.

For each library, imprint only its eight familiar patterns in order.
Use 128 neurons, sparsity 0.5 and the default limit of 200 iterations.
Keep the final prediction even on iteration exhaustion and count such
runs. Compare the best cosine match after recall with the best cosine
match on the raw query, using identical stored templates and no labels or
query metadata as input. Break ties by first stored index. Both scores are
integer overlaps divided by 64 because every compared pattern has 64 ones.
Scores are similarities, not probabilities.

## Generator and split

Use Python 3.12, NumPy 1.26.4, one BLAS thread and independent PCG64 streams
seeded with `[20261222, library]`. Generate only libraries 0–9 for calibration.
Freeze both methods' thresholds for both versions before computing any
responses on libraries 10–29.

* Each clean source contains exactly 64 ones among 128 bits. Draw eight
  uniformly at random for storage. Select four distinct stored parents
  uniformly. For each parent exchange four uniformly chosen ones for four
  zeros to make one close but unseen source (Hamming distance eight).
  Draw four more unseen sources independently from the uniform generator.
  Redraw duplicate clean sources within a library.
* For each of the 16 sources, independently produce 20 queries by swapping
  eight ones and eight zeros, sampled without replacement within each query.
  Keep collisions after corruption. A query's identity comes from its clean
  source. This gives 160 familiar and 160 unfamiliar queries per library.

## Calibration and evaluation

For each method independently, accept an answer when its integer overlap
is at least the threshold. Search integers 0–65 inclusive. Threshold 65
abstains on every query. Maximise the number of correct familiar answers
under at most 80 false acceptances in the 1,600 unfamiliar calibration
queries (5%). For ties use the highest threshold.

On held-out libraries count correct familiar answers divided by all 3,200
familiar queries, false acceptances divided by all 3,200 unfamiliar queries,
and abstentions for each group. Separate close and independent unfamiliar
sources. Map accepted errors with cosine at least 0.95 (overlap at least
61) by library, source and predicted index. Retain raw predictions even
for declined queries.

Estimate the difference in correct familiar rates (recall minus direct)
using the percentile 95% interval over 100,000 paired bootstrap replicates.
Sample 20 whole held-out libraries with replacement per replicate with
PCG64 seed `[20261222, 30]`. Use NumPy linear quantiles at 0.025 and 0.975.
Proceed to a partner pilot only if the lower bound exceeds zero and the
observed unfamiliar false acceptance rate does not increase. Otherwise
stop at the benchmark. Report separate CPU timings for each method and
imprinting. This experiment characterises synthetic balanced patterns.
It cannot establish performance on sensor signals or images.
