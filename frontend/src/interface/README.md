# MAGIC Neurointerface

Browser experiment for MagicBrain. Copyright 2026 MagicBrain contributors.
Distributed under AGPL-3.0-only. See LICENSE at the project root and
NOTICES.txt in the built application.

Extract the source archive, enter `frontend`, then run with Node 22.12+
and tar on PATH:

    npm ci --ignore-scripts
    npm run build:public
    python3 -m http.server --directory dist 3000

The static build needs no model server. All six experiments are computed on
this device. Open `?lang=en` for English or `#memory` for cue completion.
Blue shows the input or reference. Amber shows the model response. Controls
are normalized to the range 0–100%. The chart contains 120 dimensionless
steps. Directed relay colours are a schematic visualisation, not sensor data.

Use the arrow keys while the viewport is focused to rotate the model.
Press pause to compare changes at a fixed step. The model description gives
each equation or procedure. No device is controlled and no biometric samples
are collected. This demonstrator does not claim general intelligence.

The standalone application includes source.tar.gz for its exact build,
local fonts with OFL licences, and third-party notices. The separate host
application's optional service console is outside this static application.

Scrub the trace or focus it and press Left / Right to inspect one step.
Each sweep spans 120 steps. Percentages map to normalized controls x and y.

* Impulse scales the signal by 1.85x and sets a threshold of 0.35 + 1.55y.
  Each cell retains 76% of its charge. A spike resets the cell and prevents
  firing in the next step. The first output index is one-based.
* Attention inserts a deterministic distractor with amplitude y. Compare
  errors against a known clean signal after blending a trailing mean at x.
* Memory applies user constraints to three exact patterns. A blank cell is
  unknown. Only coordinates shared by every compatible pattern are filled.
* Forecast fits a second-order single-frequency recurrence to 60 samples.
  y shifts the frequency of withheld samples. No refitting during scoring.
* Movement models a damped actuator whose proportional gain is 0.31x.
* Adaptation updates one weight using the scalar least mean squares rule.
  The target weight changes from 0.25 to 0.25 + y halfway through.

In the last five experiments the magnitude of the second trace drives the
relay visualisation at threshold 0.79. A contact shows the peak of the pool's
recent activity with a six-step linear decay. The geometry, light effects and
grouping are interpretive. These are educational models, not biological data.
