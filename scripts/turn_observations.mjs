// Run the exact scene bytes checked by turn_warning.py, without a browser.
import {readFileSync} from 'node:fs'

const {source, draws} = JSON.parse(readFileSync(0, 'utf8'))
const {phase, velocity} = await import('data:text/javascript;base64,' +
  Buffer.from(source).toString('base64'))

function observe(at, vertical, clock, noise, i) {
  const end = clock + at / 1000
  const rhythm = (phase('bird', end) - phase('bird', end - 0.5)) / Math.PI
  // Four observations spaced 100 ms apart share a six-sample trace.
  const change = vertical(at) + noise[i + 2] - (vertical(at - 200) + noise[i])
  return [rhythm, change]
}

function futureCrossing(at, vertical) {
  if (vertical(at) >= 0.6) throw Error('Event already under way at observation')
  for (let step = 1; step <= 450; step++) {
    if (vertical(at + step) >= 0.6) return step
  }
  return 0
}

const rows = []
for (const {series, draw, delay, jitter, clock, noise, paths} of draws) {
  for (const ascent of paths) {
    const vertical = ms => velocity('bird', ms / 1000, ascent ? 'bird' : null, delay / 1000).y
    for (const [i, offset] of [-140, -40, 60, 160].entries()) {
      const at = 60 + delay + offset + jitter
      const features = observe(at, vertical, clock, noise, i)
      const lead = futureCrossing(at, vertical)
      if (Number(lead > 0) !== ascent) throw Error('Unexpected outcome')
      rows.push([series, draw, delay, offset, jitter, lead, ...features])
    }
  }
}
process.stdout.write(JSON.stringify(rows))
