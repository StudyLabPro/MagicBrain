// Requires Node with TypeScript type stripping (22.18+).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { modes, defaults, initialMemory, recall, simulate, size, series } from '../src/interface/model.ts'

const run=(mode,values=defaults[mode])=>simulate(mode,values,initialMemory(),(_,en)=>en)

test('Spike chain has a causal delay, respects reset and can go silent',()=>{
  const muted=run('pulse',[0,0])
  assert.equal(muted.metrics[0][1],'0')
  assert.equal(muted.metrics[1][1],'—')
  const {activity,b}=run('pulse')
  assert.ok(b.some(Boolean))
  for(let pool=0;pool<6;pool++){
    assert.ok(activity.slice(0,pool).every(row=>!row[pool]))
    for(let i=1;i<size;i++)assert.ok(activity[i-1][pool]+activity[i][pool]<=1)
  }
})

test('Consensus keeps genuine unknowns, admits evidence and exposes conflict',()=>{
  const cue=initialMemory()
  assert.equal(recall(Array(25).fill(0)).count,3)
  const ambiguous=recall(cue)
  assert.equal(ambiguous.count,2)
  assert.equal(ambiguous.image[0],0)
  cue[0]=1
  assert.equal(recall(cue).count,1)
  cue[1]=1
  assert.deepEqual(recall(cue),{image:cue,count:0})
  assert.throws(()=>recall([1]))
})

test('Holdout is unseen by the predictor, adverse drift raises error',()=>{
  const baseline=run('forecast',[38,0])
  const drift=run('forecast',[38,95])
  assert.deepEqual(baseline.b,drift.b)
  assert.equal(baseline.metrics[1][1],'0.00')
  assert.ok(Number(drift.metrics[1][1])>.1)
})

test('Effects of filters, damping and learning are measurable',()=>{
  assert.deepEqual(run('attention',[0,82]).a,run('attention',[0,82]).b)
  assert.equal(run('attention',[50,0]).metrics[0][1],'0.00')
  assert.ok(Number(run('attention',[50,0]).metrics[1][1])>0)
  assert.ok(run('motion',[0,70]).b.every(n=>n===0))
  assert.ok(run('learning',[0,70]).b.every(n=>n===0))
  assert.equal(run('learning',[100,70]).metrics[0][1],'0.95')
})

test('Every mode is finite, replayable and plottable at all parameter corners',()=>{
  for(const mode of modes)for(const x of [0,50,100])for(const y of [0,50,100]){
    const v=run(mode,[x,y])
    assert.deepEqual(v,run(mode,[x,y]))
    const {a,b,activity}=v
    assert.equal(a.length,size)
    assert.equal(b.length,size)
    assert.equal(activity.length,size)
    assert.ok(activity.flat().every(f=>0<=f&&f<=1))
    assert.ok([...a,...b].every(Number.isFinite))
    assert.ok(series(a,b).every(path=>!/(NaN|Infinity)/.test(path)))
  }
})
