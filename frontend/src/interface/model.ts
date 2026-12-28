// All signals and time steps in this visual experiment are dimensionless.
export const modes = ['pulse', 'attention', 'memory', 'forecast', 'motion', 'learning'] as const
export type Mode = typeof modes[number]
export const size = 120
export const groups = 6
export const perGroup = 16
export const defaults: Record<Mode,[number,number]> = {
  pulse:[78,34], attention:[65,55], memory:[0,0], forecast:[42,25], motion:[47,32], learning:[46,62],
}

const range = (fn:(i:number)=>number) => Array.from({length:size},(_,i)=>fn(i))
const wave = (i:number) => Math.sin(.21*i) + .2*Math.cos(.34*i)
const mean = (values:number[]) => values.reduce((a,b)=>a+b,0)/values.length
const value = (v:number) => v.toFixed(2)
const l1 = (a:number[], b:number[]) => mean(a.map((x,i)=>Math.abs(x-b[i])))

type Pair = [string,string]
export type Translation = (ru:string,en:string)=>string

const templates = ['0010000100111110010000100','1000101010001000101010001','0111010001100011000101110']
  .map(text=>[...text].map(c=>c==='1'?1:-1))
export const initialMemory = () => [0,0,0,0,0, -1,0,0,0,-1, 0,0,1,0,0, -1,0,0,0,-1, 0,0,0,0,0]

// A trusted bit is a constraint, not a prediction. Unknown coordinates stay
// unknown when any two surviving templates disagree.
export function recall(bits:number[]) {
  if(bits.length!==25||bits.some(x=>![-1,0,1].includes(x)))throw Error('Expected a 5 × 5 ternary signal')
  const matches = templates.filter(row=>row.every((x,i)=>!bits[i]||x===bits[i]))
  const image = matches.length ? matches[0].map((v,i)=>matches.every(row=>row[i]===v)?v:0) : bits.slice()
  return {image,count:matches.length}
}

// Six relay pools of leaky, thresholded cells. A spike travels one pool per
// step; a firing cell resets and skips the next integration step.
export function spikes(drive:number[],threshold:number) {
  const voltage=new Float64Array(groups*perGroup)
  const cooldown=new Uint8Array(voltage.length)
  let previous=new Array<number>(groups).fill(0)
  return drive.map(input=>{
    const count=previous.map((_,pool)=>{
      const current=pool?previous[pool-1]*1.68:input
      let n=0
      for(let j=0;j<perGroup;j++){
        const id=pool*perGroup+j
        if(cooldown[id]){cooldown[id]--;continue}
        voltage[id]=.76*voltage[id]+current*(.56+.031*j)
        if(voltage[id]>=threshold){
          voltage[id]=0
          cooldown[id]=1
          n++
        }
      }
      return n/perGroup
    })
    previous=count
    return count
  })
}

export function simulate(mode:Mode,settings:[number,number],bits:number[],t:Translation) {
  const [x,y] = settings.map(n=>n*.01)
  const source = range(i=>.5+.28*wave(i)+.17*Math.sin(i*.63))
  let a:number[],b:number[],metrics:Pair[],labels:Pair
  let frames:number[][]|undefined
  const {image,count}=recall(bits)
  switch(mode){
    case 'pulse': {
      a=source.map(v=>v*x*1.85)
      frames=spikes(a,.35+1.55*y)
      b=frames.map(pool=>pool[groups-1])
      const first=b.findIndex(n=>n>0)
      metrics=[[t('Импульсы','Spikes'),String(frames.flat().reduce((s,n)=>s+n*perGroup,0))],
        [t('Первый выход','First output'),first<0?'—':String(first+1)]]
      labels=[t('Стимул','Stimulus'),t('Доля активных клеток','Firing fraction')]
      break
    }
    case 'attention': {
      const noise=range(i=>.66*Math.cos(.79*i)+.34*Math.sin(1.31*i))
      a=source.map((v,i)=>v+y*noise[i])
      b=a.map((v,i)=>i<2?v:(1-x)*v+x*mean(a.slice(i-2,i+1)))
      metrics=[[t('Ошибка входа','Input error'),value(l1(a,source))],[t('После фильтра','Filtered error'),value(l1(b,source))]]
      labels=[t('Вход с помехой','Noisy input'),t('Фильтр внимания','Attention filter')]
      break
    }
    case 'memory': {
      a=range(i=>bits[Math.floor(i*25/size)])
      b=range(i=>image[Math.floor(i*25/size)])
      metrics=[[t('Совпадения','Matches'),String(count)],[t('Известно клеток','Known cells'),image.filter(Boolean).length+'/25']]
      labels=[t('Подсказка','Cue'),t('Результат','Result')]
      break
    }
    case 'forecast': {
      // Estimate the coefficient in x[t] = c*x[t−1] − x[t−2] on the first
      // half alone. The actual frequency may drift in the holdout interval.
      const f=.09+.24*x,split=size/2
      a=range(i=>Math.sin(i*f+Math.max(0,i-split)*y*.08))
      let sum=0,norm=0
      for(let i=2;i<split;i++){sum+=(a[i]+a[i-2])*a[i-1];norm+=a[i-1]**2}
      const coefficient=sum/norm
      b=a.slice(0,split)
      for(let i=split;i<size;i++)b.push(coefficient*b[i-1]-b[i-2])
      metrics=[[t('Горизонт','Horizon'),String(size-split)], [t('Ошибка','Mean error'),value(l1(a.slice(split),b.slice(split)))]]
      labels=[t('Сигнал','Signal'),t('Прогноз','Forecast')]
      break
    }
    case 'motion': {
      let position=0,velocity=0
      a=range(i=>i<10?0:i<53?1:i<88?-.48:.36)
      b=a.map(target=>{
        velocity=velocity*(1-.75*y-.025)+(target-position)*x*.31
        position+=velocity
        return position
      })
      metrics=[[t('Пиковое отклонение','Peak error'),value(Math.max(...b.map((v,i)=>Math.abs(v-a[i]))))],
        [t('Средняя ошибка','Mean error'),value(l1(a,b))]]
      labels=[t('Цель','Target'),t('Позиция','Position')]
      break
    }
    case 'learning': {
      // Least mean squares. The transfer changes once, halfway through.
      let weight=0
      a=source.map((v,i)=>v*(i<size/2?.25:.25+y))
      b=source.map((v,i)=>{
        const out=v*weight
        weight+=x*(a[i]-out)*v
        return out
      })
      metrics=[[t('Итоговый вес','Final weight'),value(weight)],[t('Ошибка','Mean error'),value(l1(a,b))]]
      labels=[t('Образец','Reference'),t('Отклик','Response')]
      break
    }
  }
  const activity=frames??spikes(b.map(Math.abs),.79)
  return {a,b,metrics,labels,activity,image,count}
}

export function series(a:number[],b:number[]) {
  const max=Math.max(1,...a,...b),min=Math.min(0,...a,...b)
  const path=(data:number[])=>data.map((v,i)=>(i===0?'M':'L')+(1000*i/(data.length-1)).toFixed(2)+' '+(90-80*(v-min)/(max-min)).toFixed(2)).join(' ')
  return [path(a),path(b)]
}
