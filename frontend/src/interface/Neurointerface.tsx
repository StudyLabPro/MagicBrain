import { useState, useMemo, useEffect, useRef, type ReactNode } from 'react'
import { Glyph, Mark } from './Glyph'
import { content } from './copy'
import { modes, defaults, initialMemory, series, simulate, size, type Mode } from './model'
import { mount, type Controls } from './stage'
import './hud.css'

const en=new URLSearchParams(location.search).get('lang')==='en'
const t=(ru:string,english:string)=>en?english:ru
const labels=content(t)
const title='Machine Artificial General Intelligence Core Neurointerface'
const portalName=t('Новая Реальность','New Reality')
const localNumber=(value:string)=>en?value:value.replace('.',',')
const fullName=t('Нейронный интерфейс ядра искусственного общего интеллекта',title)
const getMode=()=>modes.find(mode=>location.hash==='#'+mode)??'pulse'
const motion=matchMedia('(prefers-reduced-motion: reduce)')
const angle=.42

function Pixels({bits,edit}:{bits:number[],edit?:(i:number)=>void}) {
  return <div className="bits">
    {bits.map((b,i)=>{
      const name=t('Строка ','Row ')+(Math.floor(i/5)+1)+t(', столбец ',', column ')+(i%5+1)+' — '+(b>0?t('есть','on'):b<0?t('нет','off'):t('не знаю','unknown'))
      return edit?<button key={i} type="button" data-bit={b} aria-label={name} onClick={()=>edit(i)}/>:<span key={i} role="img" data-bit={b} aria-label={name}/>
    })}
  </div>
}

export function Neurointerface({runtime}:{runtime?:ReactNode}) {
  const [mode,setMode]=useState<Mode>(getMode)
  const [parameters,configure]=useState(defaults)
  const [bits,write]=useState(initialMemory)
  const [layer,setLayer]=useState(0)
  const [playing,play]=useState(!motion.matches)
  const [failed,fail]=useState(false)
  const [panel,open]=useState<'info'|'runtime'>('info')
  const dialog=useRef<HTMLDialogElement>(null)
  const model=useRef<HTMLCanvasElement>(null)
  const cursor=useRef<SVGLineElement>(null)
  const ticker=useRef<HTMLElement>(null)
  const scrub=useRef<HTMLInputElement>(null)
  const input=useRef<HTMLElement>(null),output=useRef<HTMLElement>(null)
  const values=parameters[mode]
  const config=labels[mode]
  const result=useMemo(()=>simulate(mode,values,bits,t),[mode,values,bits])
  const [first,second]=series(result.a,result.b)
  const data=useRef(result)
  const onTime=(tick:number)=>{
    const x=(tick*1000/(size-1)).toFixed(1)
    cursor.current?.setAttribute('x1',x)
    cursor.current?.setAttribute('x2',x)
    if(ticker.current)ticker.current.textContent=String(tick+1).padStart(3,'0')
    if(scrub.current)scrub.current.valueAsNumber=tick+1
    if(input.current)input.current.textContent=localNumber(data.current.a[tick].toFixed(2))
    if(output.current)output.current.textContent=localNumber(data.current.b[tick].toFixed(2))
  }
  const control=useRef<Controls>({angle,tilt:.027,zoom:1,playing,index:22,activity:result.activity,layer})
  const view=useRef<ReturnType<typeof mount>>(null)

  useEffect(()=>{
    document.documentElement.lang=en?'en':'ru'
    const select=()=>setMode(getMode())
    const reduce=()=>play(!motion.matches)
    window.addEventListener('hashchange',select)
    motion.addEventListener('change',reduce)
    const scene=mount(model.current!,control.current,onTime)
    view.current=scene
    if(!scene){fail(true);play(false)}
    return ()=>{
      window.removeEventListener('hashchange',select)
      motion.removeEventListener('change',reduce)
      scene?.dispose()
    }
  },[])
  useEffect(()=>{
    const current=control.current
    data.current=result
    current.activity=result.activity
    onTime(Math.floor(current.index))
    current.playing=playing
    current.layer=layer
    view.current?.schedule()
  },[result,playing,layer])
  const resetPose=()=>{
    Object.assign(control.current,{zoom:1,angle,tilt:.027})
    view.current?.schedule()
  }
  const zoom=(amount:number)=>{
    control.current.zoom=Math.max(.72,Math.min(1.75,control.current.zoom+amount))
    view.current?.schedule()
  }
  const reset=()=>{
    configure({...parameters,[mode]:defaults[mode]})
    if(mode==='memory')write(initialMemory())
    onTime(0)
    control.current.index=0
    view.current?.schedule()
  }
  const show=(which:'info'|'runtime')=>{
    open(which)
    dialog.current?.showModal()
  }
  const back=runtime?'https://science.xteam.pro':''
  return <main className="magic">
    <header className="heads">
      <a className="brand" href={back+(en?'/en/magicbrain/':'/magicbrain/')} title={portalName}>
        <Mark/><span>MAGIC<small>Neurointerface</small></span>
      </a>
      <div className="heading">
        <h1>{fullName}</h1>
        <span>{en?'MagicBrain':title}</span>
      </div>
      <nav className="actions" aria-label={t('Платформа','Platform')}>
        {runtime&&<button onClick={()=>show('runtime')}>API</button>}
        <button aria-label={t('О модели','About this model')} title={t('О модели','About this model')} onClick={()=>show('info')}><Glyph name="info"/></button>
        <a className="language" href={(en?'?lang=ru':'?lang=en')+'#'+mode} lang={en?'ru':'en'}>{en?'RU':'EN'}</a>
        <a className="portal" href={back+(en?'/en/magicbrain/':'/magicbrain/')} aria-label={portalName}><Glyph name="back"/><span>{portalName}</span></a>
      </nav>
    </header>
    <section className="experiment" aria-label="MagicBrain">
      <section className="stage">
        <canvas ref={model} aria-label={t('Модель мозга. Поверни её мышью, пальцем или стрелками на клавиатуре.','3D brain model. Drag or use the arrow keys to rotate.')} tabIndex={0} />
        <div className="mode-tag"><i/>{t('Вычислительная модель','Computational model')}</div>
        {failed?<p className="fallback">{t('Для объёмной проекции нужен WebGL 2. Расчёты и графики доступны ниже.','The 3D projection requires WebGL 2. Calculations and plots remain available.')}</p>:<>
        <div className="orbit">
          <button aria-label={t('Приблизить','Zoom in')} onClick={()=>zoom(.16)}><Glyph name="plus"/></button>
          <button aria-label={t('Вернуть ракурс','Reset view')} onClick={resetPose}><Glyph name="motion"/></button>
          <button aria-label={t('Отдалить','Zoom out')} onClick={()=>zoom(-.16)}><Glyph name="minus"/></button>
        </div>
        <div className="layers" role="group" aria-label={t('Вид модели','Model view')}>
          {[t('Кора','Cortex'),t('Связи','Tracts'),t('Имплант','Implant')].map((name,i)=><button key={i} aria-pressed={layer===i} onClick={()=>setLayer(i)}>{name}</button>)}
        </div></>}
      </section>
      <nav className="channels" aria-label={t('Режимы','Modes')}>
        <h2>{t('Опыты','Experiments')} <span>06</span></h2>
        {modes.map((id,i)=><a key={id} href={'#'+id} aria-current={mode===id?'page':undefined}>
          <Glyph name={id}/><span>{labels[id].title}</span><small>0{i+1}</small>
        </a>)}
      </nav>
      <section className="settings" aria-label={t('Условия опыта','Experiment settings')}>
        <div className="eyeline"><span>{t('Опыт','Experiment')} / 0{modes.indexOf(mode)+1}</span><button onClick={reset} title={t('Сбросить условия','Reset inputs')} aria-label={t('Сбросить условия','Reset inputs')}><Glyph name="reset"/></button></div>
        <h2>{config.title}</h2>
        <p>{config.body}</p>
        {mode==='memory'?<>
          <div className="memory"><div>{t('Ввод','Input')}<Pixels bits={bits} edit={i=>write(bits.map((b,j)=>i!==j?b:b===0?1:b===1?-1:0))}/></div>
            <div>{t('Результат','Result')}<Pixels bits={result.image}/></div>
          </div>
          <div className="verdict" aria-live="polite">{result.count===1?t('Подходит один рисунок','One pattern fits'):result.count?t('Подходят несколько рисунков','Several patterns fit'):t('Подсказки несовместимы с образцами','No pattern fits these clues')}</div>
        </>:config.controls.map((name,i)=><label className="control" key={i}>
          <span>{name}</span><output>{values[i]}%</output>
          <input type="range" min="0" max="100" value={values[i]} aria-label={name} onChange={e=>{
            const next:[number,number]=[...values]
            next[i]=e.currentTarget.valueAsNumber
            configure({...parameters,[mode]:next})
          }}/>
        </label>)}
        <div className="metrics" aria-live="polite">{result.metrics.map(([name,amount])=><span key={name}><b>{localNumber(amount)}</b>{name}</span>)}</div>
        <button className="explain" onClick={()=>show('info')}>{t('Как это работает','How this works')} <Glyph name="next"/></button>
      </section>
    </section>
    <section className="telemetry" aria-label={t('Динамика эксперимента','Experiment traces')}>
      <div className="readout">
        <h2>{t('Сигналы','Signals')}</h2>
        {result.labels.map((s,i)=><span key={s}><i className={'trace'+i}/>{s}<b ref={i?output:input}/></span>)}
      </div>
      <div className="scope">
      <svg className="traces" viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label={result.labels.join(' / ')}>
        <path className="grid" d="M0 10H1000M0 50H1000M0 90H1000"/>
        {(mode==='forecast'||mode==='learning')&&<path d="M500 0V100" className="split"/>}
        <path d={first} className="trace0"/>
        <path d={second} className="trace1"/>
        <line ref={cursor} y1="0" y2="100"/>
      </svg>
      <input ref={scrub} aria-label={t('Выбрать такт','Inspect step')} type="range" min={1} max={size} defaultValue={23}
        onChange={e=>{
          play(false)
          control.current.index=e.currentTarget.valueAsNumber-1
          onTime(control.current.index)
          view.current?.schedule()
        }}/>
      </div>
      <div className="run">
        <span>{t('Такт','Step')} <b ref={ticker}/> / {size}</span>
        {!failed&&<button aria-label={playing?t('Пауза','Pause'):t('Продолжить','Play')} aria-pressed={!playing} onClick={()=>play(!playing)}><Glyph name={playing?'pause':'play'}/></button>}
      </div>
    </section>
    <footer><span>MagicBrain</span><span>SNN / {t('96 ячеек','96 cells')}</span>
      {!runtime&&<><a href="./source.tar.gz" download>{t('Исходный код','Source code')}</a><a href="./LICENSE.txt">AGPL-3.0</a></>}
    </footer>
    <dialog ref={dialog} className={panel} aria-labelledby="dialog-heading" onClose={()=>open('info')}>
      <div className="dialog-head"><h2 id="dialog-heading">{panel==='info'?config.title:'MagicBrain API'}</h2>
        <button aria-label={t('Закрыть','Close')} onClick={()=>dialog.current?.close()}><Glyph name="close"/></button>
      </div>
      {panel==='runtime'?runtime:<article>
        <h3 lang="en">{title}</h3>
        <p>{config.method}</p>
        <p>{t('Проведи по графику, чтобы остановиться на одном из 120 тактов. Голубая линия показывает вход или образец, оранжевая — отклик. Значения даны в условных единицах. Проценты на ползунках показывают долю диапазона настройки.',
          'Drag along the chart to pause at any of the 120 steps. Blue shows the input or reference and orange shows the response. Values use arbitrary units. Each slider shows a percentage of its range.')}</p>
        <p>{mode==='pulse'
          ?t('В этом опыте оранжевая линия показывает долю ячеек, которые сработали в шестой группе на каждом такте.',
            'Here the orange trace shows the fraction of cells in the sixth group that fired at each step.')
          :t('Чтобы показать отклик в 3D, мы передаём модуль оранжевого сигнала на вход сети из опыта «Импульс».',
            'To show the response in 3D, we feed the absolute value of the orange trace into the network from Impulse.')}</p>
        <p>{t('Поверни модель и выбери слой, чтобы рассмотреть связи и контакты импланта. Свечение отражает активность шести групп в модели. Форма мозга и импланта условна. Интерфейс не считывает биологические сигналы.',
          'Rotate the model and choose a layer to explore the connections and implant contacts. Their glow follows the activity of six simulated groups. The brain and implant are schematic. The interface reads no biological signals.')}</p>
        {!runtime&&<a href="./NOTICES.txt">{t('Лицензии компонентов','Component licences')}</a>}
      </article>}
    </dialog>
  </main>
}
