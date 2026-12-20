const paths = {
  pulse:'M2 12h5l3-9 4 18 3-9h5',
  attention:'M1.5 12Q12 -2 22.5 12 12 26 1.5 12z M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
  memory:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  forecast:'M3 19V5m0 14h18M6 14l5-5 3 3 7-8m-5 0h5v5',
  motion:'M2 12h5m10 0h5M12 2v5m0 10v5M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0M10 12h4m-2-2v4',
  learning:'M2 10a10 10 0 0 1 18-4l1 2M21 3v5h-5M22 14a10 10 0 0 1-18 4l-1-2m0 5v-5h5',
  close:'M5 5l14 14M5 19L19 5', back:'M21 12H3m7-7-7 7 7 7', next:'M4 12h16m-6-6 6 6-6 6',
  pause:'M8 5v14M16 5v14',play:'M7 4l12 8-12 8z',reset:'M4 10a8.3 8.3 0 1 1 .3 6M4 5v5h5',
  plus:'M5 12h14M12 5v14',minus:'M5 12h14',more:'M3 6h18M3 12h13M3 18h18',
  info:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0 M12 11v6m0-10v.4',
  angle:'M7 13Q-1 14 2 18T20 19Q24 15 18 13M6 9l6-6 6 6m-6-6v13',
}
export function Glyph({name}:{name:keyof typeof paths}){
  return <svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]}/></svg>
}
export function Mark(){
  return <svg width="45" height="45" viewBox="0 0 50 52" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M22 4l-8 1-4 6-6 3-1 10 3 4-2 5 4 8 7 2 5 5 5-2V14L16 7M4 22l9 4 6-3V12m6 22-10-2-5 5m5 6 5-5M8 12l6 4"/>
    <path stroke="#ff9144" d="m28 6 8-1 2 6 6 2 3 8-4 5 2 10-6 6-7 1-4 4m-3-28 8-4m-8 17 6-6 7 1 6-6M32 41v-7h5"/>
    <g fill="currentColor" stroke="none">{[[25,19],[33,15],[37,34],[43,25],[15,16],[13,26],[15,32],[19,23]].map(([x,y],i)=><circle key={i} cx={x} cy={y} r="2.35"/>)}</g>
  </svg>
}
