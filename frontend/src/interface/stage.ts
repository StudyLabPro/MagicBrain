import * as T from 'three'
import { brain } from './brain'
import { size } from './model'

const tau=Math.PI*2
const vec=(x:number,y:number,z:number)=>new T.Vector3(x,y,z)
const clamp=T.MathUtils.clamp

function chamber() {
  const space=new T.Group()
  // Vanishing contacts made from individual segments in real space.
  const geometry=new T.BufferGeometry(),points:number[]=[],colors:number[]=[]
  const add=(a:T.Vector3,b:T.Vector3,c:T.Color)=>{
    points.push(...a.toArray(),...b.toArray())
    colors.push(...c.toArray(),...c.toArray())
  }
  const cold=new T.Color(.09,.45,.63),hot=new T.Color(.68,.24,.025)
  for(let i=0;i<180;i++){
    const x=4.2*Math.sin(i*7.91),y=2.52*Math.sin(i*867.27),z=-3.36+.76*Math.cos(9.3*i)
    add(vec(x,y,z),vec(x,y+.73,z),cold.clone().multiplyScalar(.054))
    for(let j=0;j<12;j++){
      const shine=.018+.67*(Math.cos(i*9.5+j*5.31)**18)
      add(vec(x,y+j*.065,z),vec(x,y+j*.065+.035,z),(i%5?cold:hot).clone().multiplyScalar(shine))
    }
  }
  for(let i=0;i<4;i++){
    const n=i===1?192:256,r=[1.16,1.36,1.52,2.2][i]
    const path=(j:number,reach=0)=>vec((r+reach)*Math.sin(j*tau/n),-1.10,(r+reach)*Math.cos(j*tau/n))
    for(let j=0;j<n;j++){
      const mark=i===1&&j%8===0
      if(i===2&&Math.sin(j*.12)>.86)continue
      add(path(j),i===1?path(j,mark?.072:.03):path(j+1),(mark?hot:cold).clone().multiplyScalar(mark?.75:i===3?.15:.41))
    }
  }
  geometry.setAttribute('position',new T.Float32BufferAttribute(points,3))
  geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  space.add(new T.LineSegments(geometry,new T.LineBasicMaterial({vertexColors:true,transparent:true,blending:T.AdditiveBlending,opacity:.54})))
  return space
}

export interface Controls {
  playing:boolean
  angle:number
  tilt:number
  layer:number
  activity:number[][]
  zoom:number
  index:number
}

export function mount(canvas:HTMLCanvasElement,state:Controls,onTime:(frame:number)=>void) {
  const gl=canvas.getContext('webgl2',{alpha:true,antialias:true})
  if(!gl)return null
  const renderer=new T.WebGLRenderer({canvas,context:gl,alpha:true,antialias:true})
  const camera=new T.PerspectiveCamera(30,1,.1,22),scene=new T.Scene()
  const object=brain(innerWidth<800),room=chamber()
  scene.add(room,object.group,new T.HemisphereLight(0xb1eaff,0x0d141c,1.3))
  const sun=new T.DirectionalLight(0x91d5ff,3.1)
  sun.position.set(-2,4,2)
  scene.add(sun)
  let frame=0,last=0,seconds=0,limit=1600000,slow=0
  const schedule=()=>{if(!frame&&!document.hidden)frame=requestAnimationFrame(draw)}
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight
    if(!w||!h)return
    camera.aspect=w/h
    camera.updateProjectionMatrix()
    renderer.setPixelRatio(Math.min(devicePixelRatio,1.8,Math.sqrt(limit/(w*h))))
    renderer.setSize(w,h,false)
    schedule()
  }
  function draw(now:number){
    frame=0
    const gap=last?now-last:0
    last=now
    const dt=Math.min(.14,.001*gap)
    if(state.playing){
      seconds+=dt
      state.index=(state.index+dt*14)%size
      if(gap>54&&gap<1300)slow++
      else slow=Math.max(slow-1,0)
      if(slow>=10&&canvas.width*canvas.height>450000){
        limit=Math.max(450000,canvas.width*canvas.height*.7)
        resize()
        slow=0
      }
    }
    const tick=Math.floor(state.index)
    // Compute afterglow from the actual recent samples. Returning to the
    // same step produces the same brightness, even at different frame rates.
    const levels=state.activity[tick].map((value,pool)=>{
      for(let delay=1;delay<=Math.min(6,tick);delay++)
        value=Math.max(value,state.activity[tick-delay][pool]*(1-delay/7))
      return value
    })
    object.update(seconds,levels,state.layer)
    // Keep the entire silhouette visible in the tall phone viewport.
    const distance=Math.max(5.54,(canvas.clientWidth<490?6.63:canvas.clientWidth<905?8.26:6.68)/camera.aspect)/state.zoom
    camera.position.set(0,.12*distance,distance)
    camera.lookAt(0,.014,0)
    object.group.rotation.set(state.tilt,state.angle+.077*Math.sin(seconds*.43),-.052,'YXZ')
    object.group.position.y=.027*Math.sin(seconds*.81)
    renderer.render(scene,camera)
    canvas.dataset.ready='true'
    onTime(tick)
    if(state.playing)schedule()
  }

  let drag:{x:number;y:number;pointer:number;angle:number;tilt:number}|undefined
  canvas.onpointerdown=e=>{
    if(e.button!==0||drag)return
    drag={pointer:e.pointerId,x:e.clientX,y:e.clientY,angle:state.angle,tilt:state.tilt}
    canvas.setPointerCapture(e.pointerId)
  }
  canvas.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.pointer)return
    state.angle=drag.angle+.01*(e.clientX-drag.x)
    state.tilt=clamp(drag.tilt+.008*(e.clientY-drag.y),-1.32,1.32)
    schedule()
  }
  canvas.onlostpointercapture=()=>{drag=undefined}
  canvas.onkeydown=e=>{
    const y=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft')
    const x=Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp')
    if(!x&&!y)return
    e.preventDefault()
    state.angle+=y*.18
    state.tilt=clamp(state.tilt+x*.16,-1.32,1.32)
    schedule()
  }
  const observer=new ResizeObserver(resize)
  observer.observe(canvas)
  document.addEventListener('visibilitychange',schedule)
  canvas.addEventListener('webglcontextrestored',schedule)
  resize()
  return {schedule,dispose(){
    document.removeEventListener('visibilitychange',schedule)
    canvas.removeEventListener('webglcontextrestored',schedule)
    observer.disconnect()
    cancelAnimationFrame(frame)
    scene.traverse(child=>{
      if(child instanceof T.Mesh||child instanceof T.Line||child instanceof T.Points){
        child.geometry.dispose()
        child.material.dispose()
        if(child instanceof T.InstancedMesh)child.dispose()
      }
    })
    renderer.dispose()
    canvas.onpointerdown=canvas.onpointermove=canvas.onlostpointercapture=canvas.onkeydown=null
  }}
}
