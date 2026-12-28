import * as T from 'three'
import { groups, perGroup } from './model'

const { sin, cos, pow, abs, exp, PI } = Math
const point=(x:number,y:number,z:number)=>new T.Vector3(x,y,z)
const gauss=(n:number)=>exp(-n*n)

// A lateral, parametrically folded surface. u runs frontal to occipital;
// v runs around a section. Surface, cabling and contacts share this map.
function cortex(u:number,v:number,side:number,offset=0) {
  const k=-cos(u), r=pow(Math.max(sin(u),0),.79)
  const a=cos(v)*r,b=sin(v)*r
  const x=1.38*k-.1*a
  const y=.23+.876*a+.085*k-.19*k*k+.24*gauss((k-.54)*2.4)*Math.max(0,-a)
  const z=.29+(b<0?.271:.53)*b-.12*k*k*(1-b)
  const warp=2.2*sin(5*x+6*y)+1.6*sin(9*z+3*x+side*.23)
  const g=sin(15*x-4*y+warp)+.82*cos(13*y+7*z+2.6*sin(6*x-3*y))+.46*sin(24*z+4*y+5*x)
  const folds=.034*(1-gauss(g*1.7))-.043*gauss(g*4.1)
  const lateral=gauss(19*(y-.05-.22*x-.06*sin(5*x)))*gauss((x+.09)*1.15)*Math.max(0,b)
  const central=gauss(16*(k+.12*a+.052*sin(7*a)))*gauss((y-.65)*1.86)*Math.max(0,b)
  const d=folds-.15*lateral-.084*central+offset
  return point(x+d*k,y+d*a,side*(z+d*b))
}

function shell(surface:(u:number,v:number)=>T.Vector3,rows:number,columns:number) {
  const pos:number[]=[],uv:number[]=[],idx:number[]=[]
  for(let i=0;i<=rows;i++){
    for(let j=0;j<columns;j++){
      pos.push(...surface(PI*i/rows,2*PI*j/columns).toArray())
      uv.push(i/rows,j/columns)
      if(i<rows){
        const h=i*columns+j,n=i*columns+(j+1)%columns
        idx.push(h,n,h+columns,n,n+columns,h+columns)
      }
    }
  }
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(pos,3))
  g.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  g.setIndex(idx)
  g.computeVertexNormals()
  return g
}

const lamp = `
  vec3 blue=vec3(.17,.79,1.);
  vec3 warm=vec3(1.,.34,.064);
  float spot(float v,float width){return exp(-v*v/(width*width));}
  float hash(vec2 p){return fract(sin(dot(p,vec2(21.34,71.43)))*4419.3);}
`

function brainMetal(t:{value:number}, alpha:{value:number}, gain:{value:number}) {
  return new T.ShaderMaterial({
    side:T.DoubleSide,transparent:true,
    uniforms:{time:t,opacity:alpha,gain},
    vertexShader:`
      varying vec3 p,n,v;
      varying vec2 tex;
      void main(){
        tex=uv;
        p=position;
        n=normalMatrix*normal;
        vec4 mv=modelViewMatrix*vec4(position,1.);
        v=-mv.xyz;
        gl_Position=projectionMatrix*mv;
      }`,
    fragmentShader:lamp+`
      uniform float time,opacity,gain;
      varying vec3 p,n,v;
      varying vec2 tex;
      void main(){
        vec3 eye=normalize(v);
        vec3 N=normalize(n);
        if(dot(N,eye)<0.)N=-N;
        vec3 refl=reflect(-eye,N);
        float edge=pow(1.-max(0.,dot(eye,N)),2.65);
        // Strips of cold light, copper bounce and an overhead softbox.
        float key=spot(refl.y-.61,.24)*(1.-smoothstep(-.44,.46,refl.x));
        float flash=spot(refl.y-.69,.047)*(.48+.52*abs(refl.x));
        float bounce=spot(refl.x-.89,.115)*smoothstep(-.4,.8,refl.y);
        float low=spot(refl.y+.91,.12)*.28;
        vec3 metal=vec3(.018,.048,.09)+vec3(.034,.10,.17)*max(.0,N.y);
        metal+=vec3(.22,.48,.71)*(key*.84+flash*.92+low)+warm*bounce*.55;
        metal+=edge*mix(blue,warm,smoothstep(.44,1.,N.x))*.69;
        float f=tex.x*290.+1.35*sin(tex.y*28.+p.x*2.);
        float t=tex.y*61.+.9*cos(p.x*9.);
        // Anti-aliased machined grooves in the same local coordinates as the shells.
        float grooves=spot(fract(f)-.5,.14)*(1.-smoothstep(.24,.82,fwidth(f)));
        float tile=hash(floor(vec2(f*.11,t*.14)));
        float strip=spot(fract(t*.31)-.52,.028);
        metal*=.8+.31*tile-.4*grooves;
        metal+=blue*strip*step(.81,tile)*(.18+gain*.46);
        gl_FragColor=vec4(metal,opacity);
      }`
  })
}

const lineGeometry=(points:T.Vector3[])=>new T.BufferGeometry().setFromPoints(points)
function circuit(paths:T.Vector3[][],clock:{value:number},glow:{value:number},factor:number) {
  const vertices:T.Vector3[]=[],params:number[]=[]
  for(const [i,path] of paths.entries()){
    for(let j=1;j<path.length;j++){
      vertices.push(path[j-1],path[j])
      params.push((j-1)/path.length,i,j/path.length,i)
    }
  }
  const g=lineGeometry(vertices)
  g.setAttribute('route',new T.Float32BufferAttribute(params,2))
  return new T.LineSegments(g,new T.ShaderMaterial({
    uniforms:{time:clock,glow,factor:{value:factor}},
    transparent:true,depthWrite:false,blending:T.AdditiveBlending,
    vertexShader:`
      attribute vec2 route;
      varying vec2 coord;
      void main(){coord=route;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:lamp+`
      varying vec2 coord;
      uniform float time,glow,factor;
      void main(){
        float seed=fract(coord.y*.27859);
        float transit=fract(coord.x+seed+time*(seed>.6?.15:-.16));
        float pulse=spot(transit-.5,.08);
        float packet=step(.36,fract(coord.x*56.));
        vec3 pigment=mix(blue,warm,step(.69,seed));
        float base=.043+.19*step(.24,seed);
        gl_FragColor=vec4(pigment,(base+glow*pulse*(.53+packet*.75))*factor);
      }`
  }))
}

function sparks(points:T.Vector3[],clock:{value:number},levels:{value:number[]},scale:number) {
  const g=lineGeometry(points)
  g.setAttribute('id',new T.Float32BufferAttribute(points.map((_,i)=>i),1))
  return new T.Points(g,new T.ShaderMaterial({
    uniforms:{time:clock,levels,size:{value:scale}},
    blending:T.AdditiveBlending,transparent:true,depthWrite:false,
    vertexShader:`
      uniform float time,size,levels[6];
      attribute float id;
      varying float lit,group;
      void main(){
        group=mod(id,6.);
        lit=.24+levels[int(group)]*(1.28+.19*sin(id+time*5.));
        vec4 mv=modelViewMatrix*vec4(position,1.);
        gl_Position=projectionMatrix*mv;
        gl_PointSize=size*(.63+.7*lit)*5./max(1.,-mv.z);
      }`,
    fragmentShader:lamp+`
      varying float lit,group;
      void main(){
        float radius=length(gl_PointCoord-.5);
        float power=spot(radius,.042)+.65*spot(radius,.15)+.13*spot(radius,.29);
        vec3 color=group<3.5?blue:warm;
        gl_FragColor=vec4(color+vec3(2.*spot(radius,.05)),power*(.44+lit));
      }`
  }))
}

// The contact footprint is tessellated in the same coordinates as the
// folds. Edge vertices approach the shell rather than bridging its valleys.
function arrays(contacts:number[][],levels:{value:number[]}) {
  const p:number[]=[],uv:number[]=[],index:number[]=[],zone:number[]=[]
  const width=6,height=12
  for(const [i,[u,v,side]] of contacts.entries()){
    const begin=p.length/3
    for(let a=0;a<=height;a++){
      for(let b=0;b<=width;b++){
        const x=b/width-.5,y=a/height-.5
        const lift=.003+.009*(1-4*x*x)*(1-4*y*y)
        const point=cortex(u+.04*x+.021*y*sin(i*2),v+.18*y,side,lift)
        p.push(...point.toArray())
        uv.push(x,y)
        zone.push(i%6)
        const k=begin+a*(width+1)+b
        if(a&&b)index.push(k-1,k,k-width-2,k-width-2,k,k-width-1)
      }
    }
  }
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(p,3))
  g.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  g.setAttribute('zone',new T.Float32BufferAttribute(zone,1))
  g.setIndex(index)
  return new T.Mesh(g,new T.ShaderMaterial({
    uniforms:{levels},
    side:T.DoubleSide,
    vertexShader:`
      attribute float zone;
      varying vec2 st;
      varying float group;
      void main(){
        st=uv;
        group=zone;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:lamp+`
      uniform float levels[6];
      varying vec2 st;
      varying float group;
      void main(){
        vec3 color=group<3.5?blue:warm;
        float intensity=levels[int(group)];
        float segment=1.-smoothstep(.26,.45,abs(fract(st.y*5.+.5)-.5));
        float strip=spot(st.x,.29)*segment;
        float glow=spot(st.x,.46);
        float border=step(.445,abs(st.x));
        float aperture=1.-smoothstep(.37,.48,abs(st.y));
        vec3 trim=vec3(.05,.18,.27)*border;
        vec3 emission=color*aperture*(.22*glow+strip*1.18)*(1.+1.8*intensity);
        gl_FragColor=vec4(trim+emission+vec3(.35*strip*intensity),1.);
      }`
  }))
}

// Multiple layers in one transform. Contacts and their light anchors rotate together.
export function brain(compact:boolean) {
  const group=new T.Group(),outer=new T.Group(),fibres=new T.Group(),hardware=new T.Group()
  const time={value:0},opacity={value:1},signal={value:0},activity={value:Array<number>(groups).fill(0)}
  const metal=brainMetal(time,opacity,signal)
  const ribbons:T.Vector3[][]=[],tracts:T.Vector3[][]=[],neurons:T.Vector3[]=[],pads:T.Vector3[]=[],contacts:number[][]=[]
  for(const side of [-1,1]){
    const topology=shell((u,v)=>cortex(u,v,side),compact?142:194,compact?154:226)
    outer.add(new T.Mesh(topology,metal))
    outer.add(new T.Mesh(shell((u,v)=>{
      const q=cos(u)*.32,r=sin(u)*(.98+.035*cos(u*49))
      return point(.68+q*.4+.36*r*cos(v),-.405+q-.058*cos(v),side*(.24+.24*r*sin(v)))
    },132,54),metal))
    // Fine parallel conductors following the folds of each hemisphere.
    for(let i=0;i<76;i++){
      const start=.17+i*.27%1.16
      const v=i*2.39996
      const cable=Array.from({length:96},(_,j)=>{
        const k=j/95
        return cortex(start+k*1.44,v+.163*sin(k*8+i)+k*1.12,side,.011)
      })
      ribbons.push(cable)
    }
    // A multiwire tract descends from both hemispheres into the stem.
    for(let i=0;i<48;i++){
      const theta=2*PI*i/48
      tracts.push(Array.from({length:52},(_,j)=>{
        const f=j/51
        return point(.06+.36*f-.07*f*f+.115*cos(theta+f*1.6),.11-1.05*f,.135*side*(1-f)+.112*sin(theta+f*1.6))
      }))
    }
  }
  const stem=new T.CatmullRomCurve3([point(.06,.08,0),point(.2,-.31,0),point(.32,-.61,0),point(.346,-.94,0)])
  outer.add(new T.Mesh(new T.TubeGeometry(stem,48,.105,30),metal))
  const cellPaths:T.Vector3[][]=[]
  // Each of the 96 terminals receives one of the six model signal channels.
  for(let i=0;i<groups*perGroup;i++){
    const side=Math.floor(i/groups)%2===0?1:-1
    const pool=i%groups
    const section=Math.floor(i/(2*groups))
    const u=.41+.455*pool+.155*sin(section*2.4)
    const v=.31+.313*section+.2*cos(i*.91)
    const neuron=cortex(u,v,side,-.13)
    neurons.push(neuron)
    const pad=cortex(u,v,side,.012)
    pads.push(pad)
    contacts.push([u,v,side])
    const relay=point(.18*cos(i*1.7),.15+.23*sin(i*2.4),.085*side)
    const path=new T.CatmullRomCurve3([neuron,neuron.clone().multiplyScalar(.74).add(point(.08,.12,0)),relay,point(.173,-.26,.08*side)])
    for(let w=0;w<3;w++)cellPaths.push(path.getPoints(34).map((p,j)=>p.add(point(.021*w*cos(i+j*.21),.01*w,.02*w*sin(i+j*.17)))))
    if(i%6!==0)cellPaths.push(new T.CatmullRomCurve3([neurons[i-1],point(neuron.x-.2,neuron.y*.89,neuron.z*.68),neuron]).getPoints(19))
  }
  hardware.add(arrays(contacts,activity),sparks(pads,time,activity,compact?45:87))
  outer.add(circuit(ribbons,time,signal,1.52))
  fibres.add(circuit(cellPaths,time,signal,.71),sparks(neurons,time,activity,compact?27:42))
  group.add(outer,fibres,hardware,circuit(tracts,time,signal,.58))
  return {group,update:(seconds:number,levels:number[],layer:number)=>{
    time.value=seconds
    for(let i=0;i<groups;i++)activity.value[i]=levels[i]
    signal.value=.29+Math.max(...activity.value)
    opacity.value=layer===0?1:layer===1?.055:.22
    metal.depthWrite=layer===0
    hardware.visible=layer!==1
    fibres.visible=layer!==0
  }}
}
