// NODE_PATH may point to an existing Playwright installation.
import { createRequire } from 'node:module'
import assert from 'node:assert/strict'
const {chromium}=createRequire(import.meta.url)('playwright')
if(!process.argv[2])throw new Error('Pass the public build URL and optionally the local operator URL')
const root=new URL(process.argv[2])
const browser=await chromium.launch()
const errors=[]
async function pageFor(phone,privileged=false){
  const viewport=phone?{width:390,height:844}:{width:1440,height:900}
  const p=await browser.newPage({viewport,hasTouch:phone,isMobile:phone,reducedMotion:'reduce'})
  p.on('pageerror',e=>errors.push(e.message))
  p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,300))})
  p.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url()])})
  p.on('request',r=>{
    const u=new URL(r.url())
    if(!privileged&&(u.origin!==root.origin||u.pathname.startsWith('/api/')))errors.push(r.url())
  })
  await p.goto(privileged?process.argv[3]:root.href)
  await p.locator('canvas[data-ready=true]').waitFor()
  await p.evaluate(()=>document.fonts.ready)
  return p
}
async function check(phone){
  const p=await pageFor(phone)
  const activate=locator=>phone?locator.tap():locator.click()
  const canvas=await p.locator('canvas').elementHandle()
  const layers=p.locator('.layers button')
  assert.equal(await layers.count(),3)
  const picture=async()=>{
    // Leave canvas overlays to avoid comparing control hover transitions.
    if(phone)await p.touchscreen.tap(2,2)
    else await p.mouse.move(1,1)
    await p.waitForTimeout(300)
    await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
    return p.locator('canvas').screenshot()
  }
  const initial=await picture()
  assert.ok(initial.equals(await picture()))
  for(const k of [1,2]){
    await activate(layers.nth(k))
    assert.equal(await layers.nth(k).getAttribute('aria-pressed'),'true')
    assert.ok(!initial.equals(await picture()))
  }
  await activate(layers.first())
  await p.locator('canvas').focus()
  await p.keyboard.press('ArrowRight')
  assert.ok(!initial.equals(await picture()))
  await activate(p.locator('.orbit button').nth(1))
  assert.ok(initial.equals(await picture()))
  const seek=p.locator('.scope input')
  await seek.fill('64')
  assert.equal(await p.locator('.run b').textContent(),'064')
  const toggle=p.locator('.run button')
  await activate(toggle)
  await p.waitForFunction(()=>document.querySelector('.run b').textContent!=='064')
  await activate(toggle)
  const modes=p.locator('.channels a')
  for(let i=0;i<6;i++){
    await activate(modes.nth(i))
    const name=await modes.nth(i).locator('span').textContent()
    await p.waitForFunction(expected=>document.querySelector('.settings h2').textContent===expected,name)
    const before=await p.locator('.metrics').innerText()
    if(i===2){
      const cells=p.locator('.bits button')
      assert.equal(await cells.count(),25)
      await activate(cells.first())
      assert.match(await p.locator('.verdict').innerText(),/один/)
      await activate(cells.nth(1))
      assert.match(await p.locator('.verdict').innerText(),/несовместимы/)
    }else{
      const input=p.locator('.control input').first()
      await input.fill('0')
      if(i===3)await p.locator('.control input').last().fill('0')
    }
    assert.notEqual(await p.locator('.metrics').innerText(),before)
    await activate(p.locator('.eyeline button'))
    assert.equal(await p.locator('.metrics').innerText(),before)
    await activate(p.locator('.explain'))
    await p.locator('dialog[open]').waitFor()
    await p.keyboard.press('Escape')
    await p.locator('dialog[open]').waitFor({state:'detached'})
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
    assert.ok(await canvas.evaluate(c=>c===document.querySelector('canvas')&&!c.getContext('webgl2').isContextLost()))
  }
  await activate(p.locator('.language'))
  await p.locator('html[lang="en"] canvas[data-ready=true]').waitFor()
  assert.equal(await p.locator('.settings h2').innerText(),'Adaptation')
  assert.equal(await p.locator('.portal').getAttribute('href'),'/en/magicbrain/')
  assert.equal(await p.locator('h1').innerText(),'Machine Artificial General Intelligence Core Neurointerface')
  assert.equal(await p.locator('.actions button').count(),1)
  const [download]=await Promise.all([p.waitForEvent('download'),activate(p.locator('[download]'))])
  assert.equal(download.suggestedFilename(),'source.tar.gz')
  assert.equal(await download.failure(),null)
  await p.close()
  assert.deepEqual(errors,[])
  console.log(phone?'Mobile':'Desktop','WebGL, layers, rotation, playback, six modes, metrics, RU/EN, source OK')
}
try{
  await check(false)
  await check(true)
  if(process.argv[3]){
    const p=await pageFor(false,true)
    const models=p.waitForResponse(res=>res.url().includes('/api/v1/models/?'))
    const stats=p.waitForResponse(res=>res.url().endsWith('/api/v1/runtime/stats'))
    await p.getByText('API',{exact:true}).click()
    assert.equal((await stats).status(),200)
    assert.equal((await models).status(),200)
    await p.locator('.runtime .pulse').filter({hasText:'online'}).waitFor()
    assert.equal(await p.locator('.runtime .error').count(),0)
    await p.close()
    assert.deepEqual(errors,[])
    console.log('Operator view reads real registry and runtime')
  }
}finally{await browser.close()}
