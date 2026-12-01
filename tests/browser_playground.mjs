// SPDX-License-Identifier: AGPL-3.0-only
// Real browser acceptance against a separately served, built playground.
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
import assert from 'node:assert/strict';
const origin=new URL(process.argv[2]).origin;
const args=['--enable-features=Vulkan','--use-angle=gl','--disable-background-networking'];
if(process.env.TEST_WEBGPU_SOFTWARE==='1')args.push('--enable-unsafe-webgpu');
const browser=await chromium.launch({channel:'msedge',headless:true,args});
try {
 const ctx=await browser.newContext({locale:'zh-CN',viewport:{width:1440,height:1000}});
 const page=await ctx.newPage();const errs=[],external=[];
 page.on('pageerror',e=>errs.push(String(e)));
 page.on('console',m=>{if(m.type()==='error'&&!/favicon.ico/.test(m.text()))errs.push(m.text());});
 page.on('response',r=>{if(r.url().startsWith(origin+'/')&&r.status()>=400&&!r.url().endsWith('/favicon.ico'))errs.push(r.status()+' '+r.url());});
 await ctx.route('**/*',r=>{if(r.request().url().startsWith(origin+'/'))return r.continue();external.push(r.request().url());return r.abort();});
 await page.goto(origin+'/',{waitUntil:'networkidle'});await page.waitForFunction(()=>!document.querySelector('#run').disabled);
 const caps=await page.evaluate(async()=>{const api=await import('/runtime/index.js');return api.probeCapabilities();});console.log('GPU',JSON.stringify(caps));
 assert.equal(caps.webgl2.supported,true,'WebGL2 required in hardware check');
 const backends=caps.webgpu.supported?['webgpu','webgl2']:['webgl2'];
 for(const backend of backends)for(const task of ['interp','sr'])for(const preset of ['lite','std']){
   await page.selectOption('#task',task);await page.selectOption('#preset',preset);await page.selectOption('#backend',backend);
   await page.click('#run');
   await page.waitForFunction(()=>!document.querySelector('#run').disabled,null,{timeout:90000});
   const result=await page.evaluate(()=>{
      const c=document.querySelector('#result'),p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
      let sum=0,min=255,max=0;for(let i=0;i<p.length;i+=4){sum+=p[i]+p[i+1]+p[i+2];min=Math.min(min,p[i],p[i+1],p[i+2]);max=Math.max(max,p[i],p[i+1],p[i+2]);}
      return {visible:!c.hidden,width:c.width,height:c.height,backend:document.querySelector('#actual').textContent,model:document.querySelector('#model').textContent,ms:document.querySelector('#duration').textContent,status:document.querySelector('#status').textContent,min,max,sum};
   });
   console.log(JSON.stringify({backend,task,preset,result}));assert.equal(result.visible,true,result.status);assert.equal(result.backend,backend);assert.equal(result.width,task==='sr'?384:192);assert.equal(result.height,task==='sr'?256:128);assert.ok(result.max-result.min>15&&result.sum>0);
 }
 if(!caps.webgpu.supported){
   await page.selectOption('#backend','webgpu');await page.click('#run');await page.waitForFunction(()=>!document.querySelector('#run').disabled,null,{timeout:30000});assert.equal(await page.locator('#result').isVisible(),false);assert.equal(await page.locator('#status').getAttribute('data-error'),'true');console.log('Unsupported explicit WebGPU: correct error');
 }
 await page.selectOption('#backend','auto');await page.click('#run');await page.waitForFunction(()=>!document.querySelector('#run').disabled,null,{timeout:90000});assert.equal(await page.locator('#result').isVisible(),true);console.log('Automatic backend',await page.locator('#actual').textContent());
 // Import a local PNG, verify the result becomes stale and save the new actual output.
 const sample=await page.locator('#a').screenshot({type:'png'});
 await page.locator('#file-a').setInputFiles({name:'local-sample.png',mimeType:'image/png',buffer:sample});
 await page.waitForFunction(()=>!document.querySelector('#run').disabled);
 assert.equal(await page.locator('#result').isVisible(),false);
 assert.equal(await page.locator('#download').isDisabled(),true);
 await page.selectOption('#backend','webgl2');await page.click('#run');
 await page.waitForFunction(()=>!document.querySelector('#run').disabled,null,{timeout:90000});
 const downloadPromise=page.waitForEvent('download');await page.click('#download');
 const download=await downloadPromise;assert.equal(download.suggestedFilename(),'frameflow-output.png');
 assert.equal(await download.failure(),null);
 await page.click('#lang');assert.equal(await page.locator('html').getAttribute('lang'),'en');
 for(const width of [1440,1024,768,390,320]){await page.setViewportSize({width,height:900});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'overflow '+width);}
 await page.setViewportSize({width:1440,height:1000});if(process.argv[3])await page.screenshot({path:process.argv[3]});
 console.log('External requests',JSON.stringify(external));console.log('Browser errors',JSON.stringify(errs.slice(0,12)));assert.equal(external.length,0);assert.equal(errs.length,0);
}finally{await browser.close();}
