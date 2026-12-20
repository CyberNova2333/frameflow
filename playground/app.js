// SPDX-License-Identifier: AGPL-3.0-only
// Additional Terms: see LICENSE-ADDITIONAL_TERMS-zh-CN.md
import { createFrameFlow, loadModelFromUrl, probeCapabilities } from './runtime/index.js';

const $ = (id) => document.getElementById(id);
const text = {
 zh: {docs:'项目文档',title:'在浏览器中体验 AI 图像推理',intro:'当前提供正式发布的 GameSR 2× 超分权重；GameFI 插帧权重已暂停流通。选择 GPU 后端，比较真实输出。输入图片只在当前浏览器处理。',local:'本地推理 · 不上传图片',settings:'推理设置',task:'任务',interp:'GameFI · 中间帧',sr:'GameSR · 2× 超分',preset:'模型',backend:'GPU 后端',auto:'自动选择',resolution:'输入分辨率',position:'中间帧位置',run:'运行推理',reset:'恢复原创样例',probe:'检测 GPU 支持',note:'单次推理演示；GameFI 插帧已暂停流通，不包含实时视频处理或 CPU/WASM 推理后备。',comparison:'画面对比',choose:'导入图片',result:'AI 输出',save:'保存 PNG',placeholder:'运行推理后显示实际 GPU 输出',actual:'实际后端',model:'实际模型',duration:'本次推理及回读',outputsize:'输出尺寸',method:'超分对比浏览器双线性放大与模型的 2× 输出。输入按比例适配所选分辨率。',licenses:'模型与许可',licensecopy:'模型来自固定的公开 Release，构建时校验 SHA-256；各模型均提供许可、数据溯源与发布地址。',source:'对应源码',terms:'附加条款',assets:'资产清单',manifest:'发布清单',a:'输入 A',b:'输入 B',baseline:'双线性 2×',ready:'选择设置并运行推理。',loading:'正在初始化 GPU 和模型…',running:'正在执行模型推理…',done:'推理完成（包含一次结果回读，不代表实时 FPS）。',error:'无法完成：',imageError:'请选择不超过 12 MiB 的 PNG、JPEG 或 WebP 图片，且像素尺寸不超过 4096 × 4096。',sourceRelease:'发布',provenance:'数据溯源',license:'许可',probing:'正在检测 GPU…',unsupported:'不支持可用的 GPU 后端。',supported:'可用后端：',invalid:'设置或输入已变更，请重新运行。'},
 en: {docs:'Documentation',title:'Run AI image inference in your browser',intro:'Released GameSR 2× upscaling weights are available; GameFI interpolation weights are suspended from distribution. Select a GPU backend and compare actual results. Your images stay in this browser.',local:'Local inference · No image uploads',settings:'Inference settings',task:'Task',interp:'GameFI · Interpolation',sr:'GameSR · 2× upscale',preset:'Model',backend:'GPU backend',auto:'Automatic',resolution:'Input resolution',position:'Frame position',run:'Run inference',reset:'Reset original sample',probe:'Check GPU support',note:'Single-shot inference. GameFI interpolation is suspended; no live video pipeline or CPU/WASM inference fallback.',comparison:'Frame comparison',choose:'Import image',result:'AI output',save:'Save PNG',placeholder:'Run inference to see the actual GPU output',actual:'Actual backend',model:'Actual model',duration:'Inference + readback',outputsize:'Output size',method:'Upscaling compares browser bilinear enlargement with 2× model output. Inputs are fitted to the selected resolution.',licenses:'Models & licensing',licensecopy:'Models come from pinned public releases and are SHA-256 verified at build time. Original notices, provenance and release links are included.',source:'Corresponding source',terms:'Additional terms (Chinese)',assets:'Asset inventory',manifest:'Publication manifest',a:'Input A',b:'Input B',baseline:'Bilinear 2×',ready:'Choose settings and run inference.',loading:'Initializing GPU and model…',running:'Running model inference…',done:'Inference complete (includes one readback; not a real-time FPS measurement).',error:'Unable to complete: ',imageError:'Choose a PNG, JPEG or WebP up to 12 MiB and at most 4096 × 4096 pixels.',sourceRelease:'Release',provenance:'Provenance',license:'License',probing:'Checking GPU…',unsupported:'No supported GPU backend is available.',supported:'Supported backends: ',invalid:'Settings or input changed. Run inference again.'}
};
let lang = navigator.language.startsWith('zh') ? 'zh' : 'en';
try { lang = localStorage.getItem('frameflow-playground-lang') === 'zh' ? 'zh' : localStorage.getItem('frameflow-playground-lang') === 'en' ? 'en' : lang; } catch {}
const t = (key) => text[lang][key];
let info, busy = false, hasResult = false, statusKey = 'ready', statusDetail = '', statusError = false;
let imported = [null,null];
const controls = ['task','preset','backend','resolution','time','run','reset','probe','file-a','file-b'];
const supportedFormats = new Set(['image/png','image/jpeg','image/webp']);
const dimensions = () => $('resolution').value.split('x').map(Number);
const task = () => $('task').value;
const context = canvas => canvas.getContext('2d', {alpha:false});
function status(key, detail='', error=false) {
  statusKey = key; statusDetail = detail; statusError = error;
  $('status').textContent = t(key) + detail;
  $('status').dataset.error = String(error);
}
function setBusy(value) {
  busy = value;
  controls.forEach(id => $(id).disabled = value);
  $('download').disabled = value || !hasResult;
}
function setLanguage() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.querySelectorAll('[data-i18n]').forEach(e => e.textContent = t(e.dataset.i18n));
  $('lang').textContent = lang === 'zh' ? 'EN' : '中文';
  $('docs-link').href = 'https://docs.cbnv.me/frameflow/' + (lang === 'en' ? 'en/' : '');
  $('input-a-title').textContent = t('a');
  $('input-b-title').textContent = t(task() === 'sr' ? 'baseline' : 'b');
  status(statusKey,statusDetail,statusError);
  renderModelLinks();
}
function fit(canvas, image, width, height) {
  canvas.width=width; canvas.height=height;
  const ctx=context(canvas);ctx.fillStyle='#13253a';ctx.fillRect(0,0,width,height);
  const scale=Math.min(width/image.width,height/image.height);
  const w=Math.max(1,Math.round(image.width*scale)), h=Math.max(1,Math.round(image.height*scale));
  ctx.imageSmoothingEnabled=true;
  ctx.drawImage(image,Math.floor((width-w)/2),Math.floor((height-h)/2),w,h);
}
function drawSample(canvas, width, height, frame) {
  canvas.width=width;canvas.height=height;
  const c=context(canvas);
  c.save();c.scale(width/192,height/128);
  c.fillStyle='#142b48';c.fillRect(0,0,192,128);
  for(let y=0;y<80;y+=1){c.fillStyle='rgb('+[20+Math.floor(y*.27),43+Math.floor(y*.37),72+Math.floor(y*.6)].join(',')+')';c.fillRect(0,y,192,1);}
  c.fillStyle='#e2d19a';c.beginPath();c.arc(145,28,11,0,Math.PI*2);c.fill();
  c.fillStyle='#274866';c.beginPath();c.moveTo(0,68);c.lineTo(36,38);c.lineTo(65,65);c.lineTo(94,42);c.lineTo(138,76);c.lineTo(192,48);c.lineTo(192,95);c.lineTo(0,95);c.fill();
  c.fillStyle='#1e354b';c.fillRect(0,86,192,42);
  c.strokeStyle='#426882';c.lineWidth=.65;
  for(let y=90;y<=128;y+=8){c.beginPath();c.moveTo(0,y);c.lineTo(192,y);c.stroke();}
  for(let x=-100;x<=300;x+=22){c.beginPath();c.moveTo(96,83);c.lineTo(x,128);c.stroke();}
  const x=frame===0?48:96;
  c.fillStyle='#070e1a';c.fillRect(x+2,101,46,7);
  c.fillStyle='#f5b655';c.fillRect(x,86,46,14);
  c.fillStyle='#d8e9f7';c.fillRect(x+8,78,26,8);
  c.fillStyle='#367dc0';c.fillRect(x+12,80,18,5);
  c.fillStyle='#f1f4fa';c.fillRect(x+36,89,10,5);
  c.fillStyle='#f36f61';c.fillRect(x,89,5,5);
  c.fillStyle='#91b5d5';c.font='7px monospace';c.fillText('FRAMEFLOW',8,13);
  c.restore();
}
function clearResult(message='invalid') {
  hasResult=false;$('result').hidden=true;$('placeholder').hidden=false;$('download').disabled=true;
  for (const id of ['actual','model','duration','outputsize']) $(id).textContent='—';
  status(message);
}
function redraw() {
  const [w,h]=dimensions();
  document.querySelector('.frames').style.setProperty('--aspect',w+'/'+h);
  $('dimensions').textContent=w+' × '+h;
  if(imported[0]) fit($('a'),imported[0],w,h); else drawSample($('a'),w,h,0);
  const isSr=task()==='sr';
  $('input-b-title').textContent=t(isSr?'baseline':'b');
  $('file-b-label').hidden=isSr;$('time-control').hidden=isSr;
  if(isSr) {
    $('b').width=w*2;$('b').height=h*2;
    const ctx=context($('b'));ctx.imageSmoothingEnabled=true;ctx.drawImage($('a'),0,0,w*2,h*2);
  } else if(imported[1]) fit($('b'),imported[1],w,h);else drawSample($('b'),w,h,1);
  clearResult();
}
async function readFile(file,index) {
  if(!file||busy)return;
  if(!supportedFormats.has(file.type)||file.size>12*1024*1024){status('imageError','',true);return;}
  setBusy(true);
  let bitmap;
  try {
    bitmap=await createImageBitmap(file);
    if(bitmap.width<1||bitmap.height<1||bitmap.width>4096||bitmap.height>4096)throw Error('image size');
    const c=document.createElement('canvas');
    // Keep only a bounded decoded copy, never the original file or an external URL.
    const scale=Math.min(1,480/bitmap.width,480/bitmap.height);
    c.width=Math.max(1,Math.round(bitmap.width*scale));c.height=Math.max(1,Math.round(bitmap.height*scale));
    context(c).drawImage(bitmap,0,0,c.width,c.height);imported[index]=c;redraw();
  } catch { status('imageError','',true); }
  finally {bitmap?.close();setBusy(false);}
}
function bytes(canvas){return new Uint8Array(context(canvas).getImageData(0,0,canvas.width,canvas.height).data);}
function release(resource){try{resource?.destroy();}catch{/* keep cleanup independent */}}
async function run() {
  if(busy||!info)return;
  clearResult('loading');setBusy(true);
  let engine,model,session;
  try {
    const [w,h]=dimensions(), isSr=task()==='sr', preset=$('preset').value;
    const key=isSr?'gamesr-sr_'+preset:'gamefi-'+preset;
    const entry=info.models.find(e=>e.id===key);
    if(!entry)throw Error('model lock');
    engine=await createFrameFlow({backend:$('backend').value});
    model=await loadModelFromUrl(engine,'/models/'+key);
    const modelInfo=model.info();
    if(modelInfo.name!==entry.label||modelInfo.task!==entry.task)throw Error('model identity mismatch');
    session=engine.createSession(model,isSr?{width:w,height:h}:{width:w,height:h,internal:'frame',k:modelInfo.defaultK,stillGuard:true,sampling:'bilinear'});
    status('running');
    const start=performance.now();
    session.pushFrame(0,bytes($('a')));
    if(isSr) session.upscale(0,0);
    else {session.pushFrame(1,bytes($('b')));session.pair(0,1);session.mid(Number($('time').value),0);}
    await session.finish();
    const rgba=await session.readRgba(0);
    const elapsed=performance.now()-start;
    const ow=isSr?w*2:w,oh=isSr?h*2:h;
    if(rgba.length!==ow*oh*4)throw Error('unexpected output length');
    const out=$('result');out.width=ow;out.height=oh;
    const pixels=new Uint8ClampedArray(rgba);
    for(let i=3;i<pixels.length;i+=4)pixels[i]=255;
    context(out).putImageData(new ImageData(pixels,ow,oh),0,0);
    out.hidden=false;$('placeholder').hidden=true;hasResult=true;
    $('actual').textContent=engine.backend;
    $('model').textContent=modelInfo.name;
    $('duration').textContent=elapsed.toFixed(1)+' ms';
    $('outputsize').textContent=ow+' × '+oh;
    status('done');
  }catch(e){status('error',String(e?.message??e),true);}
  finally{release(session);release(model);release(engine);setBusy(false);}
}
async function probe(){
  if(busy)return;setBusy(true);status('probing');
  try {
    const result=await probeCapabilities();
    const list=[result.webgpu.supported?'WebGPU':null,result.webgl2.supported?'WebGL2':null].filter(Boolean);
    status(list.length?'supported':'unsupported',list.join(', '),!list.length);
  }catch(e){status('error',String(e?.message??e),true);}finally{setBusy(false);}
}
function renderModelLinks(){
  if(!info)return;
  $('model-links').replaceChildren(...info.models.map(entry=>{
    const wrap=document.createElement('div'), name=document.createElement('strong');name.textContent=entry.label;wrap.append(name);
    for(const [label,href] of [[t('sourceRelease'),'https://github.com/CyberNova2333/frameflow/releases/tag/'+entry.tag],[t('provenance'),'/models/'+entry.id+'/DATA_PROVENANCE.json'],[t('license'),'/models/'+entry.id+'/ASSETS_LICENSES.md.txt']]){
      const a=document.createElement('a');a.textContent=label;a.href=href;wrap.append(a);
    }return wrap;
  }));
}
$('lang').addEventListener('click',()=>{lang=lang==='zh'?'en':'zh';try{localStorage.setItem('frameflow-playground-lang',lang);}catch{}setLanguage();});
for(const id of ['task','resolution'])$(id).addEventListener('change',redraw);
for(const id of ['preset','backend'])$(id).addEventListener('change',()=>clearResult());
$('time').addEventListener('input',()=>{$('time-value').textContent=Number($('time').value).toFixed(2);clearResult();});
for(const [index,id] of ['file-a','file-b'].entries())$(id).addEventListener('change',async e=>{await readFile(e.target.files?.[0],index);e.target.value='';});
$('reset').addEventListener('click',()=>{imported=[null,null];redraw();});
$('run').addEventListener('click',run);$('probe').addEventListener('click',probe);
$('download').addEventListener('click',()=>{if(!hasResult||busy)return;$('result').toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='frameflow-output.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);},'image/png');});
setLanguage();redraw();setBusy(true);
try {
  const response=await fetch('/demo-info.json',{cache:'no-cache'});
  if(!response.ok)throw Error('publication manifest unavailable');
  info=await response.json();
  if(info.schema!==1||!Array.isArray(info.models)||info.models.length!==2||!info.models.every(e=>e.task==='sr'))throw Error('invalid publication manifest');
  if(info.sourceCommit&&/^[a-f0-9]{40}$/.test(info.sourceCommit))$('source-link').href='https://github.com/CyberNova2333/frameflow/tree/'+info.sourceCommit;
  renderModelLinks();status('ready');
} catch(e) {info=null;status('error',String(e?.message??e),true);}
finally {setBusy(false);if(!info)$('run').disabled=true;}
