/* Run by test_web_default_image.py with Node; no server or browser required. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const {test,after}=require('node:test');
const {File}=require('node:buffer');
const source=fs.readFileSync(path.join(__dirname,'../seethrough/web/static/index.js'),'utf8');
const multipart=[];
function deferred(){let resolve,reject;const promise=new Promise((yes,no)=>{resolve=yes;reject=no});return {promise,resolve,reject}}
async function settle(){await new Promise(resolve=>setImmediate(resolve))}
class Element{
  constructor(tag='div'){this.tagName=tag;this.children=[];this.listeners={};this.textContent='';this.value='';this.files=[];this.checked=false;this.disabled=false;this.classes=new Set();this.classList={add:x=>this.classes.add(x),remove:x=>this.classes.delete(x)}}
  addEventListener(type,listener){this.listeners[type]=listener}
  emit(type,event={}){return this.listeners[type]?.({preventDefault(){},...event})}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  querySelector(){return null}
  querySelectorAll(){return []}
  contains(element){return this===element||this.children.includes(element)}
  set innerHTML(value){assert.equal(this.id,'jobs','File previews must use safe DOM/textContent');this.html=value}
}
function delayedCache(){
  const read={};
  const saved=[];
  const db={transaction(storeName,mode){
    if(mode==='readonly')return {objectStore:()=>({getAll:()=>read})};
    const tx={objectStore:()=>({clear(){saved.length=0},put(file,i){saved[i]=file}})};
    queueMicrotask(()=>tx.oncomplete());
    return tx;
  }};
  const indexedDB={open(){
    const req={result:db};
    queueMicrotask(()=>req.onsuccess());
    return req;
  }};
  return {indexedDB,saved,finish(files){read.result=files;read.onsuccess()}};
}
const ALL_REPOS=['seethroughv0.0.2_layerdiff3d','seethroughv0.0.1_marigold',
  'seethroughv0.0.2_layerdiff3d_nf4','seethroughv0.0.1_marigold_nf4'];
function envPayload(overrides={}){
  return {
    python:{version:'3.12.9',executable:'C:\\proj\\.venv\\Scripts\\python.exe',venv:true},
    cuda:{available:true,gpu:'NVIDIA GeForce RTX 5080',torch:'2.10.0+cu130',error:null},
    model:{dir:'D:\\models\\SeeThrough',origin:'环境变量 SEETHROUGH_MODEL_DIR',source:'auto',
      repos:Object.fromEntries(ALL_REPOS.map(n=>[n,true])),nf4_ready:true,bf16_ready:true,recommended_nf4:true},
    ...overrides,
  };
}
function page(initial={name:'官方示例.png',url:'/api/default-image'},indexedDB,controlOverrides={}){
  const ids=['jobs','files','image-input','input-previews','fcount','go','default-image-data',
    'env',
    'importbtn','import-input','examples-row','clear-sel',
    'resolution','res_up','res_down','resolution_depth','steps','seed','attention',
    'activation_chunk_size','vram_limit_gb',
    'nf4','low_vram','vae_on_cpu','frame_microbatch','lr_split','hair_split','no_stage_offload','vram_trace'];
  const elements=Object.fromEntries(ids.map(id=>{const e=new Element();e.id=id;return [id,e]}));
  elements['default-image-data'].textContent=JSON.stringify(initial);
  for(const [id,value] of Object.entries({resolution:'1536',resolution_depth:'768',steps:'30',seed:'42',attention:'auto',activation_chunk_size:'1024'}))elements[id].value=value;
  const download=deferred(),body=deferred(),window=new Element();
  const created=[],revoked=[],requests=[],alerts=[],submissions=[],imports=[];
  const controls={submitOK:true,submitError:false,submitGate:null,examples:new Map(),
    env:envPayload(),envFail:false,envSlow:null,...controlOverrides};
  const context={document:{getElementById:id=>elements[id],createElement:tag=>new Element(tag)},window,indexedDB,
    File,FormData,console,alert:message=>alerts.push(message),setInterval:()=>0,
    URL:{createObjectURL:file=>{const url='blob:'+created.length;created.push({url,file});return url},revokeObjectURL:url=>revoked.push(url)},
    fetch:async(url,options)=>{
      requests.push(url);
      if(url==='/api/state')return {json:async()=>({jobs:[],worker_broken:false})};
      if(url==='/api/env'){
        if(controls.envFail)throw Error('offline');
        if(controls.envSlow)return controls.envSlow.promise;
        return {ok:true,json:async()=>controls.env};
      }
      if(url==='/api/default-image')return download.promise;
      if(url==='/api/submit'){
        assert.equal(options.method,'POST');
        assert(options.body instanceof FormData);
        const request=new Request('http://localhost/api/submit',options);
        submissions.push({form:options.body,request});
        if(controls.submitGate)await controls.submitGate.promise;
        if(controls.submitError)throw Error('offline');
        return {ok:controls.submitOK,json:async()=>({error:'rejected'})};
      }
      if(url==='/api/import'){
        assert.equal(options.method,'POST');
        assert(options.body instanceof FormData);
        imports.push({form:options.body});
        return {ok:true,json:async()=>({id:'imp-1'})};
      }
      if(url.startsWith('/examples/')){
        assert.equal(options,undefined);
        if(controls.examples.has(url))return controls.examples.get(url).promise;
        return {ok:true,blob:async()=>new Blob(['example bytes'],{type:'image/png'})};
      }
      throw Error('Unexpected request '+url);
    }};
  vm.runInNewContext(source,context,{filename:'index.js'});
  return {elements,window,created,revoked,requests,alerts,submissions,imports,controls,context,
    headers:()=>download.resolve({ok:true,blob:()=>body.promise}),
    body:bytes=>body.resolve(new Blob([bytes],{type:'image/png'})),
    unavailable:()=>download.resolve({ok:false}),
    offline:()=>download.reject(Error('offline')),
    pick:files=>elements.files.emit('change',{target:{files}}),
    drop:files=>elements['image-input'].emit('drop',{dataTransfer:{files}}),
    submit:()=>elements.go.onclick()};
}
function names(p){return p.elements['input-previews'].children.map(e=>e.children[1].textContent)}
async function capture(p,expected,expectedFlags={}){
  const {form,request}=p.submissions.at(-1);
  const files=form.getAll('files');
  assert.deepEqual(files.map(f=>f.name),expected.map(f=>f.name));
  for(let i=0;i<files.length;i++)assert.equal(await files[i].text(),expected[i].bytes);
  assert.equal(form.get('resolution'),'1536');
  // 记忆开关缺省为关:聚合契约(test_web_default_image)要求每条 capture 都带这三个标志
  const flags={low_vram:false,vae_on_cpu:false,frame_microbatch:false,...expectedFlags};
  for(const [name,enabled] of Object.entries(flags))assert.equal(form.get(name),enabled?'1':'0');
  multipart.push({contentType:request.headers.get('content-type'),body:Buffer.from(await request.arrayBuffer()).toString('base64'),expected,expectedFlags:flags});
}

test('downloaded default File is previewed and sent as real multipart; success retains it',async()=>{
  const p=page();p.headers();p.body('official image bytes');await settle();
  assert.deepEqual(names(p),['官方示例.png']);
  assert.equal(p.elements.files.files.length,0,'Default does not rely on native input.files');
  assert(p.created[0].file instanceof File);
  await p.submit();
  await capture(p,[{name:'官方示例.png',bytes:'official image bytes'}]);
  assert.deepEqual(names(p),['官方示例.png']);
  assert.equal(p.revoked.length,0);
});

for(const [low_vram,vae_on_cpu,frame_microbatch] of [[true,false,false],[false,true,false],[true,true,false],[true,false,true],[true,true,true]]){
  test(`memory flags low_vram=${low_vram} vae_on_cpu=${vae_on_cpu} frame_microbatch=${frame_microbatch} reach multipart`,async()=>{
    const p=page(null);await settle();p.pick([new File(['memory mode'],'memory.png')]);
    p.elements.low_vram.checked=low_vram;
    p.elements.vae_on_cpu.checked=vae_on_cpu;
    p.elements.frame_microbatch.checked=frame_microbatch;
    await p.submit();
    await capture(p,[{name:'memory.png',bytes:'memory mode'}],{low_vram,vae_on_cpu,frame_microbatch});
  });
}

for(const [lr_split,hair_split] of [[true,false],[false,true],[true,true]]){
  test(`split flags lr_split=${lr_split} hair_split=${hair_split} reach multipart`,async()=>{
    const p=page(null);await settle();p.pick([new File(['split'],'split.png')]);
    p.elements.lr_split.checked=lr_split;
    p.elements.hair_split.checked=hair_split;
    await p.submit();
    await capture(p,[{name:'split.png',bytes:'split'}],
      {lr_split,hair_split,low_vram:false,vae_on_cpu:false,frame_microbatch:false});
  });
}

test('submit multipart carries no export/upscaler fields (on-demand export moved to viewer)',async()=>{
  const p=page(null);await settle();p.pick([new File(['sr'],'sr.png')]);
  await p.submit();
  await capture(p,[{name:'sr.png',bytes:'sr'}]);
  const form=p.submissions.at(-1).form;
  assert.equal(form.get('export_size'),null);
  assert.equal(form.get('upscaler'),null);
});

test('resolution stepper moves in 128 steps within 768-2048 and submits the value',async()=>{
  const p=page(null);await settle();
  const sel=p.elements.resolution;
  sel.value='1536';
  sel.options=[{value:'768'},{value:'1024'},{value:'1280'},{value:'1536'},{value:'2048'}];
  sel.add=o=>{sel.options.push(o)};
  p.elements.res_down.onclick();
  assert.equal(sel.value,'1408');
  p.elements.res_down.onclick();
  assert.equal(sel.value,'1280');
  p.elements.res_up.onclick();
  p.elements.res_up.onclick();
  assert.equal(sel.value,'1536');
  p.elements.res_up.onclick();
  assert.equal(sel.value,'1664');
  for(let i=0;i<8;i++)p.elements.res_up.onclick();
  assert.equal(sel.value,'2048','上限钳制在 2048');
  for(let i=0;i<10;i++)p.elements.res_down.onclick();
  assert.equal(sel.value,'768','下限钳制在 768');
  for(let i=0;i<10;i++)p.elements.res_down.onclick();
  assert.equal(sel.value,'768');
  for(let i=0;i<6;i++)p.elements.res_up.onclick();
  assert.equal(sel.value,'1536');
  p.pick([new File(['r'],'r.png')]);
  await p.submit();
  await capture(p,[{name:'r.png',bytes:'r'}]);
});

test('import button posts the .stpx project file and restores the button label',async()=>{
  const p=page(null);await settle();
  const file=new File(['zip-bytes'],'proj.stpx');
  p.elements['import-input'].files=[file];
  p.elements['import-input'].emit('change');
  await settle();
  assert.equal(p.imports.length,1);
  const files=p.imports[0].form.getAll('project');
  assert.equal(files.length,1);
  assert.equal(files[0].name,'proj.stpx');
  assert.equal(await files[0].text(),'zip-bytes');
  assert.equal(p.elements.importbtn.textContent,'导入项目');
  assert.equal(p.elements['import-input'].value,'','input cleared for next pick');
});

test('import rejects non-project files without sending a request',async()=>{
  const p=page(null);await settle();
  const file=new File(['nope'],'notes.txt');
  p.elements['import-input'].files=[file];
  p.elements['import-input'].emit('change');
  await settle();
  assert.equal(p.imports.length,0);
  assert.deepEqual(p.alerts,['请选择项目文件(.stpx / .zip)']);
});

test('example thumbnail selects the official example as the input',async()=>{
  const p=page(null);await settle();
  assert.equal(p.elements['examples-row'].children.length,6,'examples/ 的六张示例图');
  p.elements['examples-row'].children[5].onclick();   // 鲸鱼娘
  await settle();
  assert.equal(p.elements.fcount.textContent,'已选 1 张');
  assert.deepEqual(names(p),['maid_whale_girl.png']);
  assert.ok(p.requests.includes('/examples/maid_whale_girl.png'));
  assert.equal(p.elements['clear-sel'].hidden,false);
  await p.submit();
  await capture(p,[{name:'maid_whale_girl.png',bytes:'example bytes'}]);
});

for(const staleResult of ['success','error'])test(`latest example survives an older ${staleResult} and a late default`,async()=>{
  const p=page();await settle();
  const slow=deferred();
  p.controls.examples.set('/examples/test_image.png',slow);
  const buttons=p.elements['examples-row'].children;
  const first=buttons[0].onclick();
  await buttons[1].onclick();
  if(staleResult==='success')slow.resolve({ok:true,blob:async()=>new Blob(['older'])});
  else slow.reject(Error('offline'));
  await first;
  p.headers();p.body('default');await settle();
  assert.deepEqual(names(p),['test_image1.png']);
  assert.deepEqual(p.alerts,[]);
  assert.equal(p.created.length,1);
  await p.submit();
  assert.equal(await p.submissions[0].form.get('files').text(),'example bytes');
});

for(const method of ['pick','clear'])test(`${method} wins while an example body is loading`,async()=>{
  const p=page(null);await settle();
  p.drop([new File(['initial'],'initial.png')]);
  const response=deferred(),body=deferred();
  p.controls.examples.set('/examples/test_image.png',response);
  const pending=p.elements['examples-row'].children[0].onclick();
  response.resolve({ok:true,blob:()=>body.promise});await settle();
  if(method==='pick')p.pick([new File(['manual'],'manual.png')]);
  else p.elements['clear-sel'].onclick();
  body.resolve(new Blob(['late']));await pending;
  assert.deepEqual(names(p),method==='pick'?['manual.png']:[]);
});

for(const method of ['drop','example','clear'])test(`a delayed IndexedDB read respects ${method}`,async()=>{
  const cache=delayedCache();
  const p=page(undefined,cache.indexedDB);await settle();
  let expected=[];
  if(method==='example'){
    await p.elements['examples-row'].children[0].onclick();
    expected=['test_image.png'];
  }else{
    p.drop([new File(['user'],'user.png')]);
    if(method==='clear')p.elements['clear-sel'].onclick();
    else expected=['user.png'];
  }
  cache.finish([new File(['cache'],'cache.png')]);await settle();
  assert.deepEqual(names(p),expected);
  assert.deepEqual(cache.saved.map(file=>file.name),expected);
  assert.ok(!p.requests.includes('/api/default-image'));
});

test('cached files take priority over the default on an untouched page',async()=>{
  const cache=delayedCache();
  const p=page(undefined,cache.indexedDB);await settle();
  cache.finish([new File(['cache'],'cache.png')]);await settle();
  assert.deepEqual(names(p),['cache.png']);
  assert.ok(!p.requests.includes('/api/default-image'));
});

test('env pill reports ready python/cuda/model state',async()=>{
  const p=page(null);await settle();
  const pill=p.elements.env;
  assert.match(pill.textContent,/Python 3\.12\.9 \(\.venv\)/);
  assert.match(pill.textContent,/CUDA ✓ NVIDIA GeForce RTX 5080/);
  assert.match(pill.textContent,/模型 NF4 就绪/);
  assert.ok(pill.classes.has('ok'),'全就绪时是绿色 ok 态');
  assert.match(pill.title,/D:\\models\\SeeThrough/);
  assert.match(pill.title,/source|来源 auto/);
  assert.ok(p.requests.includes('/api/env'));
});

test('env pill warns with missing-repo detail when the recommended pair is incomplete',async()=>{
  const p=page(null);
  p.controls.env=envPayload({model:{
    ...p.controls.env.model,
    repos:{'seethroughv0.0.2_layerdiff3d':false,'seethroughv0.0.1_marigold':false,
      'seethroughv0.0.2_layerdiff3d_nf4':true,'seethroughv0.0.1_marigold_nf4':false},
    nf4_ready:false,bf16_ready:false,recommended_nf4:true,
  }});
  await settle();
  const pill=p.elements.env;
  assert.match(pill.textContent,/模型 NF4 缺 1/);
  assert.ok(pill.classes.has('warn'));
  assert.match(pill.title,/download_models\.bat/);
  assert.match(pill.title,/seethroughv0.0.1_marigold_nf4: ✗ 缺失/);
});

test('env pill reports CUDA unavailable with the torch error',async()=>{
  const p=page(null);
  p.controls.env=envPayload({cuda:{available:false,gpu:null,torch:'2.10.0+cu128',error:'no CUDA-capable device'}});
  await settle();
  const pill=p.elements.env;
  assert.match(pill.textContent,/CUDA ✗ 不可用/);
  assert.ok(pill.classes.has('warn'));
  assert.match(pill.title,/no CUDA-capable device/);
});

test('env pill degrades gracefully when /api/env fails',async()=>{
  const p=page(null,undefined,{envFail:true});
  await settle();
  const pill=p.elements.env;
  assert.equal(pill.textContent,'⚙ 环境检测失败');
  assert.ok(pill.classes.has('warn'));
});

test('clear button cancels the selection and hides itself',async()=>{
  const p=page(null);await settle();
  p.pick([new File(['x'],'a.png')]);
  assert.equal(p.elements['clear-sel'].hidden,false);
  p.elements['clear-sel'].onclick();
  await settle();
  assert.equal(p.elements.fcount.textContent,'支持 png / jpg / webp · 可多选');
  assert.equal(p.elements['input-previews'].children.length,0);
  assert.equal(p.elements['clear-sel'].hidden,true);
});

for(const method of ['pick','drop'])for(const duringBody of [false,true]){
  test(`${method} wins over default download during ${duringBody?'blob':'headers'} await`,async()=>{
    const p=page();
    if(duringBody){p.headers();await settle()}
    const selected=[new File(['first'],'first.PNG'),new File(['second'],'second.webp')];
    p[method](selected);
    p.headers();p.body('late default');await settle();
    assert.deepEqual(names(p),['first.PNG','second.webp']);
    assert.equal(p.created.length,2);
    await p.submit();
    await capture(p,[{name:'first.PNG',bytes:'first'},{name:'second.webp',bytes:'second'}]);
  });
}

test('replacement revokes previous URLs, cancellation retains files, filenames stay literal',async()=>{
  const p=page();p.headers();p.body('default');await settle();
  const unsafe='<img src=x onerror=alert(1)>.png';
  p.drop([new File(['safe bytes'],unsafe),new File(['jpeg'],'other.jpeg')]);
  assert.deepEqual(p.revoked,['blob:0']);
  assert.deepEqual(names(p),[unsafe,'other.jpeg']);
  p.pick([]);p.drop([]);
  assert.deepEqual(names(p),[unsafe,'other.jpeg']);
  assert.equal(p.created.length,3);
  p.pick([new File(['again'],'replacement.jpg')]);
  assert.deepEqual(p.revoked,['blob:0','blob:1','blob:2']);
  assert.equal(p.elements.files.value,'');
  p.window.emit('pagehide');
  assert.deepEqual(p.revoked,['blob:0','blob:1','blob:2','blob:3']);
  p.window.emit('pageshow',{persisted:true});
  assert.deepEqual(names(p),['replacement.jpg']);
  assert.equal(p.created.length,5);
});

for(const failure of ['http','network'])test(`${failure} submission failure preserves selected file for retry`,async()=>{
  const p=page(null);await settle();p.pick([new File(['retry'],'retry.png')]);
  p.controls.submitOK=false;p.controls.submitError=failure==='network';
  await p.submit();
  assert.equal(p.alerts.length,1);
  assert.deepEqual(names(p),['retry.png']);
  assert.equal(p.revoked.length,0);
  p.controls.submitOK=true;p.controls.submitError=false;
  await p.submit();
  await capture(p,[{name:'retry.png',bytes:'retry'}]);
});

test('state polling cannot enable submit while upload is still pending',async()=>{
  const p=page(null);await settle();p.pick([new File(['image'],'image.png')]);
  p.controls.submitGate=deferred();
  const pending=p.submit();await settle();
  await vm.runInNewContext('refresh()',p.context);
  assert.equal(p.elements.go.disabled,true);
  assert.equal(p.elements.go.textContent,'⏳ 提交中…');
  await p.submit();assert.equal(p.submissions.length,1);
  p.controls.submitGate.resolve();await pending;
});

for(const failure of ['unavailable','offline'])test(`${failure} default allows normal uploads`,async()=>{
  const p=page();p[failure]();await settle();
  assert.deepEqual(names(p),[]);
  p.drop([new File(['manual'],'manual.png')]);await p.submit();
  await capture(p,[{name:'manual.png',bytes:'manual'}]);
});

test('no default makes no download; invalid extension preserves prior selection',async()=>{
  const p=page(null);await settle();
  assert(!p.requests.includes('/api/default-image'));
  p.pick([new File(['keep'],'keep.png')]);
  p.drop([new File(['bad'],'fake.png.exe')]);
  assert.deepEqual(names(p),['keep.png']);
  assert.equal(p.alerts.length,1);
  assert.equal(p.revoked.length,0);
  await p.submit();await capture(p,[{name:'keep.png',bytes:'keep'}]);
});

test('cancelling before default completes still permits default selection',async()=>{
  const p=page();p.pick([]);p.headers();p.body('default');await settle();
  assert.deepEqual(names(p),['官方示例.png']);
});

// ---- 超分(第四阶段)进度条与日志复制按钮(renderCard/srText 纯渲染层) ----

test('srText formats running stage and error',()=>{
  const p=page(null);
  const srText=p.context.srText;
  assert.equal(srText({status:'error',error:'超分失败: boom'}),'超分失败: 超分失败: boom');
  assert.equal(srText({status:'running',stage:'超分 · 部件 3/24'}),'超分中(部件 3/24)…');
  assert.equal(srText({status:'running'}),'超分中(排队)…');
  assert.equal(srText({status:'queued',stage:'超分 · 准备'}),'超分中(准备)…');
});

test('renderCard includes log copy button for every job',()=>{
  const p=page(null);
  const renderCard=p.context.renderCard;
  const job={id:'jid-1',status:'done',files:['a.png'],results:[{name:'a',psd:'/x.psd',layers:2}],sr:{}};
  const html=renderCard(job);
  assert.match(html,/data-copy="jid-1"/);
  assert.match(html,/>复制日志</);
});

test('renderCard shows sr progress bar only while export is busy',()=>{
  const p=page(null);
  const renderCard=p.context.renderCard;
  const job={id:'jid-2',status:'done',files:['a.png'],results:[{name:'a',psd:'/x.psd',layers:2}],sr:{}};
  const idle=renderCard(job);                 // 无进行中的导出任务:无进度条
  assert.doesNotMatch(idle,/class="xbar"/);
  const running=renderCard(job,{status:'running',stage:'超分 · 部件 2/24',progress:50});
  assert.match(running,/class="xbar"/);
  assert.match(running,/width:50%/);
  assert.match(running,/超分中\(部件 2\/24\)…/);
  const failed=renderCard(job,{status:'error',error:'OOM'});
  assert.match(failed,/超分失败: OOM/);
  assert.doesNotMatch(failed,/class="xbar"/);  // 失败/完成:不再显示进度条
});

test('renderCard disables 8192 for seedvr2 but not for cugan/off',()=>{
  const p=page(null);
  const renderCard=p.context.renderCard;
  const job={id:'jid-3',status:'done',files:['a.png'],results:[{name:'a',psd:'/x.psd',layers:2}],sr:{}};
  const vr=renderCard(job,undefined,{sr:'seedvr2',size:'4096'});
  assert.match(vr,/value="8192"[^>]*disabled/,'SeedVR2 选中时 8192 应禁用(上限 4096)');
  const ok=renderCard(job,undefined,{sr:'cugan',size:'8192'});
  assert.doesNotMatch(ok,/value="8192"[^>]*disabled/,'CUGAN 可用 8192');
  assert.match(ok,/value="8192" selected/);
  const off=renderCard(job,undefined,{sr:'off',size:'8192'});
  assert.doesNotMatch(off,/value="8192"[^>]*disabled/);
});

test('renderCard seedvr2 option disabled hints download + update_env when unavailable',async()=>{
  // ENV_SR 由 /api/env 回填(controls.env),渲染须随之禁用 SeedVR2 选项
  const p=page(null,undefined,{env:envPayload({sr:{cugan:true,seedvr2:false}})});
  await settle();
  const renderCard=p.context.renderCard;
  const job={id:'jid-4',status:'done',files:['a.png'],results:[{name:'a',psd:'/x.psd',layers:2}],sr:{}};
  const html=renderCard(job);
  assert.match(html,/value="seedvr2"[^>]*disabled/,'ENV_SR.seedvr2=false 时选项禁用');
  assert.match(html,/update_env\.bat/,'禁用提示须提到 update_env.bat');
  assert.match(html,/download_models/,'禁用提示须提到 download_models');
  const ok=page(null,undefined,{env:envPayload({sr:{cugan:true,seedvr2:true}})});
  await settle();
  const okHtml=ok.context.renderCard(job);
  assert.doesNotMatch(okHtml,/value="seedvr2"[^>]*disabled/);
});

after(()=>{if(process.env.MULTIPART_OUTPUT)fs.writeFileSync(process.env.MULTIPART_OUTPUT,JSON.stringify(multipart),'utf8')});
