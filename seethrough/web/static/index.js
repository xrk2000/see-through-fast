const jobsEl=document.getElementById('jobs');
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const STATUS_TXT={queued:'排队中',running:'推理中',done:'完成',error:'失败'};
// /api/env 回填超分权重可用性(项目行导出控件据此禁用缺权重选项);缺省不禁用,服务端兜底
let ENV_SR={cugan:true,seedvr2:true};
// 最近一次 /api/state 的任务对象缓存(导出按钮直下/多图匹配用,不重复请求)
const jobCache={};
// 超分是原任务的第四阶段:导出任务(kind=export)不在任务列表显示,
// 其进度/错误经此映射到父任务卡(父任务 id → 最新未完成的导出任务)
let srJobs={};
// 超分控件选择持久化(图片/画布/模型):卡片重建(状态切换/超分状态变化)不丢用户选择
const selState={};
function srText(srj){
  if(srj.status==='error')return '超分失败: '+(srj.error||'未知错误');
  const st=String(srj.stage||'排队').replace(/^超分 · /,'');
  return `超分中(${st})…`;
}
function metaText(j){
  let t=j.stage||'';
  if(j.t1)t+=` · 耗时 ${((j.t1-j.t0)/60).toFixed(1)} 分钟`;
  if(j.memory&&Number.isFinite(j.memory.peak_allocated_bytes))
    t+=` · 本图显存峰值 ${(j.memory.peak_allocated_bytes/2**30).toFixed(2)} GiB`;
  if(j.error)t+=` · ${j.error}`;
  return t;
}
// 折叠状态按任务 id 存本机 localStorage;卡片重建/刷新后保持
const FOLD_KEY='stf_folded_v1';
let folded=new Set();
try{folded=new Set(JSON.parse(localStorage.getItem(FOLD_KEY)||'[]'))}catch(_){}
function persistFolded(){try{localStorage.setItem(FOLD_KEY,JSON.stringify([...folded]))}catch(_){}}
jobsEl.addEventListener('click',e=>{
  const xbtn=e.target.closest('button[data-export]');
  if(xbtn){doExport(xbtn);return}
  const dbtn=e.target.closest('button[data-download]');
  if(dbtn){doDownload(dbtn);return}
  const cbtn=e.target.closest('button[data-copy]');
  if(cbtn){copyLog(cbtn);return}
  const btn=e.target.closest('button.fold');
  if(!btn)return;
  const card=btn.closest('.card');
  if(!card||!card.dataset.jid)return;
  card.classList.toggle('collapsed');
  const id=card.dataset.jid;
  if(card.classList.contains('collapsed'))folded.add(id);else folded.delete(id);
  persistFolded();
  btn.textContent=card.classList.contains('collapsed')?'▸':'▾';
  btn.title=card.classList.contains('collapsed')?'展开':'折叠';
});
// 超分控件选择变更即记录,renderCard 重建时按 selected 恢复
jobsEl.addEventListener('change',e=>{
  const t=e.target;
  if(!t||!t.dataset||!t.dataset.role)return;
  const card=t.closest('.card');
  if(!card||!card.dataset.jid)return;
  const m=selState[card.dataset.jid]||(selState[card.dataset.jid]={});
  m[t.dataset.role]=t.value;
  if(t.dataset.role==='sr'){
    // SeedVR2 上限 4096(8192 实测崩溃):选它时禁用 8192,已选 8192 则回落 4096
    const sizeSel=card.querySelector('[data-role="size"]');
    if(sizeSel){
      const opt=sizeSel.querySelector('option[value="8192"]');
      if(opt)opt.disabled=(t.value==='seedvr2');
      if(t.value==='seedvr2'&&sizeSel.value==='8192'){
        sizeSel.value='4096';
        m.size='4096';
      }
    }
  }
});
// 「下载 PSD」:已完成超分的图片下载超分版本,否则下载推理分辨率原样 PSD(不经队列)
function doDownload(btn){
  const card=btn.closest('.card');
  const jid=card.dataset.jid;
  const st=card.querySelector('.xstate');
  const job=jobCache[jid];
  const finals=((job&&job.results)||[]).filter(x=>x.psd);
  if(!finals.length)return;
  const imgSel=card.querySelector('[data-role="img"]');
  const src=imgSel?imgSel.value:finals[0].name;
  const final=finals.find(f=>f.name===src)||finals[0];
  const hit=(job&&job.sr||{})[src];
  const a=document.createElement('a');
  a.href=hit?hit.psd:final.psd;
  a.download='';
  a.click();
  st.textContent=hit?`已触发下载超分 PSD(${hit.size})`:'已触发下载';
}
// 「超分」按钮(第四阶段):按所选画布/模型入队;进行中/失败的文字由 refresh 经 srJobs 就地更新
// 复制日志:优先取服务端完整日志(至多 500 行 = 日志缓冲上限),接口失败时回退到卡片
// 当前显示的尾部;clipboard API 不可用时用隐藏 textarea + execCommand 兜底
async function writeClipboard(text){
  try{await navigator.clipboard.writeText(text);return}catch(_){}
  const ta=document.createElement('textarea');
  ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
  document.body.append(ta);ta.select();
  let ok=false;
  try{ok=document.execCommand('copy')}catch(_){ok=false}
  ta.remove();
  if(!ok)throw new Error('clipboard unavailable');
}
async function copyLog(btn){
  const jid=btn.dataset.copy;
  const old=btn.textContent;
  btn.disabled=true;
  try{
    let text='';
    try{
      const j=await (await fetch('/api/job/'+jid+'?log_lines=500')).json();
      text=(j.log_tail||[]).join('\n');
    }catch(_){}
    if(!text){
      const c=jobsEl.querySelector(`.card[data-jid="${CSS.escape(jid)}"] pre`);
      text=c?c.textContent:'';
    }
    await writeClipboard(text||'(暂无日志)');
    btn.textContent='已复制';
  }catch(_){
    btn.textContent='复制失败';
  }
  setTimeout(()=>{btn.textContent=old;btn.disabled=false},2000);
}
async function doExport(btn){
  if(btn.disabled)return;
  const card=btn.closest('.card');
  const jid=card.dataset.jid;
  const job=jobCache[jid];
  const finals=((job&&job.results)||[]).filter(x=>x.psd);
  const imgSel=card.querySelector('[data-role="img"]');
  const src=imgSel?imgSel.value:(finals[0]&&finals[0].name);
  const size=card.querySelector('[data-role="size"]').value;
  const sr=card.querySelector('[data-role="sr"]').value;
  // 卡片可能因刷新重建,状态文字一律按 jid 重新查询
  const xs=()=>{
    const c=jobsEl.querySelector(`.card[data-jid="${CSS.escape(jid)}"]`);
    return c&&c.querySelector('.xstate');
  };
  if(size==='0'){
    const st=xs();
    if(st)st.textContent='同推理分辨率无需超分;直接点「下载 PSD」即可';
    return;
  }
  btn.disabled=true;
  let ejid=null;
  const t0=Date.now();
  const poll=setInterval(async()=>{
    if(!ejid){clearInterval(poll);return}
    let sj;
    try{sj=await (await fetch('/api/job/'+ejid)).json()}catch(_){return}
    if(sj.status==='done'){
      clearInterval(poll);
      delete cardSigs[jid];   // 强制下次刷新重建卡片,显示超分前后对比
    }else if(sj.status==='error'){
      clearInterval(poll);    // 错误文字由 refresh 经 srJobs 显示在父任务卡
    }
    if(Date.now()-t0>20*60*1000)clearInterval(poll);   // 超时停轮询;全局 worker_broken 提示兜底
  },2000);
  try{
    const r=await fetch(`/api/job/${jid}/export`,{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({src,export_size:size,upscaler:sr})});
    const d=await r.json();
    if(!r.ok||d.error){
      clearInterval(poll);btn.disabled=false;
      const st=xs();
      if(st)st.textContent=d.error||'超分失败';
      return;
    }
    ejid=d.id;
  }catch(_){
    clearInterval(poll);btn.disabled=false;
    const st=xs();
    if(st)st.textContent='超分失败';
  }
}
// 超分前后对比(内联内容,由 dlrow 承载):每个已超分的 src 一组标注+前/后缩略图,
// 缩略图直接在新标签页打开对应预览图(不进图层查看器)
function srStripInner(j,finals){
  const sr=j.sr||{};
  return Object.keys(sr).map(src=>{
    const info=sr[src];
    const fin=finals.find(f=>f.name===src)||{};
    return `<span class="srt">已超分 ${esc(src)} · ${info.size} · ${esc(info.label||'')}</span>`+
      (fin.preview?`<a href="${esc(fin.preview)}" target="_blank" title="超分前:推理分辨率预览(新标签页打开)"><img src="${esc(fin.preview)}" alt="超分前"><i>前</i></a>`:'')+
      (info.preview?`<a href="${esc(info.preview)}" target="_blank" title="超分后:超分分辨率预览(新标签页打开)"><img src="${esc(info.preview)}" alt="超分后"><i>后</i></a>`:'');
  }).join('');
}
function renderCard(j, srRun, sel){
  const isFolded=folded.has(j.id);
  const finals=(j.results||[]).filter(x=>x.psd);
  const multi=finals.length>1;
  const srInfo=j.sr||{};
  const dlTitle=Object.keys(srInfo).length
    ?'下载 PSD:已超分的图片下载超分版本,其余下载推理分辨率'
    :'下载推理分辨率 PSD';
  // 超分(第四阶段)进行中/失败:按钮禁用并就地显示状态(refresh 经 srJobs 更新;
  // srRun 显式传入仅供测试,缺省取 srJobs)
  if(srRun===undefined)srRun=srJobs[j.id];
  const srBusy=srRun&&(srRun.status==='queued'||srRun.status==='running');
  // 两行:上行超分控件,下行下载按钮(已超分图像的右边);控件选择按 selState 恢复
  // (sel 显式传入仅供测试,缺省取 selState)
  if(sel===undefined)sel=selState[j.id]||{};
  const vr8k=(sel.sr||'off')==='seedvr2';   // SeedVR2 上限 4096(8192 实测崩溃)
  const projLinks=j.status==='done'?`${finals.length?`<div class="prow">
      ${multi?`<select class="psel" data-role="img" title="选择图片">${finals.map(x=>`<option value="${esc(x.name)}"${sel.img===x.name?' selected':''}>${esc(x.name)}</option>`).join('')}</select>`:''}
      <select class="psel" data-role="size" title="超分目标画布(64 的倍数;0 = 同推理分辨率,无需超分)">
        <option value="0"${(sel.size||'0')==='0'?' selected':''}>同推理分辨率</option>
        <option value="1024"${sel.size==='1024'?' selected':''}>1024</option>
        <option value="2048"${sel.size==='2048'?' selected':''}>2048</option>
        <option value="4096"${sel.size==='4096'?' selected':''}>4096</option>
        <option value="8192"${sel.size==='8192'?' selected':''}${vr8k?' disabled':''} title="超大画布:SeedVR2 不支持(上限 4096),请用 Real-CUGAN 或缩放">8192(超大,需大内存)</option>
      </select>
      <select class="psel" data-role="sr" title="超分模型">
        <option value="off"${(sel.sr||'off')==='off'?' selected':''}>缩放(Lanczos)</option>
        <option value="cugan"${sel.sr==='cugan'?' selected':''}${ENV_SR.cugan?'':' disabled title="未下载权重:运行 download_models 选项 5"'}>Real-CUGAN</option>
        <option value="seedvr2"${sel.sr==='seedvr2'?' selected':''}${ENV_SR.seedvr2?'':' disabled title="未就绪:先运行 download_models 选项 6/7 下载权重,再双击 update_env.bat 装运行依赖"'}>SeedVR2-3B</option>
      </select>
      <button class="pbtn" data-export="${esc(j.id)}"${srBusy?' disabled':''} title="按所选画布/模型超分并重建 PSD(第四阶段,含模型加载约 1-2 分钟);完成后「下载 PSD」即下载超分版本">超分</button>
      <span class="xstate">${srRun?esc(srText(srRun)):''}</span>
      ${srBusy?`<span class="xbar"><i style="width:${srRun.progress||0}%"></i></span>`:''}
    </div>`:''}<div class="dlrow">${Object.keys(srInfo).length?`<span class="srstrip">${srStripInner(j,finals)}</span>`:''}
      <a class="pbtn" href="/api/project/${esc(j.id)}" download>下载项目 (.stpx)</a>
      ${finals.length?`<button class="pbtn" data-download="${esc(j.id)}" title="${dlTitle}">下载 PSD</button>`:''}
    </div>`:'';
  const project=j.status==='done'?`<div class="res"><div class="r wide">
      <div class="nm">项目文件 <span class="meta">· 输入图 + 全部产物 + 顺序,可导入其他机器</span></div>
      ${projLinks}
    </div></div>`:'';
  const files=j.results&&j.results.length?`<div class="res">`+j.results.map(x=>{
    const isDepth=!!x.src&&String(x.viewer||'').endsWith('#depth');
    const depthFinal=x.src?finals.find(f=>f.name===x.src):null;
    return `
    <div class="r">
      ${x.preview?`<img src="${esc(x.preview)}?t=${j.id}">`:''}
      <div class="nm">${esc(x.name)} <span class="meta">· ${x.layers||0} 图层</span></div>
      <div>${x.viewer?`<a class="dl" href="${esc(x.viewer)}" target="_blank">${esc(x.vlabel||'图层查看器')}</a>`:''}
      ${x.viewer_sr?`<a class="dl" href="${esc(x.viewer_sr)}" target="_blank">SR 对比</a>`:''}
      ${isDepth&&depthFinal&&depthFinal.depth?`<a class="dl" href="${esc(depthFinal.depth)}" download>深度 PSD</a>`:''}
      ${x.sheet&&!x.psd?`<a class="dl" href="${esc(x.sheet)}" target="_blank">图层总览</a>`:''}
      ${x.json?`<a class="dl" href="${esc(x.json)}" download>JSON</a>`:''}</div>
    </div>`}).join('')+`</div>`:'';
  return `<div class="card${isFolded?' collapsed':''}" data-jid="${esc(j.id)}" style="margin-bottom:12px">
    <div class="row" style="margin-top:0;justify-content:space-between">
      <b>${j.id}</b>
      <span>${esc((j.files||[]).join(', '))}</span>
      <span class="badge ${j.status}"></span>
      <button class="copy" data-copy="${esc(j.id)}" title="复制本任务完整日志(至多 500 行)">复制日志</button>
      <button class="fold" title="${isFolded?'展开':'折叠'}">${isFolded?'▸':'▾'}</button>
    </div>
    <div class="bar"><i style="width:${j.progress||0}%"></i></div>
    <div class="meta">${esc(metaText(j))}</div>
    <pre></pre>
    ${project}
    ${files}
  </div>`;
}
const cardSigs={};
function heldUp(pre){return pre.scrollTop+pre.clientHeight<pre.scrollHeight-8}
function syncCard(j){
  let card=jobsEl.querySelector(`.card[data-jid="${CSS.escape(j.id)}"]`);
  const srj=srJobs[j.id];
  const sig=j.status+':'+((j.results&&j.results.length)||0)+':'+Object.keys(j.sr||{}).length+':'+((srj&&srj.status)||'');
  if(!card||cardSigs[j.id]!==sig){
    // 结构变化(新建/状态切换/结果出现)才重建该卡,滚动位置此时允许重置
    const t=document.createElement('div');
    t.innerHTML=renderCard(j);
    const fresh=t.firstElementChild;
    if(card)card.replaceWith(fresh);else jobsEl.append(fresh);
    cardSigs[j.id]=sig;
    card=fresh;
  }
  // 就地同步文本与进度——重建后立即执行,避免日志/进度空到下次刷新(先清零再刷新)
  const badge=card.querySelector('.badge');
  badge.className='badge '+j.status;
  badge.textContent=STATUS_TXT[j.status]+(j.status==='running'?' · '+(j.progress||0)+'%':'');
  card.querySelector('.bar>i').style.width=(j.progress||0)+'%';
  card.querySelector('.meta').textContent=metaText(j);
  const pre=card.querySelector('pre');
  pre.textContent=(j.log_tail||[]).join('\n');
  if(!heldUp(pre))pre.scrollTop=pre.scrollHeight;  // 贴底跟随;向上翻了则不打扰
  // 超分(第四阶段)进度/错误就地写入项目行 xstate;阶段文字与进度条宽度变化不重建卡片
  if(srj&&j.status==='done'){
    const xs=card.querySelector('.xstate');
    if(xs)xs.textContent=srText(srj);
    const xb=card.querySelector('.xbar>i');
    if(xb)xb.style.width=(srj.progress||0)+'%';
  }
}
function syncGo(jobs,broken){
  const busy=jobs.some(j=>j.status==='running'||j.status==='queued');
  const btn=document.getElementById('go');
  btn.disabled=busy||broken||submitting;
  btn.textContent=broken?'请重启 WebUI':submitting?'⏳ 提交中…':busy?'⏳ 推理中…':'✦ 开始生成';
}
async function refresh(){
  const r=await fetch('/api/state');const state=await r.json();const jobs=state.jobs.reverse();
  // 超分导出任务是原任务的第四阶段:不在任务列表显示,进度/错误映射到父任务卡。
  // jobs 为新→旧:每个父任务取最新一条导出任务;已 done 的由父任务 sr 字段接管(对比条)
  const latestSr={};
  jobs.forEach(j=>{if(j.kind==='export'&&j.parent&&!(j.parent in latestSr))latestSr[j.parent]=j});
  srJobs={};
  for(const pid in latestSr){if(latestSr[pid].status!=='done')srJobs[pid]=latestSr[pid]}
  const mains=jobs.filter(j=>j.kind!=='export');
  for(const k in selState){if(!mains.find(m=>m.id===k))delete selState[k]}
  syncGo(mains,state.worker_broken);
  if(!mains.length){jobsEl.innerHTML='<div class="hint">暂无任务</div>';return}
  const hint=jobsEl.querySelector(':scope > .hint');
  if(hint)hint.remove();
  jobsEl.querySelectorAll('.card[data-jid]').forEach(c=>{
    if(!mains.find(j=>j.id===c.dataset.jid)){
      c.remove();delete cardSigs[c.dataset.jid];
      if(folded.delete(c.dataset.jid))persistFolded();
    }
  });
  mains.forEach(syncCard);
  mains.forEach(j=>{jobCache[j.id]=j});
}
const fileInput=document.getElementById('files');
const imageInput=document.getElementById('image-input');
const previewsEl=document.getElementById('input-previews');
const fileCount=document.getElementById('fcount');
const fileHint='支持 png / jpg / webp · 可多选';
let selectedFiles=[],previewUrls=[],selectionVersion=0,submitting=false;
const STARTUP_VERSION=selectionVersion;   // 页面加载时捕获: 之后任何选择都优先于默认图片
function releasePreviewUrls(){
  previewUrls.forEach(url=>URL.revokeObjectURL(url));
  previewUrls=[];
}
function renderSelection(){
  previewsEl.replaceChildren();
  releasePreviewUrls();
  fileCount.textContent=selectedFiles.length?('已选 '+selectedFiles.length+' 张'):fileHint;
  clearBtn.hidden=!selectedFiles.length;
  for(const file of selectedFiles){
    const item=document.createElement('figure');
    item.className='input-preview';
    const image=document.createElement('img');
    const url=URL.createObjectURL(file);
    previewUrls.push(url);
    image.src=url;image.alt=file.name;
    const caption=document.createElement('figcaption');
    caption.textContent=file.name;caption.title=file.name;
    item.append(image,caption);previewsEl.append(item);
  }
}
function supportedImage(file){return /\.(png|jpe?g|webp)$/i.test(file.name)}
function chooseFiles(files){
  const chosen=Array.from(files||[]);
  // An empty picker result is cancellation, so keep the existing selection.
  if(!chosen.length)return;
  selectionVersion++;
  if(chosen.some(file=>!supportedImage(file))){
    alert('仅支持 png / jpg / jpeg / webp 图片');
    fileCount.textContent=selectedFiles.length?('已选 '+selectedFiles.length+' 张'):fileHint;
    return;
  }
  selectedFiles=chosen;
  renderSelection();
  persistSelection();
}
fileInput.addEventListener('change',e=>{
  chooseFiles(e.target.files);
  // The File objects above own selection; allow selecting the same file again.
  fileInput.value='';
});
for(const event of ['dragenter','dragover'])imageInput.addEventListener(event,e=>{
  e.preventDefault();imageInput.classList.add('dragging');
});
imageInput.addEventListener('dragleave',e=>{
  if(!imageInput.contains(e.relatedTarget))imageInput.classList.remove('dragging');
});
imageInput.addEventListener('drop',e=>{
  e.preventDefault();imageInput.classList.remove('dragging');
  chooseFiles(e.dataTransfer.files);
});
// 环境自检条: Python 解释器 + CUDA + 模型仓库就绪情况(页面加载取一次,不轮询)
const envPill=document.getElementById('env');
(async function renderEnv(){
  let env;
  try{
    const r=await fetch('/api/env');
    if(!r.ok)throw new Error('env unavailable');
    env=await r.json();
  }catch(_){
    envPill.textContent='⚙ 环境检测失败';
    envPill.classList.add('warn');
    envPill.title='无法获取环境信息(/api/env),请刷新或检查服务日志';
    return;
  }
  const py=env.python||{},cu=env.cuda||{},m=env.model||{};
  if(env.sr){ENV_SR=env.sr;for(const k in cardSigs)delete cardSigs[k]}  // 可用性回填后强制重建卡片
  const wantNf4=!!m.recommended_nf4,tag=wantNf4?'NF4':'bf16';
  const ready=wantNf4?!!m.nf4_ready:!!m.bf16_ready;
  const missingNames=(wantNf4
    ?['seethroughv0.0.2_layerdiff3d_nf4','seethroughv0.0.1_marigold_nf4']
    :['seethroughv0.0.2_layerdiff3d','seethroughv0.0.1_marigold']
  ).filter(n=>m.repos&&m.repos[n]===false);
  const parts=[`Python ${py.version||'?'}${py.venv?' (.venv)':''}`];
  parts.push(cu.available?`CUDA ✓ ${cu.gpu||''}`:'CUDA ✗ 不可用');
  parts.push(ready?`模型 ${tag} 就绪`:`模型 ${tag} 缺 ${missingNames.length||'仓库'}`);
  envPill.textContent='⚙ '+parts.join(' · ');
  if(ready&&cu.available)envPill.classList.add('ok');else envPill.classList.add('warn');
  const tip=[
    `Python ${py.version||'?'} @ ${py.executable||'?'}`,
    cu.available
      ?`CUDA: ${cu.gpu||''} · torch ${cu.torch||''}`
      :`CUDA: 不可用${cu.error?' ('+cu.error+')':''}`,
    `模型目录: ${m.dir||'?'}  (${m.origin||'?'}, 来源 ${m.source||'auto'})`,
  ];
  if(m.repos)for(const[n,ok]of Object.entries(m.repos))tip.push(`  ${n}: ${ok?'✓ 已就位':'✗ 缺失'}`);
  if(!ready)tip.push('首次任务将自动下载缺失仓库;或先运行 download_models.bat,或用 SEETHROUGH_MODEL_DIR 指向已有模型');
  envPill.title=tip.join('\n');
})();
// 官方示例图(仓库 examples/): 点击即选为输入图;浏览器无法指定文件选择器默认目录,
// 故以页内缩略图条代替,“选择图片”按钮仍会由浏览器自身记住上次目录
const EXAMPLES=[
  {file:'test_image.png',label:'示例 1'},{file:'test_image1.png',label:'示例 2'},
  {file:'test_image2.png',label:'示例 3'},{file:'test_image3.png',label:'示例 4'},
  {file:'test_image4.png',label:'示例 5'},{file:'maid_whale_girl.png',label:'鲸鱼娘'}
];
const examplesRow=document.getElementById('examples-row');
const clearBtn=document.getElementById('clear-sel');
for(const ex of EXAMPLES){
  const item=document.createElement('button');
  item.type='button';item.className='example';item.title=ex.label;
  const img=document.createElement('img');
  img.src='/static/examples_thumbs/'+ex.file.replace('.png','.jpg');img.alt=ex.label;img.loading='lazy';img.width=130;img.height=65;
  const caption=document.createElement('em');caption.textContent=ex.label;
  item.append(img,caption);
  item.onclick=()=>loadExample(ex.file,ex.label);
  examplesRow.append(item);
}
async function loadExample(name,label){
  const version=++selectionVersion;
  try{
    const r=await fetch('/examples/'+name);
    if(!r.ok)throw new Error('example unavailable');
    const blob=await r.blob();
    if(selectionVersion!==version)return;   // 期间用户已另选
    const file=new File([blob],name,{type:blob.type});
    selectedFiles=[file];
    renderSelection();
    persistSelection();
  }catch(error){
    if(selectionVersion!==version)return;
    fileCount.textContent=selectedFiles.length?('已选 '+selectedFiles.length+' 张'):fileHint;
    alert('示例图加载失败: '+label);
  }
}
// 取消选择: 清空输入(同时清掉本机缓存)
clearBtn.onclick=()=>{
  selectionVersion++;
  selectedFiles=[];
  renderSelection();
  persistSelection();
};
// 已选图片缓存到 IndexedDB,下次打开页面默认恢复上次的选择
const SEL_DB='stf_selection_v1',SEL_STORE='files';
function selDb(){
  return new Promise((resolve,reject)=>{
    if(typeof indexedDB==='undefined')return reject(new Error('no indexedDB'));
    const req=indexedDB.open(SEL_DB,1);
    req.onupgradeneeded=()=>req.result.createObjectStore(SEL_STORE);
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error);
  });
}
async function persistSelection(){
  try{
    const db=await selDb();
    await new Promise((resolve,reject)=>{
      const tx=db.transaction(SEL_STORE,'readwrite');
      const store=tx.objectStore(SEL_STORE);
      store.clear();
      selectedFiles.forEach((file,i)=>store.put(file,i));
      tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);
    });
  }catch(_){/* 缓存失败不影响本次使用 */}
}
async function restoreSelection(){
  let files=[];
  try{
    const db=await selDb();
    files=await new Promise((resolve,reject)=>{
      const req=db.transaction(SEL_STORE,'readonly').objectStore(SEL_STORE).getAll();
      req.onsuccess=()=>resolve((req.result||[]).filter(f=>f&&supportedImage({name:f.name})));
      req.onerror=()=>reject(req.error);
    });
  }catch(_){return false}
  if(!files.length||selectionVersion!==STARTUP_VERSION)return false;
  selectedFiles=files;
  renderSelection();
  return true;
}
window.addEventListener('pagehide',releasePreviewUrls);
window.addEventListener('pageshow',e=>{if(e.persisted)renderSelection()});
async function loadDefaultImage(){
  const initial=JSON.parse(document.getElementById('default-image-data').textContent);
  if(!initial)return;
  fileCount.textContent='正在加载默认图片…';
  try{
    const response=await fetch(initial.url);
    if(!response.ok)throw new Error('Default image unavailable');
    const blob=await response.blob();
    // Check after both awaits: any choice since page load wins over the late default.
    if(selectionVersion!==STARTUP_VERSION)return;
    const file=new File([blob],initial.name,{type:blob.type});
    if(!supportedImage(file))throw new Error('Unsupported default image');
    selectedFiles=[file];
    renderSelection();
    persistSelection();
  }catch(error){
    if(selectionVersion===STARTUP_VERSION)fileCount.textContent=fileHint;
  }
}
// 推理分辨率微调: 常用档位走下拉, ▲▼ 在 768-2048 之间按 128 步进
const RES_MIN=768,RES_MAX=2048,RES_STEP=128;
const RES_COMMON=[768,1024,1280,1536,2048];
function setResolution(v){
  v=Math.max(RES_MIN,Math.min(RES_MAX,Math.round(v/RES_STEP)*RES_STEP));
  const sel=document.getElementById('resolution');
  let opt=null;
  for(const o of sel.options)if(+o.value===v){opt=o;break}
  if(!opt){const o=document.createElement('option');
    o.value=String(v);o.textContent=v+'(自定义)';sel.add(o);opt=o}
  if(RES_COMMON.includes(v)&&/自定义/.test(opt.textContent))
    opt.textContent=opt.textContent.replace(/\(自定义\)/,'');
  sel.value=String(v);
}
document.getElementById('res_up').onclick=()=>setResolution(+document.getElementById('resolution').value+RES_STEP);
document.getElementById('res_down').onclick=()=>setResolution(+document.getElementById('resolution').value-RES_STEP);
// 启动: 优先恢复上次的选择(本机缓存),没有才加载默认图片
(async()=>{
  if(!(await restoreSelection())&&selectionVersion===STARTUP_VERSION)loadDefaultImage();
})();
refresh();setInterval(refresh,1500);
document.getElementById('go').onclick=async()=>{
  const btn=document.getElementById('go');
  if(btn.disabled)return;
  const fd=new FormData();
  const fs=selectedFiles;
  if(!fs.length){alert('请先选择图片');return}
  submitting=true;
  btn.disabled=true;btn.textContent='⏳ 提交中…';
  for(const f of fs)fd.append('files',f);
  for(const k of ['resolution','resolution_depth','steps','seed','attention','activation_chunk_size','vram_limit_gb'])
    fd.append(k,document.getElementById(k).value);
  for(const k of ['nf4','low_vram','vae_on_cpu','frame_microbatch','lr_split','hair_split','no_stage_offload','vram_trace'])
    fd.append(k,document.getElementById(k).checked?'1':'0');
  try{
    const r=await fetch('/api/submit',{method:'POST',body:fd});
    if(!r.ok){const e=await r.json();alert(e.error||'提交失败')}
  }catch(error){
    alert('提交失败，请重试');
  }finally{
    submitting=false;
    try{await refresh()}catch(error){btn.disabled=false;btn.textContent='✦ 开始生成'}
  }
};
// 导入项目文件(.stpx/.zip): 恢复任务卡片与查看器, 不重新推理
const importBtn=document.getElementById('importbtn');
const importInput=document.getElementById('import-input');
importBtn.onclick=()=>importInput.click();
importInput.addEventListener('change',async()=>{
  const f=importInput.files[0];
  importInput.value='';
  if(!f)return;
  if(!/\.(stpx|zip)$/i.test(f.name)){alert('请选择项目文件(.stpx / .zip)');return}
  const fd=new FormData();
  fd.append('project',f);
  importBtn.disabled=true;importBtn.textContent='导入中…';
  try{
    const r=await fetch('/api/import',{method:'POST',body:fd});
    if(!r.ok){const e=await r.json();alert(e.error||'导入失败')}
  }catch(error){
    alert('导入失败，请重试');
  }finally{
    importBtn.disabled=false;importBtn.textContent='导入项目';
    try{await refresh()}catch(error){}
  }
});

// 首屏不阻塞在 torch 上:推荐值由后端异步回填(用户先改过的项不被覆盖)
(async function fillRecommendation(){
  const ids=['resolution','resolution_depth','nf4'];
  let touched=false;
  const mark=()=>touched=true;
  ids.forEach(id=>document.getElementById(id).addEventListener('change',mark));
  try{
    const r=await fetch('/api/recommend');if(!r.ok)return;
    const rec=await r.json();
    if(!touched){
      const set=(id,v)=>{const el=document.getElementById(id);if(el&&v!==undefined&&v!==null)el.value=String(v)};
      set('resolution',rec.resolution);
      if(rec.resolution_depth!==undefined)set('resolution_depth',rec.resolution_depth);
      const nf4=document.getElementById('nf4');if(nf4)nf4.checked=!!rec.nf4;
    }
    const pill=document.getElementById('rec');
    if(pill)pill.textContent=`已按显存 ${rec.vram_gb}GB 自动选择推荐配置(推理 ${rec.resolution}${rec.nf4?' / NF4':' / bf16'}),可手动修改;导出画布在拆图完成后按需选择`;
  }catch(_){}
})();
