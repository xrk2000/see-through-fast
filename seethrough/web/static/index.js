const jobsEl=document.getElementById('jobs');
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const STATUS_TXT={queued:'排队中',running:'推理中',done:'完成',error:'失败'};
function metaText(j){
  let t=j.stage||'';
  if(j.t1)t+=` · 耗时 ${((j.t1-j.t0)/60).toFixed(1)} 分钟`;
  if(j.memory&&Number.isFinite(j.memory.peak_allocated_bytes))
    t+=` · 本图显存峰值 ${(j.memory.peak_allocated_bytes/2**30).toFixed(2)} GiB`;
  if(j.error)t+=` · ${j.error}`;
  return t;
}
function renderCard(j){
  const files=j.results&&j.results.length?`<div class="res">`+j.results.map(x=>`
    <div class="r">
      ${x.preview?`<img src="${esc(x.preview)}?t=${j.id}">`:''}
      <div class="nm">${esc(x.name)} <span class="meta">· ${x.layers||0} 图层</span></div>
      <div>${x.psd?`<a class="dl" href="${esc(x.psd)}" download>下载 PSD</a>`:''}
      ${x.viewer?`<a class="dl" href="${esc(x.viewer)}" target="_blank">${esc(x.vlabel||'图层查看器')}</a>`:''}
      ${x.depth?`<a class="dl" href="${esc(x.depth)}" download>深度 PSD</a>`:''}
      ${x.sheet?`<a class="dl" href="${esc(x.sheet)}" target="_blank">图层总览</a>`:''}
      ${x.json?`<a class="dl" href="${esc(x.json)}" download>JSON</a>`:''}</div>
    </div>`).join('')+`</div>`:'';
  return `<div class="card" data-jid="${esc(j.id)}" style="margin-bottom:12px">
    <div class="row" style="margin-top:0;justify-content:space-between">
      <b>${j.id}</b>
      <span>${esc((j.files||[]).join(', '))}</span>
      <span class="badge ${j.status}"></span>
    </div>
    <div class="bar"><i style="width:${j.progress||0}%"></i></div>
    <div class="meta">${esc(metaText(j))}</div>
    <pre></pre>
    ${files}
  </div>`;
}
const cardSigs={};
function heldUp(pre){return pre.scrollTop+pre.clientHeight<pre.scrollHeight-8}
function syncCard(j){
  let card=jobsEl.querySelector(`.card[data-jid="${CSS.escape(j.id)}"]`);
  const sig=j.status+':'+((j.results&&j.results.length)||0);
  if(!card||cardSigs[j.id]!==sig){
    // 结构变化(新建/状态切换/结果出现)才重建该卡,滚动位置此时允许重置
    const t=document.createElement('div');
    t.innerHTML=renderCard(j);
    const fresh=t.firstElementChild;
    if(card)card.replaceWith(fresh);else jobsEl.append(fresh);
    cardSigs[j.id]=sig;
    card=fresh;
  }else{
    // 运行中:就地更新文本与进度,不重建节点——日志滚动条/拖拽不受干扰
    const badge=card.querySelector('.badge');
    badge.className='badge '+j.status;
    badge.textContent=STATUS_TXT[j.status]+(j.status==='running'?' · '+(j.progress||0)+'%':'');
    card.querySelector('.bar>i').style.width=(j.progress||0)+'%';
    card.querySelector('.meta').textContent=metaText(j);
    const pre=card.querySelector('pre');
    pre.textContent=(j.log_tail||[]).join('\n');
    if(!heldUp(pre))pre.scrollTop=pre.scrollHeight;  // 贴底跟随;向上翻了则不打扰
  }
  if(j.status==='done'||j.status==='error'){
    const pre=card.querySelector('pre');
    if(!heldUp(pre))pre.scrollTop=pre.scrollHeight;
  }
}
function syncGo(jobs,broken){
  const busy=jobs.some(j=>j.status==='running'||j.status==='queued');
  const btn=document.getElementById('go');
  btn.disabled=busy||broken;
  btn.textContent=broken?'请重启 WebUI':busy?'⏳ 推理中…':'✦ 开始生成';
}
async function refresh(){
  const r=await fetch('/api/state');const state=await r.json();const jobs=state.jobs.reverse();
  syncGo(jobs,state.worker_broken);
  if(!jobs.length){jobsEl.innerHTML='<div class="hint">暂无任务</div>';return}
  const hint=jobsEl.querySelector(':scope > .hint');
  if(hint)hint.remove();
  jobsEl.querySelectorAll('.card[data-jid]').forEach(c=>{
    if(!jobs.find(j=>j.id===c.dataset.jid)){c.remove();delete cardSigs[c.dataset.jid]}
  });
  jobs.forEach(syncCard);
}
document.getElementById('files').addEventListener('change',e=>{
  document.getElementById('fcount').textContent=e.target.files.length?('已选 '+e.target.files.length+' 张'):'支持 png / jpg / webp · 可多选';
});
refresh();setInterval(refresh,1500);
document.getElementById('go').onclick=async()=>{
  const btn=document.getElementById('go');
  if(btn.disabled)return;
  const fd=new FormData();
  const fs=document.getElementById('files').files;
  if(!fs.length){alert('请先选择图片');return}
  btn.disabled=true;btn.textContent='⏳ 提交中…';
  for(const f of fs)fd.append('files',f);
  for(const k of ['resolution','export_size','resolution_depth','steps','seed','attention','activation_chunk_size','vram_limit_gb'])
    fd.append(k,document.getElementById(k).value);
  for(const k of ['nf4','tblr_split','no_stage_offload','vram_trace'])
    fd.append(k,document.getElementById(k).checked?'1':'0');
  try{
    const r=await fetch('/api/submit',{method:'POST',body:fd});
    if(!r.ok){const e=await r.json();alert(e.error||'提交失败')}
    document.getElementById('files').value='';
    document.getElementById('fcount').textContent='支持 png / jpg / webp · 可多选';
  }finally{refresh()}
};
