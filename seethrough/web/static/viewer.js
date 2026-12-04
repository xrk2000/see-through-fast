const DATA=JSON.parse(document.getElementById('viewer-data').textContent);
const LAYERS=DATA.layers;
const DEPTHS=DATA.depths;
const PARTS=DATA.parts;
const NOSR=DATA.nosr||[];
const FULL=DATA.full;
const cv=document.getElementById('cvL'),ctx=cv.getContext('2d');
const dv=document.getElementById('cvR'),dctx=dv.getContext('2d');
const listEl=document.getElementById('list');
const pickCv=document.createElement('canvas');pickCv.width=1;pickCv.height=1;
const pctx=pickCv.getContext('2d',{willReadFrequently:true});
const imgs=[];let sized=false,mode='ovl',sel=null,dimg=null,srim=null,dshow='raw',curSet='L',dragIt=null,setGen=0;
// Sample OpenCV's Viridis every 17 gray levels and interpolate once for 8-bit depth.
const viridisStops=[[68,1,84],[72,26,108],[71,47,125],[65,68,135],[57,86,140],[49,104,142],[42,120,142],[35,136,142],
  [31,152,139],[34,168,132],[53,183,121],[84,197,104],[122,209,81],[165,219,54],[210,226,27],[253,231,37]];
const viridis=Array.from({length:256},(_,gray)=>{
  const i=Math.min(Math.floor(gray/17),viridisStops.length-2);
  const t=(gray-17*i)/17;
  return viridisStops[i].map((c,k)=>Math.round(c+(viridisStops[i+1][k]-c)*t));
});
function zoomF(){return parseFloat(document.getElementById('zoom').value)/100}
function applyZoom(zz){
  if(zz===undefined)zz=zoomF();
  document.getElementById('zv').textContent=Math.round(zz*100)+'%';
  if(cv.width)cv.style.width=Math.round(cv.width*zz)+'px';
  if(mode==='cmp'&&dv.width)dv.style.width=Math.round(dv.width*zz)+'px';
}
function fitZoom(){
  if(!cv.width)return;
  const s=document.getElementById('stageL');
  const z=Math.min(1,(s.clientWidth-40)/cv.width,(s.clientHeight-40)/cv.height);
  if(!isFinite(z))return;
  const zz=Math.max(.1,Math.round(z*100)/100);
  document.getElementById('zoom').value=zz*100;
  applyZoom(zz);
}
function redraw(){
  ctx.clearRect(0,0,cv.width,cv.height);
  let n=0;
  for(const it of imgs)if(it.visible&&it.img.complete&&it.img.naturalWidth){
    if(it.xyxy)ctx.drawImage(it.img,it.xyxy[0],it.xyxy[1]);
    else ctx.drawImage(it.img,0,0,cv.width,cv.height);
    n++;
  }
  if(mode==='ovl')overlaySelection();
  document.getElementById('stat').textContent=cv.width+'×'+cv.height+' · 显示 '+n+'/'+(imgs.length-1)+' 层';
}
// 右画布仅对照/SR 模式显示; 选中部件的框 + mask 叠加在左画布合成图之上
function stageRVisible(){return mode==='cmp'||mode==='sr'}
function updateStageR(){
  const show=stageRVisible();
  document.getElementById('stages').classList.toggle('cmp',show);
  document.getElementById('stageR').hidden=!show;
  document.getElementById('dwrap').style.display=mode==='cmp'?'':'none';
}
// 部件 mask(拆分图 alpha 通道)染色成剪影
function maskCanvas(img,r){
  const t=document.createElement('canvas');
  t.width=r[2]-r[0];t.height=r[3]-r[1];
  const tc=t.getContext('2d');
  tc.drawImage(img,0,0);
  tc.globalCompositeOperation='source-in';
  tc.fillStyle='rgba(245,158,11,.65)';
  tc.fillRect(0,0,t.width,t.height);
  return t;
}
function drawDepth(){
  dctx.clearRect(0,0,dv.width,dv.height);
  const tag=sel&&sel.tag;
  const pt=document.getElementById('ptag');
  if(!tag||!dimg||!dimg.complete||!dimg.naturalWidth){
    pt.textContent=tag?(tag+' · 无深度'):'深度';
    if(mode==='cmp'&&sel&&sel.xyxy){dv.width=cv.width;dv.height=cv.height;applyZoom()}
    return
  }
  pt.textContent=tag+' · 深度';
  const w=dimg.naturalWidth,h=dimg.naturalHeight;
  const tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;
  const tc=tmp.getContext('2d');tc.drawImage(dimg,0,0);
  if(dshow!=='raw'){
    const idata=tc.getImageData(0,0,w,h),p=idata.data;
    let mn=255,mx=0;
    if(dshow==='stretch'){for(let k=0;k<p.length;k+=4){const v=p[k];if(v<mn)mn=v;if(v>mx)mx=v}}
    if(mx<=mn){mn=0;mx=255}
    const inv=255/(mx-mn);
    for(let k=0;k<p.length;k+=4){const v=p[k];
      if(dshow==='stretch'){const g=(v-mn)*inv;p[k]=g;p[k+1]=g;p[k+2]=g}
      else{const c=viridis[v];p[k]=c[0];p[k+1]=c[1];p[k+2]=c[2]}}
    tc.putImageData(idata,0,0);
  }
  if(mode==='cmp'&&sel&&sel.xyxy){dv.width=cv.width;dv.height=cv.height;dctx.drawImage(tmp,sel.xyxy[0],sel.xyxy[1])}
  else{dv.width=w;dv.height=h;dctx.drawImage(tmp,0,0)}
  applyZoom();
}
// SR 对比模式右画布: 选中部件的 before(Lanczos4)版本
function drawSR(){
  dctx.clearRect(0,0,dv.width,dv.height);
  const tag=sel&&sel.tag;
  const pt=document.getElementById('ptag');
  if(!tag||!srim||!srim.complete||!srim.naturalWidth){
    pt.textContent=tag?(tag+' · 无 SR 前版本'):'SR 对比';
    if(sel&&sel.xyxy){dv.width=cv.width;dv.height=cv.height;applyZoom()}
    return
  }
  pt.textContent=tag+' · SR 前(Lanczos)';
  dv.width=cv.width;dv.height=cv.height;
  dctx.drawImage(srim,sel.xyxy[0],sel.xyxy[1]);
  applyZoom();
}
function redrawR(){if(mode==='sr')drawSR();else drawDepth()}
// 左画布合成完成后的选中部件叠加: mask 剪影 + 位置框(与图层同一张画布, 缩放同步)
function overlaySelection(){
  if(!sel||!sel.visible||!sel.xyxy)return;
  const r=sel.xyxy;
  if(sel.img&&sel.img.complete&&sel.img.naturalWidth)ctx.drawImage(maskCanvas(sel.img,r),r[0],r[1]);
  ctx.save();
  ctx.strokeStyle='#f59e0b';
  ctx.lineWidth=3;
  ctx.strokeRect(r[0]+1.5,r[1]+1.5,r[2]-r[0]-3,r[3]-r[1]-3);
  ctx.restore();
}
// imgs 数组始终是合成序: [参考底, 最远…最近]。左栏显示: 阶段1 按原序(参考底在最上),
// 部件模式取反 —— 顶=最近(图层面板最上层), 参考底在最下; 导出仍按数组序提交(远→近)。
function setSel(it){
  sel=it;
  dimg=null;
  srim=null;
  for(const o of imgs)if(o.rowEl)o.rowEl.classList.toggle('sel',o===sel);
  if(it&&it.tag!==undefined){
    let durl=it.durl;
    if(!durl){const dm=DEPTHS.find(d=>d.tag===it.tag);if(dm)durl=dm.url}
    if(durl&&mode!=='sr'){   // SR 模式右画布放 before 图,不加载深度
      const image=new Image();
      dimg=image;
      image.onload=()=>{if(dimg===image)drawDepth()};
      image.src=durl;
    }
    const nm=NOSR.find(d=>d.tag===it.tag);
    if(nm){
      const image=new Image();
      srim=image;
      image.onload=()=>{if(srim===image)drawSR()};
      image.src=nm.url;
    }
  }
  updateStageR();
  redrawR();
  redraw();   // 左画布叠加/清除 框 + mask
}
function syncCbs(){for(const o of imgs)if(o.cb)o.cb.checked=!!o.visible}
function setMode(m){
  mode=m;
  document.getElementById('mode').value=m;
  if(m==='cmp'||m==='sr'){
    // 默认选中左栏顶行: 部件模式顶=最近(数组末位), 图层模式为插入序首项
    const t=(sel&&sel!==imgs[0])?sel:((curSet==='P'&&imgs.length>1)?imgs[imgs.length-1]:(imgs[1]||null));
    if(t)solo(t);
    setSel(t);
  }else{
    for(let k=1;k<imgs.length;k++)imgs[k].visible=true;
    syncCbs();
    updateStageR();
    applyZoom();
    redraw();
  }
}
function solo(it){
  for(const o of imgs)o.visible=(o===it);
  syncCbs();
}
// dir=+1 更近(合成更上层), -1 更远
function step(it,dir){
  const i=imgs.indexOf(it);
  if(i<1)return;
  const j=i+dir;
  if(j<1||j>=imgs.length)return;
  [imgs[i],imgs[j]]=[imgs[j],imgs[i]];
  renderList();
}
function renderList(){
  listEl.innerHTML='';
  const order=curSet==='P'?[...imgs].reverse():[...imgs];
  for(const it of order)mkRow(it);
  redraw();
}
function mkRow(it){
  const isRef=!!it.ref;
  const row=document.createElement('div');row.className='lrow'+(isRef?' ref':'');
  const cb=document.createElement('input');cb.type='checkbox';cb.checked=!!it.visible;it.cb=cb;
  const tag=document.createElement('span');tag.className='tag';
  tag.textContent=(isRef?'':(String(it.i).padStart(2,'0')+'  '))+it.tag+
    (it.median!==undefined?'  ·'+it.median.toFixed(2):'');
  cb.onclick=e=>e.stopPropagation();   // 勾选只改可见性, 不触发行点击
  cb.onchange=()=>{it.visible=cb.checked;if(!it.visible&&sel===it)setSel(null);else redraw()};
  const soloBtn=document.createElement('button');soloBtn.className='solo';soloBtn.textContent='单独看';
  soloBtn.onclick=e=>{e.stopPropagation();solo(it);setSel(it)};
  row.append(cb,tag,soloBtn);
  if(curSet==='P'&&!isRef){
    const up=document.createElement('button');up.className='solo';up.textContent='↑';up.title='上移(更近)';
    up.onclick=e=>{e.stopPropagation();step(it,1)};
    const dn=document.createElement('button');dn.className='solo';dn.textContent='↓';dn.title='下移(更远)';
    dn.onclick=e=>{e.stopPropagation();step(it,-1)};
    row.append(up,dn);
    row.draggable=true;
    row.addEventListener('dragstart',e=>onDragStart(e,it));
    row.addEventListener('dragover',e=>onDragOver(e,it));
    row.addEventListener('drop',e=>onDrop(e,it));
    row.addEventListener('dragend',onDragEnd);
  }
  // 行点击与画布点击同效: 选中该部件(框 + mask), 再次点击取消; 参考底行仅切换可见性
  row.onclick=()=>{
    if(isRef){cb.checked=!cb.checked;it.visible=cb.checked;redraw()}
    else{
      if(mode==='cmp'&&it!==sel)solo(it);
      setSel(it===sel?null:it);   // setSel 内部重绘左画布
    }
  };
  it.rowEl=row;
  row.classList.toggle('sel',it===sel);
  listEl.append(row);
}
// ---- 点击画布选中部件: 从合成最上层(数组末尾)向下取样 1×1 像素 alpha ----
function pickPart(x,y){
  for(let k=imgs.length-1;k>0;k--){
    const it=imgs[k];
    if(!it.visible||!it.img.complete||!it.img.naturalWidth)continue;
    let sx=x,sy=y;
    if(it.xyxy){
      const r=it.xyxy;   // [x1,y1,x2,y2] 画布角点
      if(x<r[0]||x>=r[2]||y<r[1]||y>=r[3])continue;
      sx=x-r[0];sy=y-r[1];
    }
    pctx.clearRect(0,0,1,1);
    pctx.drawImage(it.img,sx,sy,1,1,0,0,1,1);
    if(pctx.getImageData(0,0,1,1).data[3]>8)return it;
  }
  return null;
}
cv.addEventListener('click',e=>{
  if(!sized||mode!=='ovl')return;
  const x=Math.round(e.offsetX*cv.width/cv.clientWidth);
  const y=Math.round(e.offsetY*cv.height/cv.clientHeight);
  const it=pickPart(x,y);
  if(it){
    setSel(it===sel?null:it);   // 再次点击已选中部件 = 取消选中
    if(it.rowEl)it.rowEl.scrollIntoView({block:'nearest'});
  }else if(sel)setSel(null);
});
// ---- 拖拽排序(仅部件模式; 显示序顶=最近, 数组序远→近) ----
function onDragStart(e,it){
  dragIt=it;
  e.dataTransfer.effectAllowed='move';
  try{e.dataTransfer.setData('text/plain','part')}catch(_){}
  requestAnimationFrame(()=>{if(it.rowEl)it.rowEl.classList.add('dragging')});
}
function clearDropMarks(){
  listEl.querySelectorAll('.lrow').forEach(r=>r.classList.remove('drop-above','drop-below'));
}
function onDragOver(e,it){
  if(!dragIt||dragIt===it||it.ref)return;
  e.preventDefault();e.dataTransfer.dropEffect='move';
  const rect=it.rowEl.getBoundingClientRect();
  const before=e.clientY-rect.top<rect.height/2;
  clearDropMarks();
  it.rowEl.classList.add(before?'drop-above':'drop-below');
  it._dropBefore=before;
}
function onDrop(e,it){
  e.preventDefault();
  if(!dragIt||!it||dragIt===it||it.ref)return;
  const before=it._dropBefore!==false;
  const disp=[...imgs].reverse();            // 显示序(顶=最近), 末位为参考底
  disp.splice(disp.indexOf(dragIt),1);
  const t=disp.indexOf(it);
  disp.splice(before?t:t+1,0,dragIt);
  const newOrder=disp.slice().reverse();      // 回到合成序: [参考底, 最远…最近]
  imgs.length=0;
  for(const o of newOrder)imgs.push(o);
  renderList();
  onDragEnd();
}
function onDragEnd(){
  if(dragIt&&dragIt.rowEl)dragIt.rowEl.classList.remove('dragging');
  clearDropMarks();
  for(const o of imgs)delete o._dropBefore;
  dragIt=null;
}
function loadSet(which){
  curSet=which;
  document.getElementById('vset').value=which;
  document.getElementById('exportpsd').hidden=(which!=='P'||!PARTS.length);
  document.getElementById('saveorder').hidden=(which!=='P'||!PARTS.length);
  document.getElementById('expstate').textContent='';
  imgs.length=0;sized=false;
  cv.width=0;cv.height=0;sel=null;dimg=null;mode='ovl';
  dv.width=0;
  updateStageR();
  document.getElementById('mode').value='ovl';
  const gen=++setGen;   // 旧集合的迟到加载不得改动画布
  const ref={img:new Image(),visible:false,ref:true,tag:FULL.tag};
  ref.img.onload=()=>{if(gen===setGen)redraw()};
  ref.img.src=FULL.url;imgs.push(ref);
  (which==='P'?PARTS:LAYERS).forEach((p,i)=>{
    const o={img:new Image(),visible:true,i:i,tag:p.tag,part:p,
             median:which==='P'?p.median:undefined,
             xyxy:which==='P'?p.xyxy:undefined,
             durl:which==='P'?p.durl:undefined};
    o.img._xyxy=o.xyxy;   // 部件裁剪图自然尺寸即 xyxy 框(测试 mock 用)
    o.img.onload=()=>{
      if(gen!==setGen)return;
      if(!sized){
        let W=cv.width,H=cv.height;
        if(which==='P'){for(const q of PARTS){W=Math.max(W,q.xyxy[2]);H=Math.max(H,q.xyxy[3])}}
        else{W=o.img.naturalWidth;H=o.img.naturalHeight}
        cv.width=W;cv.height=H;sized=true;fitZoom();
      }
      redraw();
      if(sel&&stageRVisible())redrawR();   // 对照/SR 模式下补画右画布
    };
    o.img.src=p.url;imgs.push(o);
  });
  renderList();
}
function orderRequest(parts){
  return {order:parts.map(p=>PARTS.indexOf(p)),order_files:parts.map(p=>p.file)};
}
document.getElementById('exportpsd').onclick=async()=>{
  const btn=document.getElementById('exportpsd'),st=document.getElementById('expstate');
  if(btn.disabled)return;
  const m=location.pathname.match(/^\/viewer\/([^/]+)\/(.+)$/);
  if(!m||!PARTS.length)return;
  const payload=orderRequest(imgs.slice(1).map(it=>it.part));
  btn.disabled=true;btn.textContent='导出中…';st.textContent='';
  try{
    const r=await fetch(`/viewer/${m[1]}/${m[2]}/reorder`,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json();
    if(!r.ok||d.error)st.textContent=d.error||'导出失败';
    else{const link=document.createElement('a');link.className='dl';link.href=d.psd;link.download='';link.textContent='下载调整后 PSD';st.replaceChildren(link);}
  }catch(e){st.textContent='导出失败'}
  btn.disabled=false;btn.textContent='导出调整后 PSD';
};
// 保存: 把当前 z 序写回原项目(原 PSD / 深度 PSD / 顺序清单),不生成新文件
document.getElementById('saveorder').onclick=async()=>{
  const btn=document.getElementById('saveorder'),st=document.getElementById('expstate');
  if(btn.disabled)return;
  const m=location.pathname.match(/^\/viewer\/([^/]+)\/(.+)$/);
  if(!m||!PARTS.length)return;
  const savedParts=imgs.slice(1).map(it=>it.part);
  btn.disabled=true;btn.textContent='保存中…';st.textContent='';
  try{
    const r=await fetch(`/viewer/${m[1]}/${m[2]}/reorder`,{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...orderRequest(savedParts),save:true})});
    const d=await r.json();
    if(!r.ok||d.error)st.textContent=d.error||'保存失败';
    else{
      PARTS.splice(0,PARTS.length,...savedParts);
      if(curSet==='P'){
        for(const it of imgs.slice(1))it.i=PARTS.indexOf(it.part);
        renderList();
      }
      const ok=document.createElement('span');ok.textContent='已保存 ✓';
      const note=document.createElement('span');note.textContent=' (原 PSD 与顺序已更新)';
      const link=document.createElement('a');link.className='dl';link.href=d.psd;link.download='';link.textContent='下载更新后 PSD';
      st.replaceChildren(ok,note,link);
    }
  }catch(e){st.textContent='保存失败'}
  btn.disabled=false;btn.textContent='保存';
};
document.getElementById('showall').onclick=()=>{
  for(let k=1;k<imgs.length;k++)imgs[k].visible=true;
  syncCbs();redraw()};
document.getElementById('hideall').onclick=()=>{
  for(let k=1;k<imgs.length;k++)imgs[k].visible=false;
  syncCbs();setSel(null)};
document.getElementById('zoom').oninput=()=>applyZoom();
document.getElementById('mode').onchange=e=>setMode(e.target.value);
document.getElementById('ddisp').onchange=e=>{dshow=e.target.value;drawDepth()};
document.getElementById('vset').onchange=e=>loadSet(e.target.value);
loadSet(location.hash==='#parts'?'P':'L');   // 只加载入口所需集合,避免两套图片竞争画布尺寸
if(location.hash==='#depth'){
  document.getElementById('mode').value='cmp';setMode('cmp');
}
if(location.hash==='#sr'&&NOSR.length){
  if(curSet!=='P')loadSet('P');   // SR 对比按部件配对,切到部件模式(loadSet 会重置 mode)
  setMode('sr');
}
