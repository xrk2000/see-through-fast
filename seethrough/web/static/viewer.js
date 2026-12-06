const DATA=JSON.parse(document.getElementById('viewer-data').textContent);
const LAYERS=DATA.layers;
const DEPTHS=DATA.depths;
const PARTS=DATA.parts;
const NOSR=DATA.nosr||[];
const PARTS_ONLY=!!DATA.parts_only;   // 超分/重采样部件集:无阶段1图层,只开部件模式
const FULL=DATA.full;
const cv=document.getElementById('cvL'),ctx=cv.getContext('2d');
const dv=document.getElementById('cvR'),dctx=dv.getContext('2d');
const listEl=document.getElementById('list');
const pickCv=document.createElement('canvas');pickCv.width=1;pickCv.height=1;
const pctx=pickCv.getContext('2d',{willReadFrequently:true});
const imgs=[];let sized=false,mode='ovl',sel=null,dimg=null,srim=null,dshow='raw',curSet='L',dragIt=null,setGen=0;
// Plasma(感知均匀色图:深紫蓝→品红→橙→黄):matplotlib 256 级 sRGB 查找表
// (BSD-3-Clause;数据转录自 MITK ColorTables/Plasma.h,源 github.com/BIDS/colormap)
const plasma=[[13,8,135],[16,7,136],[19,7,137],[22,7,138],[25,6,140],[27,6,141],[29,6,142],[32,6,143],
  [34,6,144],[36,6,145],[38,5,145],[40,5,146],[42,5,147],[44,5,148],[46,5,149],[47,5,150],
  [49,5,151],[51,5,151],[53,4,152],[55,4,153],[56,4,154],[58,4,154],[60,4,155],[62,4,156],
  [63,4,156],[65,4,157],[67,3,158],[68,3,158],[70,3,159],[72,3,159],[73,3,160],[75,3,161],
  [76,2,161],[78,2,162],[80,2,162],[81,2,163],[83,2,163],[85,2,164],[86,1,164],[88,1,164],
  [89,1,165],[91,1,165],[92,1,166],[94,1,166],[96,1,166],[97,0,167],[99,0,167],[100,0,167],
  [102,0,167],[103,0,168],[105,0,168],[106,0,168],[108,0,168],[110,0,168],[111,0,168],[113,0,168],
  [114,1,168],[116,1,168],[117,1,168],[119,1,168],[120,1,168],[122,2,168],[123,2,168],[125,3,168],
  [126,3,168],[128,4,168],[129,4,167],[131,5,167],[132,5,167],[134,6,166],[135,7,166],[136,8,166],
  [138,9,165],[139,10,165],[141,11,165],[142,12,164],[143,13,164],[145,14,163],[146,15,163],[148,16,162],
  [149,17,161],[150,19,161],[152,20,160],[153,21,159],[154,22,159],[156,23,158],[157,24,157],[158,25,157],
  [160,26,156],[161,27,155],[162,29,154],[163,30,154],[165,31,153],[166,32,152],[167,33,151],[168,34,150],
  [170,35,149],[171,36,148],[172,38,148],[173,39,147],[174,40,146],[176,41,145],[177,42,144],[178,43,143],
  [179,44,142],[180,46,141],[181,47,140],[182,48,139],[183,49,138],[184,50,137],[186,51,136],[187,52,136],
  [188,53,135],[189,55,134],[190,56,133],[191,57,132],[192,58,131],[193,59,130],[194,60,129],[195,61,128],
  [196,62,127],[197,64,126],[198,65,125],[199,66,124],[200,67,123],[201,68,122],[202,69,122],[203,70,121],
  [204,71,120],[204,73,119],[205,74,118],[206,75,117],[207,76,116],[208,77,115],[209,78,114],[210,79,113],
  [211,81,113],[212,82,112],[213,83,111],[213,84,110],[214,85,109],[215,86,108],[216,87,107],[217,88,106],
  [218,90,106],[218,91,105],[219,92,104],[220,93,103],[221,94,102],[222,95,101],[222,97,100],[223,98,99],
  [224,99,99],[225,100,98],[226,101,97],[226,102,96],[227,104,95],[228,105,94],[229,106,93],[229,107,93],
  [230,108,92],[231,110,91],[231,111,90],[232,112,89],[233,113,88],[233,114,87],[234,116,87],[235,117,86],
  [235,118,85],[236,119,84],[237,121,83],[237,122,82],[238,123,81],[239,124,81],[239,126,80],[240,127,79],
  [240,128,78],[241,129,77],[241,131,76],[242,132,75],[243,133,75],[243,135,74],[244,136,73],[244,137,72],
  [245,139,71],[245,140,70],[246,141,69],[246,143,68],[247,144,68],[247,145,67],[247,147,66],[248,148,65],
  [248,149,64],[249,151,63],[249,152,62],[249,154,62],[250,155,61],[250,156,60],[250,158,59],[251,159,58],
  [251,161,57],[251,162,56],[252,163,56],[252,165,55],[252,166,54],[252,168,53],[252,169,52],[253,171,51],
  [253,172,51],[253,174,50],[253,175,49],[253,177,48],[253,178,47],[253,180,47],[253,181,46],[254,183,45],
  [254,184,44],[254,186,44],[254,187,43],[254,189,42],[254,190,42],[254,192,41],[253,194,41],[253,195,40],
  [253,197,39],[253,198,39],[253,200,39],[253,202,38],[253,203,38],[252,205,37],[252,206,37],[252,208,37],
  [252,210,37],[251,211,36],[251,213,36],[251,215,36],[250,216,36],[250,218,36],[249,220,36],[249,221,37],
  [248,223,37],[248,225,37],[247,226,37],[247,228,37],[246,230,38],[246,232,38],[245,233,38],[245,235,39],
  [244,237,39],[243,238,39],[243,240,39],[242,242,39],[241,244,38],[241,245,37],[240,247,36],[240,249,33]];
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
  document.getElementById('stat').textContent=cv.width+'×'+cv.height+' · 显示 '+n+'/'+(imgs.length-(PARTS_ONLY?0:1))+' 层';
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
    if(sel&&sel.xyxy){
      dv.width=sel.xyxy[2]-sel.xyxy[0];dv.height=sel.xyxy[3]-sel.xyxy[1];
    }
    applyZoom();
    return
  }
  pt.textContent=tag+' · 深度';
  const w=dimg.naturalWidth,h=dimg.naturalHeight;
  const tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;
  const tc=tmp.getContext('2d');tc.drawImage(dimg,0,0);
  const idata=tc.getImageData(0,0,w,h),p=idata.data;
  if(dshow!=='raw'){
    // stretch 与伪彩共用极值拉伸(含背景,一起计入范围)
    let mn=255,mx=0;
    for(let k=0;k<p.length;k+=4){
      const v=p[k];if(v<mn)mn=v;if(v>mx)mx=v;
    }
    if(mx<=mn){mn=0;mx=255}
    const inv=255/(mx-mn);
    for(let k=0;k<p.length;k+=4){
      const v=p[k];
      if(dshow==='stretch'){const g=(v-mn)*inv;p[k]=g;p[k+1]=g;p[k+2]=g}
      else{const g=Math.max(0,Math.min(255,Math.round((v-mn)*inv)));
           if(g>=255){p[k]=255;p[k+1]=255;p[k+2]=255}   // 背景(=拉伸最大值)与灰度一致用白
           else{const c=plasma[255-g];p[k]=c[0];p[k+1]=c[1];p[k+2]=c[2]}}
    }
  }
  tc.putImageData(idata,0,0);
  // 部件大小的框:背景(部件轮廓外)按自身深度值一起染色,不做透明/纯色填充——
  // 整帧透明区域过大,纯色填充与画面不协调。
  // 伪彩:先极值拉伸(与拉伸模式同法),再反转进 Plasma——近(低值)暖端黄,
  // 远(高值)→ 低端深蓝;背景(=拉伸最大值)与灰度/拉伸模式一致用白色
  dv.width=w;dv.height=h;
  dctx.drawImage(tmp,0,0);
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
    const t=(sel&&!sel.ref)?sel:((curSet==='P'&&imgs.length>1)?imgs[imgs.length-1]:(imgs[PARTS_ONLY?0:1]||null));
    if(t)solo(t);
    setSel(t);
  }else{
    for(let k=(PARTS_ONLY?0:1);k<imgs.length;k++)imgs[k].visible=true;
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
  if(curSet==='P'&&!isRef&&!PARTS_ONLY){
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
  document.getElementById('exportpsd').hidden=(which!=='P'||!PARTS.length||PARTS_ONLY);
  document.getElementById('saveorder').hidden=(which!=='P'||!PARTS.length||PARTS_ONLY);
  document.getElementById('expstate').textContent='';
  imgs.length=0;sized=false;
  cv.width=0;cv.height=0;sel=null;dimg=null;mode='ovl';
  dv.width=0;
  updateStageR();
  document.getElementById('mode').value='ovl';
  const gen=++setGen;   // 旧集合的迟到加载不得改动画布
  if(!PARTS_ONLY){   // 超分部件集没有阶段1整页图,不放参考底
    const ref={img:new Image(),visible:false,ref:true,tag:FULL.tag};
    ref.img.onload=()=>{if(gen===setGen)redraw()};
    ref.img.src=FULL.url;imgs.push(ref);
  }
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
  for(let k=(PARTS_ONLY?0:1);k<imgs.length;k++)imgs[k].visible=true;
  syncCbs();redraw()};
document.getElementById('hideall').onclick=()=>{
  for(let k=(PARTS_ONLY?0:1);k<imgs.length;k++)imgs[k].visible=false;
  syncCbs();setSel(null)};
document.getElementById('zoom').oninput=()=>applyZoom();
document.getElementById('mode').onchange=e=>setMode(e.target.value);
document.getElementById('ddisp').onchange=e=>{dshow=e.target.value;drawDepth()};
document.getElementById('vset').onchange=e=>loadSet(e.target.value);
loadSet(PARTS_ONLY?'P':(location.hash==='#parts'?'P':'L'));   // 只加载入口所需集合,避免两套图片竞争画布尺寸;超分部件集只有部件
if(location.hash==='#depth'){
  document.getElementById('mode').value='cmp';setMode('cmp');
}
if(location.hash==='#sr'&&NOSR.length){
  if(curSet!=='P')loadSet('P');   // SR 对比按部件配对,切到部件模式(loadSet 会重置 mode)
  setMode('sr');
}
