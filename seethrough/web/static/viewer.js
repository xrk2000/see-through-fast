const DATA=JSON.parse(document.getElementById('viewer-data').textContent);
const LAYERS=DATA.layers;
const DEPTHS=DATA.depths;
const PARTS=DATA.parts;
const FULL=DATA.full;
const cv=document.getElementById('cvL'),ctx=cv.getContext('2d');
const dv=document.getElementById('cvR'),dctx=dv.getContext('2d');
const imgs=[];let sized=false,mode='ovl',sel=null,dimg=null,dshow='raw',curSet='L';
const TURBO=[[48,18,59],[70,66,129],[114,117,202],[158,169,236],[126,213,238],[80,232,208],[95,243,164],[148,243,116],[204,240,79],[248,216,45],[249,157,40],[232,84,49],[190,38,57],[158,18,49],[122,4,3]];
function turbo(t){t=Math.max(0,Math.min(1,t));const n=TURBO.length-1,f=t*n,i=Math.min(n-1,Math.floor(f)),u=f-i,a=TURBO[i],b=TURBO[i+1];
  return [a[0]+(b[0]-a[0])*u,a[1]+(b[1]-a[1])*u,a[2]+(b[2]-a[2])*u];}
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
  document.getElementById('stat').textContent=cv.width+'×'+cv.height+' · 显示 '+n+'/'+(imgs.length-1)+' 层';
}
function drawDepth(){
  dctx.clearRect(0,0,dv.width,dv.height);
  const tag=sel&&sel.tag;
  const pt=document.getElementById('ptag');
  if(!tag||!dimg||!dimg.complete||!dimg.naturalWidth){pt.textContent=tag?(tag+' · 无深度'):'深度';return}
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
      else{const c=turbo(v/255);p[k]=c[0];p[k+1]=c[1];p[k+2]=c[2]}}
    tc.putImageData(idata,0,0);
  }
  if(mode==='cmp'&&sel&&sel.xyxy){dv.width=cv.width;dv.height=cv.height;dctx.drawImage(tmp,sel.xyxy[0],sel.xyxy[1])}
  else{dv.width=w;dv.height=h;dctx.drawImage(tmp,0,0)}
  applyZoom();
}
function setSel(it){
  sel=it;
  document.querySelectorAll('#list .lrow').forEach((r,i)=>r.classList.toggle('sel',imgs[i]===sel));
  if(it&&it.tag!==undefined){
    let durl=it.durl;
    if(!durl){const dm=DEPTHS.find(d=>d.tag===it.tag);if(dm)durl=dm.url}
    dimg=null;
    if(durl){dimg=new Image();dimg.onload=drawDepth;dimg.src=durl}
  }
  drawDepth();
}
function setMode(m){
  mode=m;
  document.getElementById('stages').classList.toggle('cmp',m==='cmp');
  document.getElementById('stageR').hidden=(m!=='cmp');
  document.getElementById('dwrap').style.display=(m==='cmp')?'':'none';
  if(m==='cmp'){
    const t=(sel&&sel!==imgs[0])?sel:(imgs[1]||null);
    if(t)solo(t);
    setSel(t);
  }else{
    for(let k=1;k<imgs.length;k++)imgs[k].visible=true;
    document.querySelectorAll('#list input[type=checkbox]').forEach((c,i)=>{if(i>0)c.checked=true});
  }
  applyZoom();redraw();
}
function solo(it){
  for(const o of imgs)o.visible=(o===it);
  document.querySelectorAll('#list input[type=checkbox]').forEach(c=>c.checked=false);
  it.visible=true;if(it.cb)it.cb.checked=true;
}
function move(it,dir){
  const i=imgs.indexOf(it);
  if(i<1)return;
  const j=i+dir;
  if(j<1||j>=imgs.length)return;
  [imgs[i],imgs[j]]=[imgs[j],imgs[i]];
  const rows=document.querySelectorAll('#list .lrow');
  const a=rows[i],b=rows[j];
  if(dir<0)a.parentNode.insertBefore(a,b);else a.parentNode.insertBefore(b,a);
  redraw();
}
function loadSet(which){
  curSet=which;
  document.getElementById('vset').value=which;
  document.getElementById('exportpsd').hidden=(which!=='P'||!PARTS.length);
  document.getElementById('expstate').textContent='';
  const list=document.getElementById('list');
  list.innerHTML='';imgs.length=0;sized=false;
  cv.width=0;cv.height=0;sel=null;dimg=null;mode='ovl';
  dv.width=0;
  document.getElementById('stages').classList.remove('cmp');
  document.getElementById('stageR').hidden=true;
  document.getElementById('dwrap').style.display='none';
  document.getElementById('mode').value='ovl';
  const mk=(it,ref)=>{
    const row=document.createElement('div');row.className='lrow'+(ref?' ref':'');
    const cb=document.createElement('input');cb.type='checkbox';cb.checked=!ref;it.cb=cb;
    const tag=document.createElement('span');tag.className='tag';
    tag.textContent=(ref?'':(String(it.i).padStart(2,'0')+'  '))+it.tag+
      (it.median!==undefined?'  ·'+it.median.toFixed(2):'');
    cb.onchange=()=>{it.visible=cb.checked;redraw()};
    const soloBtn=document.createElement('button');soloBtn.className='solo';soloBtn.textContent='单独看';
    soloBtn.onclick=e=>{e.stopPropagation();solo(it);if(mode==='cmp')setSel(it);redraw()};
    row.append(cb,tag,soloBtn);
    if(which==='P'){
      const up=document.createElement('button');up.className='solo';up.textContent='↑';up.title='上移(更近)';
      up.onclick=e=>{e.stopPropagation();move(it,-1)};
      const dn=document.createElement('button');dn.className='solo';dn.textContent='↓';dn.title='下移(更远)';
      dn.onclick=e=>{e.stopPropagation();move(it,1)};
      row.append(up,dn);
    }
    row.onclick=()=>{
      if(mode==='cmp'){solo(it);setSel(it)}
      else{cb.checked=!cb.checked;it.visible=cb.checked}
      redraw();
    };
    list.append(row);
  };
  const ref={img:new Image(),visible:false,tag:FULL.tag};
  ref.img.onload=redraw;
  ref.img.src=FULL.url;imgs.push(ref);mk(ref,true);
  (which==='P'?PARTS:LAYERS).forEach((p,i)=>{
    const o={img:new Image(),visible:true,i:i,tag:p.tag,
             median:which==='P'?p.median:undefined,
             xyxy:which==='P'?p.xyxy:undefined,
             durl:which==='P'?p.durl:undefined};
    o.img.onload=()=>{
      if(!sized){
        let W=cv.width,H=cv.height;
        if(which==='P'){for(const q of PARTS){W=Math.max(W,q.xyxy[2]);H=Math.max(H,q.xyxy[3])}}
        else{W=o.img.naturalWidth;H=o.img.naturalHeight}
        cv.width=W;cv.height=H;sized=true;fitZoom();
      }
      redraw();
    };
    o.img.src=p.url;imgs.push(o);mk(o,false);
  });
  redraw();
}
document.getElementById('exportpsd').onclick=async()=>{
  const btn=document.getElementById('exportpsd'),st=document.getElementById('expstate');
  if(btn.disabled)return;
  const m=location.pathname.match(/^\/viewer\/([^/]+)\/(.+)$/);
  if(!m||!PARTS.length)return;
  const order=imgs.slice(1).map(it=>it.i);   // 当前列表序(自远及近)
  btn.disabled=true;btn.textContent='导出中…';st.textContent='';
  try{
    const r=await fetch(`/viewer/${m[1]}/${m[2]}/reorder`,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({order})});
    const d=await r.json();
    if(!r.ok||d.error)st.textContent=d.error||'导出失败';
    else{const link=document.createElement('a');link.className='dl';link.href=d.psd;link.download='';link.textContent='下载调整后 PSD';st.replaceChildren(link);}
  }catch(e){st.textContent='导出失败'}
  btn.disabled=false;btn.textContent='导出调整后 PSD';
};
document.getElementById('showall').onclick=()=>{
  for(let k=1;k<imgs.length;k++)imgs[k].visible=true;
  document.querySelectorAll('#list input[type=checkbox]').forEach((c,i)=>{if(i>0)c.checked=true});redraw()};
document.getElementById('hideall').onclick=()=>{
  for(let k=1;k<imgs.length;k++)imgs[k].visible=false;
  document.querySelectorAll('#list input[type=checkbox]').forEach((c,i)=>{if(i>0)c.checked=false});redraw()};
document.getElementById('zoom').oninput=()=>applyZoom();
document.getElementById('mode').onchange=e=>setMode(e.target.value);
document.getElementById('ddisp').onchange=e=>{dshow=e.target.value;drawDepth()};
document.getElementById('vset').onchange=e=>loadSet(e.target.value);
loadSet('L');
if(location.hash==='#depth'){
  document.getElementById('mode').value='cmp';setMode('cmp');
}else if(location.hash==='#parts'){
  loadSet('P');
}
