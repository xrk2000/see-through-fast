/* Run via Node by test_web_app.py; exercises the viewer DOM contract without a browser. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const {test}=require('node:test');

const source=fs.readFileSync(path.join(__dirname,'../seethrough/web/static/viewer.js'),'utf8');
const html=fs.readFileSync(path.join(__dirname,'../seethrough/web/templates/viewer.html'),'utf8');

class El{
  constructor(tag='div'){
    this.tagName=String(tag).toUpperCase();
    this.children=[];this.listeners={};this.textContent='';this.value='';this.checked=false;
    this.title='';this.type='';this.hidden=false;this.draggable=false;this.id='';this.style={};
    this.classes=new Set();
    const self=this;
    this.classList={
      add:c=>self.classes.add(c),
      remove:c=>self.classes.delete(c),
      contains:c=>self.classes.has(c),
      toggle:(c,force)=>{
        const want=force===undefined?!self.classes.has(c):!!force;
        want?self.classes.add(c):self.classes.delete(c);
        return want;
      }
    };
  }
  addEventListener(type,listener){(this.listeners[type]=this.listeners[type]||[]).push(listener)}
  emit(type,event={}){
    for(const listener of (this.listeners[type]||[]))
      listener({preventDefault(){},stopPropagation(){},clientY:0,offsetX:0,offsetY:0,target:this,...event});
  }
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  set innerHTML(value){this.children=[]}   // 与浏览器一致: 置空时清除子节点
  get innerHTML(){return ''}
  getBoundingClientRect(){return {top:0,height:20}}
  scrollIntoView(){}
  querySelectorAll(selector){
    const parts=selector.split(/\s+/).filter(Boolean);
    const match=el=>parts.every(p=>p.startsWith('.')?el.classes.has(p.slice(1)):el.tagName===p.toUpperCase());
    const out=[];
    const walk=el=>{for(const child of el.children){if(match(child))out.push(child);walk(child)}};
    walk(this);
    return out;
  }
}
function makeCanvas(pixels=[0,0,0,255]){
  const c=new El('canvas');
  c.width=0;c.height=0;c.clientWidth=100;c.clientHeight=100;
  const k={clears:0,draws:0,rects:[],
    clearRect(){this.clears++},
    drawImage(image){this.draws++;this.lastImage=image},
    putImageData(image){this.painted=image.data},
    fillRect(){},
    save(){},restore(){},
    strokeRect(...a){this.rects.push(a)},
    getImageData(){return {data:Uint8ClampedArray.from(pixels)}}};
  c.getContext=()=>k;   // 同一上下文,测试可断言调用记录
  c._ctx=k;
  return c;
}
class MockImage{
  constructor(){this.complete=false;this.naturalWidth=0;this.naturalHeight=0;this.onload=null;this._src='';this._xyxy=null}
  get src(){return this._src}
  set src(value){
    this._src=value;this.complete=true;
    // 真实管线: 部件裁剪图尺寸 = xyxy 框; 整帧图层用固定小尺寸
    this.naturalWidth=this._xyxy?this._xyxy[2]-this._xyxy[0]:10;
    this.naturalHeight=this._xyxy?this._xyxy[3]-this._xyxy[1]:10;
    queueMicrotask(()=>{if(this.onload)this.onload()});
  }
}
function defaultData(){
  return {
    layers:[
      {i:0,tag:'layer-far',url:'/runs/job1/out/stage1_layers/sample/00.png'},
      {i:1,tag:'layer-near',url:'/runs/job1/out/stage1_layers/sample/01.png'}
    ],
    depths:[{i:0,tag:'layer-far',url:'/runs/job1/out/stage2_depths/sample/00.png'}],
    parts:[
      {i:0,file:'00.png',tag:'part-far',url:'/runs/job1/out/stage3_parts/sample/00.png',durl:'/runs/job1/out/stage3_parts/sample/00_depth.png',median:3.0,xyxy:[0,0,20,20]},
      {i:1,file:'01.png',tag:'part-near',url:'/runs/job1/out/stage3_parts/sample/01.png',durl:'/runs/job1/out/stage3_parts/sample/01_depth.png',median:0.0,xyxy:[0,0,20,20]}
    ],
    full:{tag:'full',url:'/runs/job1/out/stage1_sample.png'}
  };
}
function runViewer({hash='',data=defaultData(),pixels}={}){
  const ids={};
  const byId=id=>{
    if(!ids[id]){
      ids[id]=(id==='cvL'||id==='cvR')?makeCanvas():new El('div');
      ids[id].id=id;
    }
    return ids[id];
  };
  const calls=[];
  const context={
    document:{
      getElementById:byId,
      createElement:tag=>tag==='canvas'?makeCanvas(pixels):new El(tag)
    },
    location:{pathname:'/viewer/job1/sample',hash},
    Image:MockImage,
    requestAnimationFrame:fn=>fn(),
    console,
    fetch:async(url,options)=>{
      const call={url,options};
      calls.push(call);
      const body=options&&options.body?JSON.parse(options.body):{};
      return body.save
        ?{ok:true,json:async()=>({saved:true,depth_psd:true,order:body.order,psd:'/runs/job1/out/sample.psd'})}
        :{ok:true,json:async()=>({order:body.order,psd:'/runs/job1/out/stage3_sample_adjusted.psd'})};
    }
  };
  byId('viewer-data').textContent=JSON.stringify(data);
  vm.createContext(context);
  new vm.Script(source,{filename:'viewer.js'}).runInContext(context);
  return {ids,calls,flush:()=>new Promise(resolve=>setImmediate(resolve))};
}
const rows=viewer=>viewer.ids.list.children;
const rowTag=(viewer,index)=>rows(viewer)[index].children[1].textContent;
async function exportOrder(viewer){
  viewer.ids.exportpsd.onclick();
  await viewer.flush();
  return JSON.parse(viewer.calls.at(-1).options.body).order;
}

test('visibility toolbar sits in the left column, not the header',()=>{
  const header=html.split('</header>')[0];
  assert.doesNotMatch(header,/id="showall"/);
  assert.doesNotMatch(header,/id="hideall"/);
  const aside=html.split('<aside>')[1].split('</aside>')[0];
  assert.match(aside,/class="list-tools"/);
  assert.ok(aside.indexOf('list-tools')<aside.indexOf('id="list"'),'toolbar above the row list');
  assert.match(aside,/id="showall"/);
  assert.match(aside,/id="hideall"/);
  assert.match(html,/拖拽行或/);
});

test('layer view keeps insertion order, reference on top, rows not draggable',async()=>{
  const viewer=runViewer({});
  await viewer.flush();
  assert.equal(rows(viewer).length,3);
  assert.equal(rowTag(viewer,0),'full');
  assert.match(rowTag(viewer,1),/layer-far/);
  assert.match(rowTag(viewer,2),/layer-near/);
  for(const row of rows(viewer))assert.equal(row.draggable,false);
  viewer.ids.cvL.emit('click',{offsetX:5,offsetY:5});
  await viewer.flush();
  assert.equal(viewer.ids.cvR._ctx.rects.length,0,'整帧图层无部件框');
  assert.equal(viewer.ids.cvL._ctx.rects.length,0,'整帧图层无叠加框');
  assert.equal(viewer.ids.stageR.hidden,true,'整帧图层不显示定位视图');
});

test('parts list is near-first with the reference at the bottom; export stays far-to-near',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  assert.equal(rows(viewer).length,3);
  assert.match(rowTag(viewer,0),/part-near/,'top row is the nearest part');
  assert.match(rowTag(viewer,1),/part-far/);
  assert.equal(rowTag(viewer,2),'full','reference bottom at the bottom');
  assert.deepEqual(await exportOrder(viewer),[0,1],'manifest order (far to near) before any change');
});

test('save button writes the current order back with save=true and reports success',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  assert.equal(viewer.ids.saveorder.hidden,false,'部件模式显示保存按钮');
  rows(viewer)[1].children[3].onclick({stopPropagation(){}});   // 先把 part-far 上移
  await viewer.flush();
  viewer.ids.saveorder.onclick();
  await viewer.flush();
  const call=viewer.calls.at(-1);
  assert.equal(call.url,'/viewer/job1/sample/reorder');
  const body=JSON.parse(call.options.body);
  assert.deepEqual(body.order,[1,0],'与导出相同的远→近契约');
  assert.equal(body.save,true);
  const st=viewer.ids.expstate.children;
  assert.ok(st.some(c=>typeof c.textContent==='string'&&c.textContent.includes('已保存')));
  const link=st.find(c=>c.tagName==='A');
  assert.ok(link,'提供更新后 PSD 下载');
  assert.equal(link.href,'/runs/job1/out/sample.psd');
});

test('save button stays hidden in layer view',async()=>{
  const viewer=runViewer({});
  await viewer.flush();
  assert.equal(viewer.ids.saveorder.hidden,true);
  assert.equal(viewer.ids.exportpsd.hidden,true);
});

test('up arrow moves a part nearer and the reordered export matches the list',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  rows(viewer)[1].children[3].onclick({stopPropagation(){}});   // ↑ on the part-far row
  await viewer.flush();
  assert.match(rowTag(viewer,0),/part-far/,'part-far now on top (nearest)');
  assert.match(rowTag(viewer,1),/part-near/);
  assert.deepEqual(await exportOrder(viewer),[1,0]);
});

test('dragging a part row onto another row reorders the list and the export',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  const dragRow=rows(viewer)[1];           // part-far
  const targetRow=rows(viewer)[0];         // part-near
  dragRow.emit('dragstart',{dataTransfer:{setData(){}}});
  targetRow.emit('dragover',{clientY:0,dataTransfer:{}});  // upper half -> insert above target
  targetRow.emit('drop',{});
  await viewer.flush();
  assert.match(rowTag(viewer,0),/part-far/);
  assert.match(rowTag(viewer,1),/part-near/);
  for(const row of rows(viewer))assert.equal(row.classes.has('dragging'),false);
  assert.deepEqual(await exportOrder(viewer),[1,0]);
});

test('show all and hide all from the left column toggle every part checkbox',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  viewer.ids.hideall.onclick();
  await viewer.flush();
  assert.ok(rows(viewer).slice(0,2).every(r=>r.children[0].checked===false));
  viewer.ids.showall.onclick();
  await viewer.flush();
  assert.ok(rows(viewer).slice(0,2).every(r=>r.children[0].checked===true));
});

test('clicking the canvas overlays box + mask on the same (left) canvas',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  viewer.ids.cvL.emit('click',{offsetX:10,offsetY:10});
  await viewer.flush();
  const selected=rows(viewer).filter(r=>r.classes.has('sel'));
  assert.equal(selected.length,1,'exactly one row selected');
  assert.match(selected[0].children[1].textContent,/part-near/,'nearest overlapping part wins');
  assert.equal(viewer.ids.stageR.hidden,true,'叠加模式右画布保持隐藏');
  assert.ok(viewer.ids.cvL._ctx.draws>=3,'部件图与 mask 剪影都画在同一画布');
  assert.deepEqual(viewer.ids.cvL._ctx.rects.at(-1),[1.5,1.5,17,17],'xyxy [0,0,20,20] 位置框');
});

test('clicking the same part again deselects it',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  viewer.ids.cvL.emit('click',{offsetX:10,offsetY:10});
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,1);
  const boxes=viewer.ids.cvL._ctx.rects.length;
  viewer.ids.cvL.emit('click',{offsetX:10,offsetY:10});
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,0,'再次点击取消选中');
  assert.equal(viewer.ids.cvL._ctx.rects.length,boxes,'取消后不再描框');
});

test('row name click selects like a canvas click, 单独看 solos and selects, re-click cancels',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  const near=rows(viewer).find(r=>/part-near/.test(r.children[1].textContent));
  near.onclick();
  await viewer.flush();
  assert.ok(near.classes.has('sel'),'行点击选中');
  assert.equal(viewer.ids.cvL._ctx.rects.length,1,'主画布出现位置框');
  near.children[2].onclick({stopPropagation(){}});
  await viewer.flush();
  const far=rows(viewer).find(r=>/part-far/.test(r.children[1].textContent));
  assert.equal(far.children[0].checked,false,'单独看隐藏其他部件');
  assert.ok(near.classes.has('sel'),'单独看同时保持选中');
  const boxes=viewer.ids.cvL._ctx.rects.length;
  assert.ok(boxes>=2,'选中态重绘仍保留位置框');
  near.onclick();
  await viewer.flush();
  assert.equal(near.classes.has('sel'),false,'再次点击行名取消选中');
  assert.equal(viewer.ids.cvL._ctx.rects.length,boxes,'取消后不再描框');
});

test('clicking outside every part clears the selection',async()=>{
  const data=defaultData();
  data.parts.forEach(p=>{p.xyxy=[40,40,60,60]});
  const viewer=runViewer({hash:'#parts',data});
  await viewer.flush();
  viewer.ids.cvL.emit('click',{offsetX:75,offsetY:75});   // 先选中 (45,45)
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,1);
  const boxes=viewer.ids.cvL._ctx.rects.length;
  assert.ok(boxes>=1,'选中后画布上有位置框');
  viewer.ids.cvL.emit('click',{offsetX:5,offsetY:5});     // 再点空白
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,0);
  assert.equal(viewer.ids.cvL._ctx.rects.length,boxes,'取消选中后画布上不再描框');
});

test('part without a depth map still gets box + mask overlay',async()=>{
  const data=defaultData();
  data.parts=[{i:0,tag:'part-x',url:'/runs/job1/out/stage3_parts/sample/00.png',
               median:0.0,xyxy:[40,40,60,60]}];
  const viewer=runViewer({hash:'#parts',data});
  await viewer.flush();
  viewer.ids.cvL.emit('click',{offsetX:75,offsetY:75});   // canvas (45,45) 在框内
  await viewer.flush();
  assert.equal(viewer.ids.stageR.hidden,true,'叠加模式右画布保持隐藏');
  assert.ok(viewer.ids.cvL._ctx.draws>=2,'部件图 + mask 剪影');
  assert.deepEqual(viewer.ids.cvL._ctx.rects.at(-1),[41.5,41.5,17,17]);
  assert.match(viewer.ids.ptag.textContent,/part-x · 无深度/);
});

test('hit test uses the true part box, not an oversized rectangle',async()=>{
  const data=defaultData();
  data.parts=[{i:0,tag:'part-x',url:'/runs/job1/out/stage3_parts/sample/00.png',
               median:0.0,xyxy:[100,100,200,180]}];
  const viewer=runViewer({hash:'#parts',data});
  await viewer.flush();
  // cv.width=200, clientWidth=100 → canvas x = offsetX*2
  viewer.ids.cvL.emit('click',{offsetX:75,offsetY:75});   // canvas (150,150) 在框内
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,1);
  viewer.ids.cvL.emit('click',{offsetX:125,offsetY:75});  // canvas (250,150) 在框外
  await viewer.flush();
  assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,0);
});

test('save twice, export and reopen the parts set keep the same file order',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  rows(viewer)[1].children[3].onclick({stopPropagation(){}});
  for(const button of ['saveorder','saveorder','exportpsd']){
    await viewer.ids[button].onclick();
    const body=JSON.parse(viewer.calls.at(-1).options.body);
    assert.deepEqual(body.order_files,['01.png','00.png']);
    assert.deepEqual(body.order,viewer.calls.length===1?[1,0]:[0,1]);
  }
  for(const value of ['L','P'])viewer.ids.vset.onchange({target:{value}});
  assert.match(rowTag(viewer,0),/part-far/);
  assert.deepEqual(await exportOrder(viewer),[0,1]);
});

test('compare mode loads depth for both layers and parts',async()=>{
  for(const [hash,tag] of [['#depth','layer-far'],['#parts','part-near']]){
    const viewer=runViewer({hash});
    await viewer.flush();
    viewer.ids.mode.onchange({target:{value:'cmp'}});
    await viewer.flush();
    assert.equal(viewer.ids.ptag.textContent,tag+' · 深度');
    assert.ok(viewer.ids.cvR._ctx.draws>0);
    viewer.ids.hideall.onclick();
    assert.equal(rows(viewer).filter(r=>r.classes.has('sel')).length,0);
  }
});

test('comparison shows clean parts, sidebar switches depth, overlay restores picking',async()=>{
  const viewer=runViewer({hash:'#parts'});
  await viewer.flush();
  const {mode,cvL,cvR}=viewer.ids;
  mode.onchange({target:{value:'cmp'}});
  rows(viewer)[1].onclick();
  await viewer.flush();
  cvL.emit('click',{offsetX:10,offsetY:10});
  assert.equal(viewer.ids.ptag.textContent,'part-far · 深度');
  assert.ok(cvL._ctx.lastImage instanceof MockImage);
  assert.equal(cvL._ctx.rects.length,0);
  assert.equal(cvR._ctx.rects.length,0);
  mode.onchange({target:{value:'ovl'}});
  assert.equal(cvL._ctx.lastImage.tagName,'CANVAS');
  assert.ok(cvL._ctx.rects.length>0);
});

test('SR compare mode pairs each part with its Lanczos before image',async()=>{
  const data=defaultData();
  data.nosr=[
    {i:0,tag:'part-far',file:'00.png',url:'/runs/job1/out/stage3_parts_nosr/sample/00.png',median:3.0,xyxy:[0,0,20,20]},
    {i:1,tag:'part-near',file:'01.png',url:'/runs/job1/out/stage3_parts_nosr/sample/01.png',median:0.0,xyxy:[0,0,20,20]}
  ];
  const viewer=runViewer({hash:'#sr',data});
  await viewer.flush();
  assert.equal(viewer.ids.mode.value,'sr','#sr 入口进入 SR 模式');
  assert.equal(viewer.ids.stageR.hidden,false,'SR 模式显示右画布');
  assert.match(viewer.ids.ptag.textContent,/part-near · SR 前/,'默认选中最近部件并标注 SR 前');
  assert.ok(viewer.ids.cvR._ctx.draws>0,'右画布绘制 before 图');
  // 切到没有 before 集合的部件: 提示占位,不残留旧图
  const viewer2=runViewer({hash:'#sr',data:{...data,nosr:data.nosr.slice(1)}});
  await viewer2.flush();
  rows(viewer2)[1].onclick();   // part-far: nosr 里没有
  await viewer2.flush();
  assert.match(viewer2.ids.ptag.textContent,/part-far · 无 SR 前版本/);
});

test('SR mode option is rendered server-side only when a before set exists',()=>{
  assert.match(html,/<option value="sr">/);
  assert.match(html,/\{% if viewer_data\['nosr'\] %\}/);
});

test('Viridis maps grayscale to purple, teal and yellow and preserves alpha',async()=>{
  const pixels=[0,0,0,0,128,128,128,127,255,255,255,255];
  const viewer=runViewer({hash:'#depth',pixels});
  await viewer.flush();
  assert.match(html,/<option value="viridis">/);
  viewer.ids.ddisp.onchange({target:{value:'viridis'}});
  const preview=viewer.ids.cvR._ctx.lastImage._ctx;
  assert.deepEqual([...preview.painted],[68,1,84,0,33,144,140,127,253,231,37,255]);
  viewer.ids.ddisp.onchange({target:{value:'raw'}});
  assert.equal(viewer.ids.cvR._ctx.lastImage._ctx.painted,undefined);
});
