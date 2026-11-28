// Separate inspection surface, not a replacement of the proof-qualified editor.
// A local candidate cannot mutate the StudioDocument, rig or saved edits.
const $=id=>document.getElementById(id);
const dialog=$('rssPreviewDialog');
if(dialog){
  const canvas=$('rssPreviewCanvas'),ctx=canvas.getContext('2d');
  const maskCanvas=$('rssPreviewMask'),maskCtx=maskCanvas.getContext('2d');
  const file=$('rssPreviewFile'),frame=$('rssPreviewFrame'),view=$('rssPreviewView');
  const backend=$('rssPreviewBackend');let gpuCanvas=$('rssPreviewGPUCanvas'),gpuMode=false;
  const ink=$('rssPreviewInk'),showMask=$('rssPreviewShowMask'),status=$('rssPreviewStatus');
  const play=$('rssPreviewPlay'),label=$('rssPreviewFrameLabel');
  let worker=null,generation=0,busy=false,ready=false,w=0,h=0,frames=0,views=0;
  let request=0,active=0,pending=false,playing=false,timer=null,closed=false;
  const livePanel=$('rssLiveControls'),liveConnect=$('rssLiveConnect'),liveDisconnect=$('rssLiveDisconnect');
  const liveControl=$('rssLiveControl'),liveInputs=['rssLiveX','rssLiveY','rssLiveZ'].map($);
  const liveApply=$('rssLiveApply'),liveStatus=$('rssLiveStatus');
  const local=location.protocol==='http:'&&['127.0.0.1','localhost','[::1]'].includes(location.hostname);
  livePanel.hidden=!local;
  let live=null,liveRevision=0,edits=new Map(),connecting=false;
  const handle=$('rssLiveHandle');
  let handles=null,drag=null,handleRequest=0;
  function invalidateHandles(){
    handleRequest++;handles=null;
    if(!drag)handle.hidden=true;
  }
  function endDrag(){
    if(drag&&handle.hasPointerCapture(drag.pointer))handle.releasePointerCapture(drag.pointer);
    drag=null;invalidateHandles();
  }
  function placeHandle(){
    if(drag)return;
    const hit=handles?.find(x=>x.id===liveControl.value);
    const image=gpuMode?gpuCanvas:canvas;
    if(!live||!hit||image.hidden||busy){handle.hidden=true;return}
    const rect=image.getBoundingClientRect(),box=handle.parentElement.getBoundingClientRect();
    if(!rect.width||!rect.height){handle.hidden=true;return}
    handle.style.left=(rect.left-box.left+hit.xy[0]*rect.width/w)+'px';
    handle.style.top=(rect.top-box.top+hit.xy[1]*rect.height/h)+'px';
    handle.hidden=false;
  }
  async function refreshHandles(){
    if(!live||drag||busy||!ready)return;
    const g=generation,revision=liveRevision,f=Number(frame.value),v=Number(view.value);
    const serial=++handleRequest;
    try{
      const response=await fetch('/api/native-mechanics-preview/handles',{
        method:'POST',headers:{'Content-Type':'application/json'},cache:'no-store',
        body:JSON.stringify({session:live.session,frame:f,view:v,translations:edits.get(f)??{}})});
      if(!response.ok)throw Error('Canonical control projection unavailable');
      const data=await response.json();
      if(g!==generation||serial!==handleRequest||revision!==liveRevision||f!==Number(frame.value)||v!==Number(view.value)||drag)return;
      if(data.schema!=='RSS_LIVE_SCREEN_PLANE_HANDLES_V1'||data.frame!==f||data.view!==v||data.resolution!==w||
        data.product_revision_minted!==false||!Array.isArray(data.handles))throw Error('Control projection binding mismatch');
      handles=data.handles.filter(x=>typeof x.id==='string'&&Array.isArray(x.xy)&&x.xy.length===2&&
        x.xy.every(Number.isFinite)&&Array.isArray(x.translation)&&x.translation.length===3&&x.translation.every(Number.isFinite)&&
        Array.isArray(x.local_per_pixel)&&x.local_per_pixel.length===3&&
        x.local_per_pixel.every(row=>Array.isArray(row)&&row.length===2&&row.every(Number.isFinite)));
      placeHandle();
    }catch(e){if(g===generation&&serial===handleRequest){invalidateHandles();liveStatus.textContent=String(e.message||e)}}
  }
  function setTranslation(id,f,value){
    const group=edits.get(f)??Object.create(null);
    group[id]=value;edits.set(f,group);liveRevision++;
    loadLocalTranslation();stop();render();
  }
  handle.addEventListener('pointerdown',e=>{
    if(e.button!==0||!live||busy||drag)return;
    const hit=handles?.find(x=>x.id===liveControl.value);
    if(!hit)return;
    const rect=(gpuMode?gpuCanvas:canvas).getBoundingClientRect();
    if(!rect.width||!rect.height)return;
    e.preventDefault();stop();
    drag={pointer:e.pointerId,id:hit.id,frame:Number(frame.value),view:Number(view.value),
      x:e.clientX,y:e.clientY,rect,hit};
    handle.setPointerCapture(e.pointerId);
  });
  handle.addEventListener('pointermove',e=>{
    if(!drag||drag.pointer!==e.pointerId||!live)return;
    e.preventDefault();
    const dx=(e.clientX-drag.x)*w/drag.rect.width,dy=(e.clientY-drag.y)*h/drag.rect.height;
    const value=drag.hit.translation.map((t,i)=>t+drag.hit.local_per_pixel[i][0]*dx+drag.hit.local_per_pixel[i][1]*dy);
    if(value.some(x=>!Number.isFinite(x)||Math.abs(x)>live.translation_limit))return;
    // The handle follows the requested control, not a guessed deform joint.
    const box=handle.parentElement.getBoundingClientRect();
    handle.style.left=(drag.rect.left-box.left+(drag.hit.xy[0]+dx)*drag.rect.width/w)+'px';
    handle.style.top=(drag.rect.top-box.top+(drag.hit.xy[1]+dy)*drag.rect.height/h)+'px';
    setTranslation(drag.id,drag.frame,value);
  });
  function finishPointer(e){
    if(!drag||drag.pointer!==e.pointerId)return;
    drag=null;invalidateHandles();
    if(!busy)refreshHandles();
  }
  for(const type of ['pointerup','pointercancel','lostpointercapture'])handle.addEventListener(type,finishPointer);
  if(globalThis.ResizeObserver)new ResizeObserver(placeHandle).observe(handle.parentElement);
  function liveControls(){
    liveConnect.disabled=!local||!ready||connecting||!!live;
    liveDisconnect.disabled=!live;
    liveControl.disabled=!live;liveApply.disabled=!live;
    for(const el of liveInputs)el.disabled=!live;
  }
  function resetLive(){
    endDrag();live=null;edits.clear();connecting=false;liveRevision++;
    liveControl.replaceChildren();liveStatus.textContent='Requires a configured local solver and matching archive.';
    liveControls();
  }
  function loadLocalTranslation(){
    if(!live)return;
    const f=Number(frame.value),id=liveControl.value;
    const v=edits.get(f)?.[id]??live.frames[f].find(c=>c.canonical_control_id===id)?.translation??[0,0,0];
    for(let i=0;i<3;i++)liveInputs[i].value=String(v[i]);
  }
  liveConnect.addEventListener('click',async()=>{
    if(!local||!ready||connecting||live||!file.files?.length)return;
    const g=generation,selected=file.files[0];
    connecting=true;liveControls();liveStatus.textContent='Replaying canonical archive on local solver…';
    try{
      const bytes=await selected.arrayBuffer();
      const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
      if(g!==generation)return;
      const response=await fetch('/api/native-mechanics-preview/open',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({name:selected.name,sha256:digest}),cache:'no-store'});
      if(!response.ok)throw Error('Local solver unavailable or archive rejected');
      const result=await response.json();
      if(g!==generation)return;
      if(result.schema!=='RSS_LIVE_PREVIEW_V1'||result.archive_sha256!==digest||result.product_revision_minted!==false||
         !Array.isArray(result.frames)||result.frames.length!==frames||!Array.isArray(result.controls)||!result.controls.length||
         !Number.isFinite(result.translation_limit)||result.translation_limit<=0)throw Error('Local solver binding mismatch');
      live=result;liveRevision++;
      liveControl.replaceChildren(...result.controls.map(c=>{
        const o=document.createElement('option');o.value=c.id;o.textContent=c.kind+' · '+c.id;return o;
      }));
      for(const el of liveInputs){el.min=String(-live.translation_limit);el.max=String(live.translation_limit)}
      loadLocalTranslation();liveStatus.textContent='Connected · actual canonical solver · transient preview only';
      stop();render();
    }catch(e){if(g===generation)liveStatus.textContent=String(e.message||e)}
    finally{if(g===generation){connecting=false;liveControls()}}
  });
  liveDisconnect.addEventListener('click',()=>{resetLive();stop();render()});
  liveControl.addEventListener('change',()=>{endDrag();loadLocalTranslation();refreshHandles()});
  liveApply.addEventListener('click',()=>{
    if(!live)return;
    const v=liveInputs.map(el=>el.valueAsNumber);
    if(v.some(x=>!Number.isFinite(x)||Math.abs(x)>live.translation_limit)){
      liveStatus.textContent='Translation outside local preview bounds';return;
    }
    endDrag();liveStatus.textContent='Applying canonical translation…';
    setTranslation(liveControl.value,Number(frame.value),v);
  });
  const message=x=>{status.textContent=x};
  function stop(){playing=false;clearTimeout(timer);timer=null;play.textContent='Play stored frames'}
  function clear(){ctx.clearRect(0,0,canvas.width,canvas.height);maskCtx.clearRect(0,0,maskCanvas.width,maskCanvas.height)}
  function controls(){
    frame.disabled=!ready;view.disabled=!ready;ink.disabled=!ready||gpuMode;play.disabled=!ready||frames<2;
    showMask.disabled=!ready;liveControls();
  }
  function dispose(){
    generation++;worker?.terminate();worker=null;ready=busy=pending=false;stop();clear();resetLive();
    gpuCanvas.hidden=true;canvas.hidden=false;maskCanvas.hidden=true;controls();
  }
  function render(){
    if(!ready||!worker)return;
    invalidateHandles();pending=true;
    if(busy)return;
    pending=false;busy=true;active=++request;
    if(gpuMode&&!drag)gpuCanvas.hidden=true;
    const f=Number(frame.value);
    const translation=edits.get(f);
    worker.postMessage({type:'render',id:active,frame:f,view:Number(view.value),ink:Number(ink.value),
      mask:showMask.checked,liveRevision,
      live:live&&translation?{session:live.session,frame:f,translations:translation}:null});
    label.textContent=(Number(frame.value)+1)+' / '+frames;
  }
  function schedule(){
    clearTimeout(timer);
    if(!playing||!ready)return;
    timer=setTimeout(()=>{if(!playing||busy)return;frame.value=String((Number(frame.value)+1)%frames);loadLocalTranslation();render()},100);
  }
  function failure(reason){
    dispose();message('Preview unavailable: '+String(reason));file.value='';
  }
  function show(){closed=false;dialog.showModal();message('Choose a local RSS.vNext developer preview package. Nothing is uploaded.')}
  $('rssPreviewOpen').addEventListener('click',show);
  $('rssPreviewWelcomeOpen').addEventListener('click',show);
  $('rssPreviewClose').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>{closed=true;dispose();file.value=''});
  async function openSelected(){
    const selected=file.files?.[0];
    dispose();
    if(!selected)return;
    gpuMode=backend.value==='webgpu';
    if(gpuMode)ink.value='0';
    if(selected.size<12||selected.size>64*1024*1024){failure('64 MiB browser archive limit');return}
    const g=generation;
    message('Checking native archive and entry hashes…');
    try{
      const bytes=await selected.arrayBuffer();
      if(g!==generation||closed)return;
      worker=new Worker(new URL('./studio_rss_preview_worker_v1.js',import.meta.url),{type:'module'});
      worker.onerror=e=>{if(g===generation)failure(e.message||'Browser runtime not built')};
      worker.onmessage=({data:m})=>{
        if(g!==generation||m.id!==active)return;
        if(m.type==='error'){failure(m.message);return}
        if(m.type==='opened'){
          w=m.width;h=m.height;frames=m.frames;views=m.views;
          if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>1024||h>1024||
             !Number.isInteger(frames)||frames<1||frames>512||![1,8].includes(views)){failure('Invalid native dimensions');return}
          canvas.width=maskCanvas.width=w;canvas.height=maskCanvas.height=h;
          canvas.hidden=gpuMode;maskCanvas.hidden=gpuMode||!showMask.checked;
          frame.min='0';frame.max=String(frames-1);frame.value='0';
          view.replaceChildren(...Array.from({length:views},(_,i)=>{
            const option=document.createElement('option');option.value=String(i);
            option.textContent=views===8?'Yaw '+(i*45)+'°':'Virtual view';return option;
          }));
          busy=false;ready=true;controls();render();
        }else if(m.type==='gpu-frame'){
          if(!gpuMode){failure('Unexpected GPU frame');return}
          busy=false;
          if(m.frame!==Number(frame.value)||m.view!==Number(view.value)||m.mask!==showMask.checked||m.liveRevision!==liveRevision){render();return}
          gpuCanvas.hidden=false;
          message('WebGPU candidate · '+m.ms.toFixed(1)+' ms compute/status · '+m.readbackBytes+' B status readback · no ink');
          if(live)liveStatus.textContent='Canonical solver connected · transient pose only';
          if(pending)render();else{refreshHandles();schedule()}
        }else if(m.type==='frame'){
          if(m.w!==w||m.h!==h||m.rgba?.length!==w*h*4||m.unknown?.length!==w*h){failure('Frame buffer mismatch');return}
          busy=false;
          // Never display stale results after a newer control selection.
          if(m.frame!==Number(frame.value)||m.view!==Number(view.value)||m.ink!==Number(ink.value)||m.liveRevision!==liveRevision){render();return}
          ctx.putImageData(new ImageData(new Uint8ClampedArray(m.rgba.buffer),w,h),0,0);
          const mask=new Uint8ClampedArray(w*h*4);let count=0;
          for(let i=0;i<m.unknown.length;i++)if(m.unknown[i]){mask.set([255,90,190,175],4*i);count++}
          maskCtx.putImageData(new ImageData(mask,w,h),0,0);
          message('CPU/WASM reference · '+m.ms.toFixed(1)+' ms · '+count+' unresolved pixels · display candidate only');
          if(live)liveStatus.textContent='Canonical solver connected · transient pose only';
          if(pending)render();else{refreshHandles();schedule()}
        }
      };
      active=++request;busy=true;
      if(gpuMode){
        const fresh=document.createElement('canvas');fresh.id='rssPreviewGPUCanvas';fresh.hidden=true;
        gpuCanvas.replaceWith(fresh);gpuCanvas=fresh;
        if(typeof fresh.transferControlToOffscreen!=='function')throw new Error('OffscreenCanvas unavailable');
        const surface=fresh.transferControlToOffscreen();
        worker.postMessage({type:'open',id:active,bytes,backend:'webgpu',canvas:surface},[bytes,surface]);
      }else worker.postMessage({type:'open',id:active,bytes,backend:'reference'},[bytes]);
    }catch(e){if(g===generation)failure(e.message)}
  }
  file.addEventListener('change',openSelected);
  backend.addEventListener('change',()=>{if(file.files?.length)openSelected()});
  for(const el of [frame,view,ink])el.addEventListener('input',()=>{endDrag();if(el===frame)loadLocalTranslation();stop();render()});
  showMask.addEventListener('change',()=>{if(gpuMode)render();else maskCanvas.hidden=!showMask.checked});
  play.addEventListener('click',()=>{
    if(playing){stop();return}
    if(!ready||frames<2)return;
    playing=true;play.textContent='Pause';schedule();
  });
  controls();
}
