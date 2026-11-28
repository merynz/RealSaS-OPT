// Separate inspection surface, not a replacement of the proof-qualified editor.
// A local candidate cannot mutate the StudioDocument, rig or saved edits.
const $=id=>document.getElementById(id);
const dialog=$('rssPreviewDialog');
if(dialog){
  const canvas=$('rssPreviewCanvas'),ctx=canvas.getContext('2d');
  const maskCanvas=$('rssPreviewMask'),maskCtx=maskCanvas.getContext('2d');
  const file=$('rssPreviewFile'),frame=$('rssPreviewFrame'),view=$('rssPreviewView');
  const ink=$('rssPreviewInk'),showMask=$('rssPreviewShowMask'),status=$('rssPreviewStatus');
  const play=$('rssPreviewPlay'),label=$('rssPreviewFrameLabel');
  let worker=null,generation=0,busy=false,ready=false,w=0,h=0,frames=0,views=0;
  let request=0,active=0,pending=false,playing=false,timer=null,closed=false;
  const message=x=>{status.textContent=x};
  function stop(){playing=false;clearTimeout(timer);timer=null;play.textContent='Play stored frames'}
  function clear(){ctx.clearRect(0,0,canvas.width,canvas.height);maskCtx.clearRect(0,0,maskCanvas.width,maskCanvas.height)}
  function controls(){
    frame.disabled=!ready;view.disabled=!ready;ink.disabled=!ready;play.disabled=!ready||frames<2;
    showMask.disabled=!ready;
  }
  function dispose(){
    generation++;worker?.terminate();worker=null;ready=busy=pending=false;stop();clear();controls();
  }
  function render(){
    if(!ready||!worker)return;
    pending=true;
    if(busy)return;
    pending=false;busy=true;active=++request;
    worker.postMessage({type:'render',id:active,frame:Number(frame.value),view:Number(view.value),ink:Number(ink.value)});
    label.textContent=(Number(frame.value)+1)+' / '+frames;
  }
  function schedule(){
    clearTimeout(timer);
    if(!playing||!ready)return;
    timer=setTimeout(()=>{if(!playing||busy)return;frame.value=String((Number(frame.value)+1)%frames);render()},100);
  }
  function failure(reason){
    dispose();message('Preview unavailable: '+String(reason));file.value='';
  }
  $('rssPreviewOpen').addEventListener('click',()=>{
    closed=false;dialog.showModal();message('Choose a local RSS.vNext developer preview package. Nothing is uploaded.');
  });
  $('rssPreviewClose').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>{closed=true;dispose();file.value=''});
  file.addEventListener('change',async()=>{
    const selected=file.files?.[0];
    dispose();
    if(!selected)return;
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
          frame.min='0';frame.max=String(frames-1);frame.value='0';
          view.replaceChildren(...Array.from({length:views},(_,i)=>{
            const option=document.createElement('option');option.value=String(i);
            option.textContent=views===8?'Yaw '+(i*45)+'°':'Virtual view';return option;
          }));
          busy=false;ready=true;controls();render();
        }else if(m.type==='frame'){
          if(m.w!==w||m.h!==h||m.rgba?.length!==w*h*4||m.unknown?.length!==w*h){failure('Frame buffer mismatch');return}
          busy=false;
          // Never display stale results after a newer control selection.
          if(m.frame!==Number(frame.value)||m.view!==Number(view.value)||m.ink!==Number(ink.value)){render();return}
          ctx.putImageData(new ImageData(new Uint8ClampedArray(m.rgba.buffer),w,h),0,0);
          const mask=new Uint8ClampedArray(w*h*4);let count=0;
          for(let i=0;i<m.unknown.length;i++)if(m.unknown[i]){mask.set([255,90,190,175],4*i);count++}
          maskCtx.putImageData(new ImageData(mask,w,h),0,0);
          message('CPU/WASM reference · '+m.ms.toFixed(1)+' ms · '+count+' unresolved pixels · display candidate only');
          if(pending)render();else schedule();
        }
      };
      active=++request;busy=true;
      worker.postMessage({type:'open',id:active,bytes},[bytes]);
    }catch(e){if(g===generation)failure(e.message)}
  });
  for(const el of [frame,view,ink])el.addEventListener('input',()=>{stop();render()});
  showMask.addEventListener('change',()=>{maskCanvas.hidden=!showMask.checked});
  play.addEventListener('click',()=>{
    if(playing){stop();return}
    if(!ready||frames<2)return;
    playing=true;play.textContent='Pause';schedule();
  });
  controls();
}
