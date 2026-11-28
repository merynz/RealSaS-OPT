// One immutable native preview session per dedicated worker.
// Archive stays local; explicit live mode sends controls only to the same-origin loopback solver.
import {RSSWebGPUPreviewV1} from './rss_webgpu_preview_v1.js';
let modulePromise,mod,opened=false,gpu=null,liveKey=null;
const fail=()=>new Error(mod.UTF8ToString(mod._rss_browser_error())||'Native preview rejected');
async function runtime(){
  if(!modulePromise)modulePromise=import('../wasm/rss_preview_v1.mjs')
    .then(({default:factory})=>factory({locateFile:name=>new URL('../wasm/'+name,import.meta.url).href}));
  return modulePromise;
}
self.onmessage=async ({data:m})=>{
  try{
    if(m.type==='open'){
      opened=false;liveKey=null;
      gpu?.destroy();gpu=null;
      mod=await runtime();
      mod._rss_browser_close();
      if(!(m.bytes instanceof ArrayBuffer)||m.bytes.byteLength>64*1024*1024)throw new Error('RSS_BROWSER_ARCHIVE_BUDGET');
      const p=mod._malloc(m.bytes.byteLength);
      if(!p)throw new Error('RSS_BROWSER_MEMORY');
      try{
        mod.HEAPU8.set(new Uint8Array(m.bytes),p);
        if(!mod._rss_browser_open(p,m.bytes.byteLength))throw fail();
      }finally{mod._free(p)}
      if(m.backend==='webgpu'){
        if(!(m.canvas instanceof OffscreenCanvas))throw new Error('RSS_WEBGPU_CANVAS_REQUIRED');
        gpu=await RSSWebGPUPreviewV1.create(mod,m.canvas);
      }else if(m.backend!=='reference')throw new Error('RSS_BROWSER_BACKEND_POLICY');
      opened=true;
      self.postMessage({type:'opened',id:m.id,width:mod._rss_browser_width(),height:mod._rss_browser_height(),
        frames:mod._rss_browser_frames(),views:mod._rss_browser_views()});
    }else if(m.type==='render'){
      if(!opened||![m.frame,m.view,m.ink].every(Number.isInteger))throw new Error('RSS_BROWSER_FRAME_DOMAIN');
      if(m.live){
        const key=JSON.stringify(m.live);
        if(key!==liveKey){
          liveKey=null;mod._rss_browser_clear_live_pose();
          const response=await fetch('/api/native-mechanics-preview/pose',{
            method:'POST',headers:{'Content-Type':'application/json'},body:key,cache:'no-store'});
          if(!response.ok)throw Error('RSS_LIVE_SOLVER_REJECTED: '+(await response.json()).message);
          const bytes=await response.arrayBuffer();
          if(bytes.byteLength<32||bytes.byteLength>64*1024*1024)throw Error('RSS_LIVE_POSE_BUDGET');
          const p=mod._malloc(bytes.byteLength);
          if(!p)throw Error('RSS_BROWSER_MEMORY');
          try{
            mod.HEAPU8.set(new Uint8Array(bytes),p);
            if(!mod._rss_browser_set_live_pose(m.frame,p,bytes.byteLength))throw fail();
          }finally{mod._free(p)}
          liveKey=key;
        }
      }else if(liveKey!==null){mod._rss_browser_clear_live_pose();liveKey=null}
      if(gpu){
        if(m.ink!==0)throw new Error('RSS_WEBGPU_INK_NOT_SUPPORTED');
        const metrics=await gpu.render(m.frame,m.view);
        gpu.present(m.mask===true);
        self.postMessage({type:'gpu-frame',id:m.id,frame:m.frame,view:m.view,ink:0,mask:m.mask===true,liveRevision:m.liveRevision,...metrics});
        return;
      }
      const start=performance.now();
      if(!mod._rss_browser_render(m.frame,m.view,m.ink))throw fail();
      const w=mod._rss_browser_width(),h=mod._rss_browser_height();
      const pixels=w*h,p=mod._rss_browser_rgba(),u=mod._rss_browser_unknown();
      if(!p||!u)throw new Error('RSS_BROWSER_FRAME_MISSING');
      // Copy from the WASM heap before transferring. Heap views can expire
      // after allocation or the next frame. Neither buffer is proof authority.
      const rgba=mod.HEAPU8.slice(p,p+4*pixels);
      const unknown=mod.HEAPU8.slice(u,u+pixels);
      self.postMessage({type:'frame',id:m.id,frame:m.frame,view:m.view,ink:m.ink,w,h,
        rgba,unknown,liveRevision:m.liveRevision,ms:performance.now()-start},[rgba.buffer,unknown.buffer]);
    }else throw new Error('RSS_BROWSER_WORKER_MESSAGE');
  }catch(e){self.postMessage({type:'error',id:m.id,message:String(e?.message||e)})}
};
