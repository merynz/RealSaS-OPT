self.onmessage=async ({data:raw})=>{
  try{
    const {default:factory}=await import('./static/wasm/rss_preview_v1.mjs');
    const {RSSWebGPUPreviewV1}=await import('./static/js/rss_webgpu_preview_v1.js');
    const m=await factory({locateFile:n=>new URL('./static/wasm/'+n,import.meta.url).href});
    const ptr=m._malloc(raw.byteLength);
    if(!ptr)throw Error('WASM allocation failed');
    try{
      m.HEAPU8.set(new Uint8Array(raw),ptr);
      if(!m._rss_browser_open(ptr,raw.byteLength))throw Error(m.UTF8ToString(m._rss_browser_error()));
    }finally{m._free(ptr)}
    const gpu=await RSSWebGPUPreviewV1.create(m,null);
    const results=[];
    for(const frame of [0,1])for(const view of [0,7]){
      const metrics=await gpu.render(frame,view);
      const pixels=await gpu.diagnosticReadback();
      results.push({frame,view,metrics,rgba:Array.from(pixels.rgba),unknown:Array.from(pixels.unknown)});
    }
    let refused=false;
    try{await gpu.render(999,0)}catch(e){refused=true}
    if(!refused)throw Error('invalid GPU frame accepted');
    let stale=false;
    try{await gpu.diagnosticReadback()}catch(e){stale=true}
    if(!stale)throw Error('stale GPU frame accepted');
    gpu.destroy();m._rss_browser_close();postMessage({results});
  }catch(e){postMessage({error:String(e.stack||e)})}
};
