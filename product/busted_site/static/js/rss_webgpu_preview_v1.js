import {rasterWGSL,displayWGSL} from './rss_webgpu_shader_v1.js';

function check(ok,code){if(!ok)throw new Error(code)}
function wasmError(mod){return mod.UTF8ToString(mod._rss_browser_error())}
async function checkedModule(device,code){
  const module=device.createShaderModule({code});
  const info=await module.getCompilationInfo();
  const errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw new Error('RSS_WEBGPU_SHADER: '+errors.map(m=>m.message).join('; '));
  return module;
}

export class RSSWebGPUPreviewV1 {
  static async create(mod,canvas){
    check(globalThis.navigator?.gpu,'RSS_WEBGPU_UNAVAILABLE');
    const adapter=await navigator.gpu.requestAdapter();
    check(adapter,'RSS_WEBGPU_ADAPTER_UNAVAILABLE');
    const device=await adapter.requestDevice();
    const session=new RSSWebGPUPreviewV1(mod,device,canvas);
    try{await session.init();return session}catch(e){session.destroy();throw e}
  }
  constructor(mod,device,canvas){
    this.mod=mod;this.device=device;this.canvas=canvas;
    this.buffers=[];this.textures=[];this.dynamic=[];
    this.valid=false;this.lost=false;this.dead=false;
    this.device.lost.then(()=>{this.lost=true;this.valid=false});
    this.device.addEventListener('uncapturederror',e=>{this.error=e.error?.message||'RSS_WEBGPU_DEVICE_ERROR';this.valid=false});
  }
  view(kind){
    const n=this.mod._rss_browser_gpu_size(kind),p=this.mod._rss_browser_gpu_data(kind);
    check(n%4===0&&(!n||p>0)&&p+n<=this.mod.HEAPU8.length,'RSS_WEBGPU_WASM_VIEW');
    return this.mod.HEAPU8.subarray(p,p+n);
  }
  buffer(bytes,usage,storage=false){
    const n=Math.max(4,bytes),limits=this.device.limits;
    check(n<=limits.maxBufferSize&&(!storage||n<=limits.maxStorageBufferBindingSize),'RSS_WEBGPU_BUFFER_LIMIT');
    const b=this.device.createBuffer({size:n,usage});this.buffers.push(b);return b;
  }
  uploadStatic(kind){
    const a=this.view(kind);
    check(a.length>0,'RSS_WEBGPU_EMPTY_STATIC');
    const b=this.buffer(a.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,true);
    this.device.queue.writeBuffer(b,0,a);return b;
  }
  updateDynamic(slot,kind){
    const a=this.view(kind);
    let b=this.dynamic[slot];
    if(!b||b.size<Math.max(4,a.byteLength)){
      if(b){b.destroy();this.buffers=this.buffers.filter(x=>x!==b)}
      b=this.buffer(a.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,true);
      this.dynamic[slot]=b;
    }
    if(a.byteLength)this.device.queue.writeBuffer(b,0,a);
    return a.byteLength;
  }
  alive(){check(!this.dead&&!this.lost&&!this.error,'RSS_WEBGPU_DEVICE_INVALID: '+(this.error||''))}
  async init(){
    const d=this.device,m=this.mod;
    check(m._rss_browser_gpu_prepare(),wasmError(m));
    this.w=m._rss_browser_width();this.h=m._rss_browser_height();
    this.tx=Math.ceil(this.w/8);this.ty=Math.ceil(this.h/8);
    this.opaque=m._rss_browser_gpu_opaque();
    this.residentTexelBytes=m._rss_browser_gpu_total_texel_bytes();
    this.denseTexelBytes=m._rss_browser_gpu_dense_texel_bytes();
    this.staticBytes=m._rss_browser_gpu_size(0)+this.residentTexelBytes;
    check(this.w<=d.limits.maxTextureDimension2D&&this.h<=d.limits.maxTextureDimension2D&&
          this.tx<=d.limits.maxComputeWorkgroupsPerDimension&&this.ty<=d.limits.maxComputeWorkgroupsPerDimension,
          'RSS_WEBGPU_DIMENSION_LIMIT');
    this.faces=this.uploadStatic(0);
    check(this.residentTexelBytes>0,'RSS_WEBGPU_EMPTY_STATIC');
    this.texels=this.buffer(this.residentTexelBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,true);
    let uploaded=0;
    try{
      const count=m._rss_browser_gpu_page_count();
      check(count>0&&count<=64,'RSS_WEBGPU_TEXTURE_PAGE_COUNT');
      for(let page=0;page<count;page++){
        check(m._rss_browser_gpu_load_page(page),wasmError(m));
        const offset=m._rss_browser_gpu_page_offset(page);
        // Reacquire the heap view after load_page: WASM memory may grow.
        const a=this.view(1);
        check(offset===uploaded&&a.byteLength>0&&offset+a.byteLength<=this.residentTexelBytes,
          'RSS_WEBGPU_TEXTURE_PAGE_RANGE');
        d.queue.writeBuffer(this.texels,offset,a);
        uploaded+=a.byteLength;
        m._rss_browser_gpu_release_texels();
      }
      check(uploaded===this.residentTexelBytes,'RSS_WEBGPU_TEXTURE_PAGE_COVERAGE');
    }finally{m._rss_browser_gpu_release_texels();}
    this.params=this.buffer(16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    this.status=this.buffer(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST,true);
    this.statusRead=this.buffer(4,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    this.settings=this.buffer(16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const usage=GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC;
    this.rgba=d.createTexture({size:[this.w,this.h],format:'rgba8unorm',usage});
    this.unknown=d.createTexture({size:[this.w,this.h],format:'r32uint',usage});
    this.textures.push(this.rgba,this.unknown);
    this.compute=await d.createComputePipelineAsync({layout:'auto',
      compute:{module:await checkedModule(d,rasterWGSL),entryPoint:'main'}});
    if(this.canvas){
      this.canvas.width=this.w;this.canvas.height=this.h;
      this.context=this.canvas.getContext('webgpu');check(this.context,'RSS_WEBGPU_CANVAS_UNAVAILABLE');
      const format=navigator.gpu.getPreferredCanvasFormat();
      this.context.configure({device:d,format,alphaMode:'premultiplied'});
      const shader=await checkedModule(d,displayWGSL);
      this.display=await d.createRenderPipelineAsync({layout:'auto',
        vertex:{module:shader,entryPoint:'vs'},fragment:{module:shader,entryPoint:'fs',targets:[{format}]},
        primitive:{topology:'triangle-list'}});
      this.displayGroup=d.createBindGroup({layout:this.display.getBindGroupLayout(0),entries:[
        {binding:0,resource:this.rgba.createView()},{binding:1,resource:this.unknown.createView()},
        {binding:2,resource:{buffer:this.settings}}]});
    }
    this.alive();
  }
  async render(frame,view){
    this.alive();this.valid=false;
    const d=this.device,m=this.mod,start=performance.now();
    check(Number.isInteger(frame)&&frame>=0&&frame<m._rss_browser_frames()&&
          Number.isInteger(view)&&view>=0&&view<m._rss_browser_views(),'RSS_WEBGPU_FRAME_DOMAIN');
    check(m._rss_browser_gpu_pose(frame,view),wasmError(m));
    const binMs=performance.now()-start;
    const poseBytes=this.updateDynamic(0,2);
    const tileBytes=this.updateDynamic(1,3)+this.updateDynamic(2,4);
    d.queue.writeBuffer(this.params,0,new Uint32Array([this.w,this.h,this.tx,this.opaque]));
    d.queue.writeBuffer(this.status,0,new Uint32Array([0]));
    const group=d.createBindGroup({layout:this.compute.getBindGroupLayout(0),entries:[
      ...[this.dynamic[0],this.faces,this.texels,this.dynamic[1],this.dynamic[2],this.status,this.params]
        .map((buffer,binding)=>({binding,resource:{buffer}})),
      {binding:7,resource:this.rgba.createView()},{binding:8,resource:this.unknown.createView()}]});
    const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();
    pass.setPipeline(this.compute);pass.setBindGroup(0,group);pass.dispatchWorkgroups(this.tx,this.ty);pass.end();
    encoder.copyBufferToBuffer(this.status,0,this.statusRead,0,4);
    d.queue.submit([encoder.finish()]);
    await this.statusRead.mapAsync(GPUMapMode.READ);
    const status=new Uint32Array(this.statusRead.getMappedRange())[0];this.statusRead.unmap();
    this.alive();check(status===0,'RSS_WEBGPU_LAYER_OVERFLOW');
    this.valid=true;
    return {ms:performance.now()-start,binMs,poseBytes,tileBytes,staticBytes:this.staticBytes,denseTexelBytes:this.denseTexelBytes,residentTexelBytes:this.residentTexelBytes,readbackBytes:4};
  }
  present(mask=false){
    this.alive();check(this.valid&&this.context,'RSS_WEBGPU_FRAME_NOT_READY');
    const d=this.device;
    d.queue.writeBuffer(this.settings,0,new Uint32Array([mask?1:0,0,0,0]));
    const encoder=d.createCommandEncoder();
    const pass=encoder.beginRenderPass({colorAttachments:[{
      view:this.context.getCurrentTexture().createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:0}}]});
    pass.setPipeline(this.display);pass.setBindGroup(0,this.displayGroup);pass.draw(3);pass.end();
    d.queue.submit([encoder.finish()]);
  }
  // Explicit diagnostic boundary only. Not called by the Studio display path.
  async diagnosticReadback(){
    this.alive();check(this.valid,'RSS_WEBGPU_FRAME_NOT_READY');
    const d=this.device,row=Math.ceil(this.w*4/256)*256,size=row*this.h;
    const a=d.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    const b=d.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    try{
      const enc=d.createCommandEncoder();
      for(const [texture,buffer] of [[this.rgba,a],[this.unknown,b]])
        enc.copyTextureToBuffer({texture},{buffer,bytesPerRow:row,rowsPerImage:this.h},[this.w,this.h]);
      d.queue.submit([enc.finish()]);
      await Promise.all([a.mapAsync(GPUMapMode.READ),b.mapAsync(GPUMapMode.READ)]);
      const rgba=new Uint8Array(this.w*this.h*4),unknown=new Uint8Array(this.w*this.h);
      const ar=new Uint8Array(a.getMappedRange()),br=new DataView(b.getMappedRange());
      for(let y=0;y<this.h;y++){
        rgba.set(ar.subarray(y*row,y*row+this.w*4),y*this.w*4);
        for(let x=0;x<this.w;x++)unknown[y*this.w+x]=br.getUint32(y*row+x*4,true);
      }
      a.unmap();b.unmap();return {rgba,unknown};
    }finally{a.destroy();b.destroy()}
  }
  destroy(){
    this.dead=true;this.valid=false;this.context?.unconfigure();
    for(const b of this.buffers)b.destroy();for(const t of this.textures)t.destroy();
    this.device.destroy();
  }
}
