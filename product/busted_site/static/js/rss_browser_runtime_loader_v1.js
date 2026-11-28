// Shared browser bootstrap; distinguish module delivery from Wasm startup.
// The same path is used by the production worker and browser conformance.
let runtimePromise;
async function load(){
  const moduleURL=new URL('../wasm/rss_preview_v1.mjs',import.meta.url);
  const wasmURL=new URL('../wasm/rss_preview_v1.wasm',import.meta.url);
  let factory;
  try{
    // Explicit MIME preflight yields a useful error even when module
    // evaluation only exposes a generic worker ErrorEvent.
    const headers=await fetch(moduleURL,{method:'GET',cache:'no-store'});
    if(!headers.ok)throw Error('HTTP '+headers.status);
    const mime=(headers.headers.get('Content-Type')||'').split(';')[0].trim().toLowerCase();
    if(!['text/javascript','application/javascript','application/ecmascript','text/ecmascript'].includes(mime))
      throw Error('Unexpected module MIME '+mime);
    await headers.body?.cancel();
    ({default:factory}=await import(moduleURL.href));
    if(typeof factory!=='function')throw Error('Missing modularized factory');
  }catch(e){throw Error('RSS_BROWSER_MODULE_LOAD: '+String(e?.stack||e))}
  let wasmBinary;
  try{
    const response=await fetch(wasmURL,{cache:'no-store'});
    if(!response.ok)throw Error('HTTP '+response.status);
    wasmBinary=new Uint8Array(await response.arrayBuffer());
    if(wasmBinary.length<8||wasmBinary[0]!==0||wasmBinary[1]!==97||wasmBinary[2]!==115||wasmBinary[3]!==109)
      throw Error('Invalid Wasm header');
  }catch(e){throw Error('RSS_BROWSER_WASM_FETCH: '+String(e?.stack||e))}
  try{
    const mod=await factory({wasmBinary,locateFile:name=>new URL('../wasm/'+name,import.meta.url).href});
    if(typeof mod._rss_browser_open!=='function'||!mod.HEAPU8)
      throw Error('Native browser ABI missing');
    return mod;
  }catch(e){throw Error('RSS_BROWSER_WASM_INIT: '+String(e?.stack||e))}
}
export function loadRSSBrowserRuntimeV1(){
  if(!runtimePromise)runtimePromise=load();
  return runtimePromise;
}
