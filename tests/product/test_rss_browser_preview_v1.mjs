import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {dirname,join} from 'node:path';
const [modulePath,archivePath,outDir]=process.argv.slice(2);
const {default:factory}=await import(pathToFileURL(modulePath).href);
const mod=await factory({wasmBinary:await readFile(join(dirname(modulePath),'rss_preview_v1.wasm'))});
const raw=await readFile(archivePath);
function open(bytes){
  const p=mod._malloc(bytes.length);
  assert.ok(p);
  try{mod.HEAPU8.set(bytes,p);return mod._rss_browser_open(p,bytes.length)}
  finally{mod._free(p)}
}
assert.equal(open(raw),1,mod.UTF8ToString(mod._rss_browser_error()));
const w=mod._rss_browser_width(),h=mod._rss_browser_height();
assert.equal(w,96);assert.equal(h,96);
assert.equal(mod._rss_browser_frames(),2);
assert.ok([1,8].includes(mod._rss_browser_views()));
for(const frame of [0,1])for(const view of [0,mod._rss_browser_views()-1])for(const ink of [0,1]){
  assert.equal(mod._rss_browser_render(frame,view,ink),1,mod.UTF8ToString(mod._rss_browser_error()));
  const p=mod._rss_browser_rgba(),u=mod._rss_browser_unknown();
  assert.ok(p&&u);
  const prefix=join(outDir,'wasm-'+frame+'-'+view+'-'+ink);
  await writeFile(prefix+'.rgba',mod.HEAPU8.slice(p,p+w*h*4));
  await writeFile(prefix+'.unknown',mod.HEAPU8.slice(u,u+w*h));
}
assert.equal(mod._rss_browser_render(99,0,0),0);
assert.equal(mod._rss_browser_rgba(),0);
const corrupt=Buffer.from(raw);corrupt[corrupt.length-1]^=1;
assert.equal(open(corrupt),0);
assert.equal(mod._rss_browser_frames(),0);
assert.equal(mod._rss_browser_rgba(),0);
assert.equal(open(raw),1);
mod._rss_browser_close();
assert.equal(mod._rss_browser_frames(),0);
console.log('RSS_BROWSER_NATIVE_WASM_SESSION_PASS');
