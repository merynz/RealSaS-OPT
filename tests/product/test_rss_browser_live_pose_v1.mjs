import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {dirname,join} from 'node:path';
const [modulePath,archivePath,posePath,out]=process.argv.slice(2);
const {default:factory}=await import(pathToFileURL(modulePath).href);
const m=await factory({wasmBinary:await readFile(modulePath.replace(/\.mjs$/,'.wasm'))});
function withBytes(bytes,fn){const p=m._malloc(bytes.length);assert.ok(p);try{m.HEAPU8.set(bytes,p);return fn(p,bytes.length)}finally{m._free(p)}}
assert.equal(withBytes(await readFile(archivePath),(p,n)=>m._rss_browser_open(p,n)),1,m.UTF8ToString(m._rss_browser_error()));
const pose=await readFile(posePath),w=m._rss_browser_width(),h=m._rss_browser_height();
function render(frame,view){
  assert.equal(m._rss_browser_render(frame,view,0),1,m.UTF8ToString(m._rss_browser_error()));
  const p=m._rss_browser_rgba(),u=m._rss_browser_unknown();
  assert.ok(p&&u);
  return [m.HEAPU8.slice(p,p+4*w*h),m.HEAPU8.slice(u,u+w*h)];
}
const before=render(0,0),other=render(1,0);
assert.equal(withBytes(pose,(p,n)=>m._rss_browser_set_live_pose(0,p,n)),1,m.UTF8ToString(m._rss_browser_error()));
for(const v of [0,7]){
  const [rgba,unknown]=render(0,v);
  await writeFile(join(out,'live-'+v+'.rgba'),rgba);
  await writeFile(join(out,'live-'+v+'.unknown'),unknown);
  if(v===0)assert.notDeepEqual(rgba,before[0]);
}
assert.deepEqual(render(1,0),other);
m._rss_browser_clear_live_pose();assert.deepEqual(render(0,0),before);
const bad=Buffer.from(pose);bad.writeUInt32LE(0xffffffff,36);
assert.equal(withBytes(bad,(p,n)=>m._rss_browser_set_live_pose(0,p,n)),0);
assert.deepEqual(render(0,0),before);
if(['RSPOSE03','RSPOSE04'].includes(pose.subarray(0,8).toString())){
  // Camera changes can be structurally valid but are not an authored pose.
  const changed=Buffer.from(pose),offset=36+12*pose.readUInt32LE(16);
  changed.writeDoubleLE(changed.readDoubleLE(offset)+.001,offset);
  assert.equal(withBytes(changed,(p,n)=>m._rss_browser_set_live_pose(0,p,n)),0);
  assert.match(m.UTF8ToString(m._rss_browser_error()),/LIVE_POSE_ADDRESS_DRIFT/);
  assert.deepEqual(render(0,0),before);
}
m._rss_browser_close();
console.log('RSS_BROWSER_LIVE_POSE_BINDING_PASS');
