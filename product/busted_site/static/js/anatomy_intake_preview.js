// Single-image design preview. The production gateway still requires two source
// observations at the base revision. Do not call it or present a fake result.
const input=document.querySelector('#sourceInput');
const zone=document.querySelector('#dropzone');
const preview=document.querySelector('#sourcePreview');
const count=document.querySelector('#viewCount');
const front=document.querySelector('#frontSlotFile');
const message=document.querySelector('#compileStatusMessage');
const stage=document.querySelector('#compileLiveStage');
const log=document.querySelector('#compilerLog');
let objectURL=null;let selection=0;
function clear(){selection++;preview.onerror=null;if(objectURL)URL.revokeObjectURL(objectURL);objectURL=null;preview.removeAttribute('src');zone.classList.remove('has-image');count.textContent='NO IMAGE';front.textContent='REQUIRED';}
function select(files){clear();const selected=[...(files||[])];if(selected.length!==1||!['image/png','image/jpeg','image/webp'].includes(selected[0].type)){input.value='';message.textContent='Choose exactly one PNG, JPEG or WebP character image.';stage.textContent='AWAITING SOURCE';return;}const file=selected[0],generation=selection;objectURL=URL.createObjectURL(file);preview.src=objectURL;zone.classList.add('has-image');count.textContent='1 IMAGE';front.textContent=file.name;stage.textContent='SOURCE SELECTED';message.textContent='Artwork selected locally. Single-image compilation is not connected in this preview.';log.textContent='Local source preview only. No compile request was sent.';preview.onerror=()=>{if(generation!==selection)return;clear();input.value='';message.textContent='This image could not be decoded.';stage.textContent='AWAITING SOURCE';};}
input.addEventListener('change',()=>select(input.files));for(const event of ['dragenter','dragover'])zone.addEventListener(event,e=>{e.preventDefault();zone.classList.add('drag');});for(const event of ['dragleave','drop'])zone.addEventListener(event,e=>{e.preventDefault();zone.classList.remove('drag');});zone.addEventListener('drop',e=>{const files=e.dataTransfer.files;input.value='';select(files);});window.addEventListener('pagehide',()=>{if(objectURL)URL.revokeObjectURL(objectURL);});document.querySelector('#awaken').disabled=true;document.querySelector('#compileAvailability').textContent='RESEARCH PREVIEW · SINGLE-IMAGE GATEWAY NOT CONNECTED';