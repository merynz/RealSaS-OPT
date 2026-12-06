// Educational, exact two-link planar IK. No model output or gateway calls.
const svg=document.querySelector('#ikStudy');
const x=document.querySelector('#ikX'),y=document.querySelector('#ikY'),state=document.querySelector('#ikState');
const L1=104,L2=90,ox=122,oy=158;
let dragging=false;
function draw(){
 const tx=Number(x.value),ty=Number(y.value),dx=tx-ox,dy=ty-oy,d=Math.hypot(dx,dy);
 const min=Math.abs(L1-L2),max=L1+L2,r=Math.max(min,Math.min(max,d)),a=Math.atan2(dy,dx);
 const theta2=-Math.acos(Math.max(-1,Math.min(1,(r*r-L1*L1-L2*L2)/(2*L1*L2))));
 const theta1=a-Math.atan2(L2*Math.sin(theta2),L1+L2*Math.cos(theta2));
 const ex=ox+L1*Math.cos(theta1),ey=oy+L1*Math.sin(theta1);
 const hx=ex+L2*Math.cos(theta1+theta2),hy=ey+L2*Math.sin(theta1+theta2);
 const path='M'+ox+' '+oy+'L'+ex+' '+ey+'L'+hx+' '+hy;
 for(const id of ['ikBone','ikBoneShadow','ikBoneAxis'])document.getElementById(id).setAttribute('d',path);
 for(const [id,cx,cy] of [['ikElbow',ex,ey],['ikHand',hx,hy]]){const el=document.getElementById(id);el.setAttribute('cx',cx);el.setAttribute('cy',cy);}
 document.getElementById('ikTarget').setAttribute('transform','translate('+tx+' '+ty+')');
 const label=document.getElementById('ikTargetLabel');label.setAttribute('x',tx>325?tx-65:tx+20);label.setAttribute('y',ty<30?ty+30:ty-17);
 const status=d<min-1e-6?'INNER LIMIT':d>max+1e-6?'REACH LIMIT':'REACHABLE';if(state.value!==status)state.value=status;
}
function point(e){const matrix=svg.getScreenCTM();if(!matrix)return;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse());x.value=String(Math.round(p.x));y.value=String(Math.round(p.y));draw();}
svg.addEventListener('pointerdown',e=>{if(e.button!==0)return;dragging=true;svg.setPointerCapture(e.pointerId);point(e);});svg.addEventListener('pointermove',e=>{if(dragging)point(e);});for(const name of ['pointerup','pointercancel','lostpointercapture'])svg.addEventListener(name,()=>{dragging=false;});
for(const input of [x,y])input.addEventListener('input',draw);document.querySelector('#ikReset').addEventListener('click',()=>{x.value='280';y.value='85';draw();});draw();
