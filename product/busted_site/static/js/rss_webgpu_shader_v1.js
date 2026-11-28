// Physical-depth virtual archive presentation only. Same packed chart
// sampling and global hit semantics as native GL. No source truth claim.
export const rasterWGSL=`
struct Face {
 page:vec4<u32>, vertex:vec4<u32>, uv0:vec4<f32>, uv1:vec4<f32>, uv2:vec4<f32>,
}
struct Params { width:u32,height:u32,tiles_x:u32,opaque:u32 }
struct Color { value:vec4<f32>, authority:u32 }
@group(0) @binding(0) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> faces:array<Face>;
@group(0) @binding(2) var<storage,read> texels:array<u32>;
@group(0) @binding(3) var<storage,read> ranges:array<vec2<u32>>;
@group(0) @binding(4) var<storage,read> indices:array<u32>;
@group(0) @binding(5) var<storage,read_write> overflow:atomic<u32>;
@group(0) @binding(6) var<uniform> params:Params;
@group(0) @binding(7) var output_rgba:texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(8) var output_unknown:texture_storage_2d<r32uint,write>;
const EPS=1e-7;
fn orient(a:vec2<f32>,b:vec2<f32>,p:vec2<f32>)->f32 {
 let d=b-a;let e=p-a;return d.x*e.y-d.y*e.x;
}
fn top_left(a:vec2<f32>,b:vec2<f32>)->bool {
 return b.y<a.y||(b.y==a.y&&b.x>a.x);
}
fn edge_ok(e:f32,inc:bool)->bool{return e>EPS||(abs(e)<=EPS&&inc);}
fn before(a:f32,ai:u32,b:f32,bi:u32)->bool{
 return a<b-1e-9||(abs(a-b)<=1e-9&&ai<bi);
}
fn chart_inside(a:vec2<f32>,b:vec2<f32>,c:vec2<f32>,p:vec2<f32>,area:f32)->bool{
 let w=vec3<f32>(orient(b,c,p),orient(c,a,p),orient(a,b,p))/area;
 return all(w>=vec3<f32>(-EPS))&&all(w<=vec3<f32>(1.+EPS));
}
fn texel_address(m:vec4<u32>,p:vec2<u32>)->vec3<u32>{
 var at=m.x;
 if(m.w==0u){at+=5u*(p.y*m.y+p.x);return vec3<u32>(at,texels[at+4u],0u);}
 let d=texels[at+(p.y/8u)*((m.y+7u)/8u)+p.x/8u];
 at+=d&0x3fffffffu;
 let mode=d>>30u;let i=(p.y%8u)*8u+p.x%8u;
 if(mode==1u){at+=8u+5u*((texels[at+i/8u]>>((i%8u)*4u))&15u);}
 else if(mode==2u){at+=16u+5u*((texels[at+i/4u]>>((i%4u)*8u))&255u);}
 else if(mode==3u){
   let e=(texels[at+i/2u]>>((i%2u)*16u))&65535u;
   return vec3<u32>(at+32u+(e>>5u),e&31u,1u);
 }
 return vec3<u32>(at,texels[at+4u],0u);
}
fn texel_layer(addr:vec3<u32>,l:u32)->u32{
 let offset=select(l,countOneBits(addr.y&((1u<<l)-1u)),addr.z!=0u);
 return texels[addr.x+offset];
}
fn sample_face(f:u32,bary:vec3<f32>)->Color{
 let face=faces[f];let m=face.page;
 let a=face.uv0.xy;let b=face.uv1.xy;let c=face.uv2.xy;
 let area=orient(a,b,c);
 if(abs(area)<=1e-15){return Color(vec4<f32>(0.),0u);}
 let dim=vec2<f32>(m.yz);
 let g=(a*bary.x+b*bary.y+c*bary.z)*dim-.5;
 let low=vec2<i32>(floor(g));let t=g-vec2<f32>(low);
 let weights=vec4<f32>((1.-t.x)*(1.-t.y),t.x*(1.-t.y),(1.-t.x)*t.y,t.x*t.y);
 var sums:array<vec4<f32>,4>;var masses:array<f32,4>;
 var full=array<bool,2>(true,true);var conflict=false;
 for(var i=0u;i<4u;i++){
   let w=weights[i];if(w<=1e-12){continue;}
   let xy=low+vec2<i32>(i32(i%2u),i32(i/2u));
   if(any(xy<vec2<i32>(0))||any(xy>=vec2<i32>(m.yz))||
      !chart_inside(a,b,c,(vec2<f32>(xy)+.5)/dim,area)){
     full[0]=false;full[1]=false;continue;
   }
   let addr=texel_address(m,vec2<u32>(xy));let flags=addr.y;
   conflict=conflict||((flags&16u)!=0u);
   for(var l=0u;l<4u;l++){
     if((flags&(1u<<l))!=0u){
       sums[l]+=w*unpack4x8unorm(texel_layer(addr,l));masses[l]+=w;
     }else if(l<2u){full[l]=false;}
   }
 }
 if(!conflict){
   let s0=full[0]&&masses[0]>1e-12;let s1=full[1]&&masses[1]>1e-12;
   if(s0&&s1){
     let x=sums[0]/masses[0];let y=sums[1]/masses[1];
     if(all(x==y)){return Color(x,1u);}
   }else if(s0){return Color(sums[0]/masses[0],1u);}
   else if(s1){return Color(sums[1]/masses[1],1u);}
 }
 if(masses[3]>1e-12){return Color(sums[3]/masses[3],3u);}
 if(masses[2]>1e-12){return Color(sums[2]/masses[2],2u);}
 return Color(vec4<f32>(0.),0u);
}
fn quantize(c:vec4<f32>)->vec4<u32>{return vec4<u32>(floor(clamp(c,vec4<f32>(0.),vec4<f32>(1.))*255.+.5));}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let p=gid.xy;
 if(p.x>=params.width||p.y>=params.height){return;}
 let range=ranges[(p.y/8u)*params.tiles_x+p.x/8u];
 var total=vec4<u32>(0u);var flags=0u;
 for(var sy=0u;sy<2u;sy++){for(var sx=0u;sx<2u;sx++){
   let center=vec2<f32>(p)+(vec2<f32>(f32(sx),f32(sy))+.5)/2.;
   var z:array<f32,32>;var ids:array<u32,32>;var colors:array<Color,32>;
   var count=0u;var nearest=3.4e38;var nearest_face=0xffffffffu;var nearest_bary=vec3<f32>(0.);
   for(var j=0u;j<range.y;j++){
     let f=indices[range.x+j];let v=faces[f].vertex.xyz;
     let a=positions[v.x].xyz;let b=positions[v.y].xyz;let c=positions[v.z].xyz;
     let area=orient(a.xy,b.xy,c.xy);if(abs(area)<=1e-12){continue;}
     let positive=area>0.;let sign=select(-1.,1.,positive);
     let e=vec3<f32>(orient(b.xy,c.xy,center),orient(c.xy,a.xy,center),orient(a.xy,b.xy,center));
     if(!edge_ok(sign*e.x,select(top_left(c.xy,b.xy),top_left(b.xy,c.xy),positive))||
        !edge_ok(sign*e.y,select(top_left(a.xy,c.xy),top_left(c.xy,a.xy),positive))||
        !edge_ok(sign*e.z,select(top_left(b.xy,a.xy),top_left(a.xy,b.xy),positive))){continue;}
     let bary=e/area;let depth=dot(bary,vec3<f32>(a.z,b.z,c.z));
     if(params.opaque!=0u){
       count++;if(count>32u){flags|=2u;break;}
       if(before(depth,f,nearest,nearest_face)){nearest=depth;nearest_face=f;nearest_bary=bary;}
       continue;
     }
     let color=sample_face(f,bary);
     if(color.authority!=0u&&color.value.a<=1e-12){continue;}
     if(count==32u){flags|=2u;break;}
     // Stable physical-depth sort, canonical IDs break ties.
     var k=count;count++;
     while(k>0u){
       if(!before(depth,f,z[k-1u],ids[k-1u])){break;}
       z[k]=z[k-1u];ids[k]=ids[k-1u];colors[k]=colors[k-1u];k--;
     }
     z[k]=depth;ids[k]=f;colors[k]=color;
   }
   if(params.opaque!=0u){
     if(nearest_face!=0xffffffffu){
       let c=sample_face(nearest_face,nearest_bary);
       if(c.authority==0u){flags|=1u;}else{let q=quantize(c.value);total+=vec4<u32>(q.rgb*q.a,q.a);}
     }
     continue;
   }
   var accum=vec4<f32>(0.);var trans=1.;
   for(var k=0u;k<count;k++){
     let c=colors[k];
     if(c.authority==0u){flags|=1u;break;}
     let alpha=trans*c.value.a;accum+=vec4<f32>(c.value.rgb*alpha,alpha);
     trans*=1.-c.value.a;if(trans<=1e-12){break;}
   }
   var rgb=vec3<f32>(0.);
   if(accum.a>1e-12){rgb=accum.rgb/accum.a;}
   let q=quantize(vec4<f32>(rgb,accum.a));total+=vec4<u32>(q.rgb*q.a,q.a);
 }}
 var rgb=vec3<u32>(0u);
 if(total.a>0u){rgb=(total.rgb+total.a/2u)/total.a;}
 if((flags&2u)!=0u){atomicOr(&overflow,2u);}
 textureStore(output_rgba,vec2<i32>(p),vec4<f32>(vec4<u32>(rgb,(total.a+2u)/4u))/255.);
 textureStore(output_unknown,vec2<i32>(p),vec4<u32>(flags&1u,0u,0u,0u));
}
`;
export const displayWGSL=`
@group(0) @binding(0) var color_tex:texture_2d<f32>;
@group(0) @binding(1) var unknown_tex:texture_2d<u32>;
@group(0) @binding(2) var<uniform> settings:vec4<u32>;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
 var p=array<vec2<f32>,3>(vec2<f32>(-1.,-1.),vec2<f32>(3.,-1.),vec2<f32>(-1.,3.));
 return vec4<f32>(p[i],0.,1.);
}
@fragment fn fs(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
 let xy=vec2<i32>(p.xy);
 let c=textureLoad(color_tex,xy,0);
 let premul=vec4<f32>(c.rgb*c.a,c.a);
 if(settings.x!=0u&&textureLoad(unknown_tex,xy,0).r!=0u){
   let tint=vec4<f32>(1.,90./255.,190./255.,175./255.);
   return vec4<f32>(tint.rgb*tint.a+premul.rgb*(1.-tint.a),tint.a+premul.a*(1.-tint.a));
 }
 return premul;
}
`;
