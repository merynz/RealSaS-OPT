#pragma once
// OpenGL 4.3 compute candidate. One invocation per pixel; all global faces
// in its tile compete in the SAME depth/alpha stack, regardless of UV page.
// Exact CPU proof stays independent. Float arithmetic is display candidate.
namespace realsas::rss_gpu_v1 {
inline constexpr const char* shader_source=R"GLSL(
#version 430 core
layout(local_size_x=8,local_size_y=8) in;
// Canonical topology and UV are immutable across poses. A shared indexed
// vertex is uploaded once per frame, not duplicated for every face corner.
struct Face {
    uvec4 page;    // texel word offset, width, height, storage mode
    uvec4 vertex;  // canonical vertex indices, reserved
    vec4 uv0;
    vec4 uv1;
    vec4 uv2;
};
layout(std430,binding=0) readonly buffer Pose { vec4 positions[]; };
layout(std430,binding=1) readonly buffer Meta { Face meta[]; };
layout(std430,binding=2) readonly buffer Texels { uint tex[]; };
layout(std430,binding=3) readonly buffer Tiles { uvec2 ranges[]; };
layout(std430,binding=4) readonly buffer Indices { uint indices[]; };
// Native presentation textures: straight RGBA8 and separate integer
// unknown mask. Only the four-byte frame status is read by the host.
layout(rgba8,binding=0) uniform writeonly image2D output_rgba;
layout(r8ui,binding=1) uniform writeonly uimage2D output_unknown;
layout(std430,binding=5) buffer FrameStatus { uint overflow; };
// Same transitive precedence relation as the CPU Graphics state. First
// face_count words are face->fragment; the remainder is a packed row bitset.
layout(std430,binding=6) readonly buffer Precedence { uint order_data[]; };
uniform uint width,height,tiles_x,axis_samples,preserve_source,opaque_only;
uniform uint order_enabled,order_face_count,order_stride;
#ifdef RSS_BASE_COLOR
// One additional SSBO: posed corner normals in the same frame as light.
layout(std430,binding=7) readonly buffer PosedNormals { vec4 corner_normals[]; };
uniform uint shade_mode,shade_bands,shade_two_sided;
uniform vec3 shade_light;
uniform float shade_ambient;
#endif
bool precedes(uint a,uint b){
    uint fa=order_data[a],fb=order_data[b];
    if(fa==fb)return false;
    return (order_data[order_face_count+fa*order_stride+fb/32u]&(1u<<(fb%32u)))!=0u;
}
bool depth_before(float a,uint ai,float b,uint bi){
    return a<b-1e-9||(abs(a-b)<=1e-9&&ai<bi);
}
const float EPS=1e-7;
float orient(vec2 a,vec2 b,vec2 p){
    vec2 d=b-a,e=p-a;return d.x*e.y-d.y*e.x;
}
bool top_left(vec2 a,vec2 b){return b.y<a.y||(b.y==a.y&&b.x>a.x);}
bool edge_ok(float e,bool inc){return e>EPS||(abs(e)<=EPS&&inc);}
vec4 rgba(uint word){return unpackUnorm4x8(word);}
struct Color {vec4 value;uint authority;};
Color unknown_color(){return Color(vec4(0),0u);}
bool chart_inside(vec2 a,vec2 b,vec2 c,vec2 p,float area){
    vec3 w=vec3(orient(b,c,p),orient(c,a,p),orient(a,b,p))/area;
    return all(greaterThanEqual(w,vec3(-EPS)))&&all(lessThanEqual(w,vec3(1.+EPS)));
}
// Decode one texel with a bounded number of word loads. Never change
// chart footprint, interpolation weights or authority priority.
uvec4 texel_address(uvec4 m,uvec2 p){
    uint at=m.x;
    if(m.w==0u){at+=5u*(p.y*m.y+p.x);return uvec4(at,tex[at+4u],0u,0u);}
    uint d=tex[at+(p.y/8u)*((m.y+7u)/8u)+p.x/8u];
    at+=d&0x3fffffffu;
    uint mode=d>>30u,i=(p.y%8u)*8u+p.x%8u;
    if(mode==1u)at+=8u+5u*((tex[at+i/8u]>>((i%8u)*4u))&15u);
    else if(mode==2u)at+=16u+5u*((tex[at+i/4u]>>((i%4u)*8u))&255u);
    else if(mode==3u){
        uint e=(tex[at+i/2u]>>((i%2u)*16u))&65535u;
        return uvec4(at+32u+(e>>5u),e&31u,1u,0u);
    }
    return uvec4(at,tex[at+4u],0u,0u);
}
uint texel_layer(uvec4 addr,uint l){
    uint offset=addr.z==0u?l:uint(bitCount(addr.y&((1u<<l)-1u)));
    return tex[addr.x+offset];
}
#ifdef RSS_BASE_COLOR
// Independent appearance words per texel:
// word0 = R16|G16<<16; word1 = B16|base-known<<16;
// word2 = opacity16|opacity-known<<16. Not legacy beauty RGBA.
Color sample_face(uint f,vec3 bary){
    uvec4 m=meta[f].page;
    vec2 a=meta[f].uv0.xy,b=meta[f].uv1.xy,c=meta[f].uv2.xy;
    float area=orient(a,b,c);
    if(abs(area)<=1e-15)return unknown_color();
    vec2 dim=vec2(m.yz),g=(a*bary.x+b*bary.y+c*bary.z)*dim-.5;
    ivec2 low=ivec2(floor(g));vec2 t=g-vec2(low);
    vec4 weights=vec4((1.-t.x)*(1.-t.y),t.x*(1.-t.y),(1.-t.x)*t.y,t.x*t.y);
    vec3 rgb=vec3(0);float mass=0.,alpha=0.,amass=0.;bool opacity_unknown=false;
    for(int i=0;i<4;++i){
        float w=weights[i];if(w<=1e-12)continue;
        ivec2 xy=low+ivec2(i%2,i/2);
        if(any(lessThan(xy,ivec2(0)))||any(greaterThanEqual(xy,ivec2(m.yz)))||
           !chart_inside(a,b,c,(vec2(xy)+.5)/dim,area))continue;
        uint at=m.x+3u*(uint(xy.y)*m.y+uint(xy.x));
        uint rg=tex[at],bl=tex[at+1u],al=tex[at+2u];
        if((bl&65536u)!=0u){rgb+=w*vec3(float(rg&65535u),float(rg>>16u),float(bl&65535u))/65535.;mass+=w;}
        if((al&65536u)!=0u){alpha+=w*float(al&65535u)/65535.;amass+=w;}
        else opacity_unknown=true;
    }
    if(opacity_unknown||amass<=1e-12)return unknown_color();
    alpha=clamp(alpha/amass,0.,1.);
    if(alpha<=1e-12)return Color(vec4(0),4u);
    if(mass<=1e-12)return unknown_color();
    rgb=clamp(rgb/mass,0.,1.);
    if(shade_mode!=0u){
        vec3 n=bary.x*corner_normals[3u*f].xyz+bary.y*corner_normals[3u*f+1u].xyz+bary.z*corner_normals[3u*f+2u].xyz;
        float len=length(n),ll=length(shade_light);
        if(isnan(len)||isinf(len)||len<=1e-12||isnan(ll)||isinf(ll)||ll<=1e-12)return unknown_color();
        float d=dot(n/len,shade_light/ll);
        if(shade_two_sided!=0u)d=abs(d);
        d=clamp(d,0.,1.);
        if(shade_mode==1u)d=min(floor(d*float(shade_bands)),float(shade_bands-1u))/float(shade_bands-1u);
        rgb*=shade_ambient+(1.-shade_ambient)*d;
    }
    return Color(vec4(rgb,alpha),4u);
}
vec3 display_encode(vec3 x){
    x=clamp(x,0.,1.);
    return mix(1.055*pow(x,vec3(1./2.4))-.055,12.92*x,lessThanEqual(x,vec3(.0031308)));
}
#else
Color sample_face(uint f,vec3 bary){
    uvec4 m=meta[f].page;
    vec2 a=meta[f].uv0.xy,b=meta[f].uv1.xy,c=meta[f].uv2.xy;
    float area=orient(a,b,c);
    if(abs(area)<=1e-15)return unknown_color();
    vec2 dim=vec2(m.yz),g=(a*bary.x+b*bary.y+c*bary.z)*dim-.5;
    ivec2 low=ivec2(floor(g));
    vec2 t=g-vec2(low);
    vec4 weights=vec4((1.-t.x)*(1.-t.y),t.x*(1.-t.y),(1.-t.x)*t.y,t.x*t.y);
    vec4 sums[4];float masses[4];bool full[2];
    for(int l=0;l<4;++l){sums[l]=vec4(0);masses[l]=0.;}
    full[0]=true;full[1]=true;
    bool conflict=false;
    for(int i=0;i<4;++i){
        float w=weights[i];if(w<=1e-12)continue;
        ivec2 xy=low+ivec2(i%2,i/2);
        if(any(lessThan(xy,ivec2(0)))||any(greaterThanEqual(xy,ivec2(m.yz)))||
           !chart_inside(a,b,c,(vec2(xy)+.5)/dim,area)){
            full[0]=false;full[1]=false;continue;
        }
        uvec4 addr=texel_address(m,uvec2(xy));
        uint flags=addr.y;
        conflict=conflict||((flags&16u)!=0u);
        for(int l=0;l<4;++l){
            if((flags&(1u<<uint(l)))!=0u){
                sums[l]+=w*rgba(texel_layer(addr,uint(l)));masses[l]+=w;
            }else if(l<2)full[l]=false;
        }
    }
    if(preserve_source!=0u&&!conflict){
        bool s0=full[0]&&masses[0]>1e-12,s1=full[1]&&masses[1]>1e-12;
        if(s0&&s1){
            vec4 x=sums[0]/masses[0],y=sums[1]/masses[1];
            if(all(equal(x,y)))return Color(x,1u);
        }else if(s0)return Color(sums[0]/masses[0],1u);
        else if(s1)return Color(sums[1]/masses[1],1u);
    }
    if(masses[3]>1e-12)return Color(sums[3]/masses[3],3u);
    if(masses[2]>1e-12)return Color(sums[2]/masses[2],2u);
    return unknown_color();
}
#endif
uvec4 quantize(vec4 c){return uvec4(floor(clamp(c,0.,1.)*255.+.5));}
void main(){
    uvec2 p=gl_GlobalInvocationID.xy;
    if(p.x>=width||p.y>=height)return;
    uvec2 range=ranges[(p.y/8u)*tiles_x+p.x/8u];
#ifdef RSS_BASE_COLOR
    vec4 linear_total=vec4(0);
#else
    uvec4 total=uvec4(0);
#endif
    uint flags=0u;
    for(uint sy=0u;sy<axis_samples;++sy)for(uint sx=0u;sx<axis_samples;++sx){
        vec2 center=vec2(p)+(vec2(sx,sy)+.5)/float(axis_samples);
        // Bounded local sorted stack. Unknown remains a physical occluder;
        // known alpha=0 contributes no hit. Overflow is reported, not dropped.
        float z[32];uint id[32];vec4 colors[32];uint auth[32];int count=0;
        float nearest=3.4e38;uint nearest_face=0xffffffffu;vec3 nearest_bary=vec3(0);
        for(uint j=0u;j<range.y;++j){
            uint f=indices[range.x+j];
            uvec3 vertex=meta[f].vertex.xyz;
            vec3 a=positions[vertex.x].xyz,b=positions[vertex.y].xyz,c=positions[vertex.z].xyz;
            float area=orient(a.xy,b.xy,c.xy);
            if(abs(area)<=1e-12)continue;
            float s=area>0.?1.:-1.;
            vec3 e=vec3(orient(b.xy,c.xy,center),orient(c.xy,a.xy,center),orient(a.xy,b.xy,center));
            if(!edge_ok(s*e.x,area>0.?top_left(b.xy,c.xy):top_left(c.xy,b.xy))||
               !edge_ok(s*e.y,area>0.?top_left(c.xy,a.xy):top_left(a.xy,c.xy))||
               !edge_ok(s*e.z,area>0.?top_left(a.xy,b.xy):top_left(b.xy,a.xy)))continue;
            vec3 bary=e/area;
            float depth=dot(bary,vec3(a.z,b.z,c.z));
#ifndef RSS_BASE_COLOR
            if(opaque_only!=0u&&order_enabled==0u){
                // Every known texel has alpha=255; missing support is an
                // unknown occluder. Only the first geometric hit needs UV.
                if(++count>32){flags|=2u;break;}
                if(depth<nearest-1e-9||(abs(depth-nearest)<=1e-9&&f<nearest_face)){
                    nearest=depth;nearest_face=f;nearest_bary=bary;
                }
                continue;
            }
#endif
            Color color=sample_face(f,bary);
            if(color.authority!=0u&&color.value.a<=1e-12)continue;
            if(count==32){flags|=2u;break;}
            int k=count++;
            // Preserve canonical hit enumeration. Pairwise comparator sorting
            // is not a valid topological ordering for a partial relation.
            z[k]=depth;id[k]=f;colors[k]=color.value;auth[k]=color.authority;
        }
#ifndef RSS_BASE_COLOR
        if(opaque_only!=0u&&order_enabled==0u){
            if(nearest_face!=0xffffffffu){
                Color c=sample_face(nearest_face,nearest_bary);
                if(c.authority==0u)flags|=1u;
                else {uvec4 q=quantize(c.value);total+=uvec4(q.rgb*q.a,q.a);}
            }
            continue;
        }
#endif
        // CPU-equivalent Kahn selection: among eligible hits choose the
        // nearest (face ID tie break). Incomparable fragments retain depth.
        uint parents[32];
        uint remaining=0u;
        for(int i=0;i<count;++i){
            remaining|=1u<<uint(i);
            parents[i]=0u;
            if(order_enabled!=0u)for(int j=0;j<count;++j){
                if(i!=j&&precedes(id[j],id[i]))parents[i]|=1u<<uint(j);
            }
        }
        vec4 accum=vec4(0);float trans=1.;bool blocked=false;
        for(int step=0;step<count;++step){
            int k=-1;
            for(int i=0;i<count;++i){
                if((remaining&(1u<<uint(i)))==0u||(parents[i]&remaining)!=0u)continue;
                if(k<0)k=i;
                else if(depth_before(z[i],id[i],z[k],id[k]))k=i;
            }
            if(k<0){flags|=8u;break;}
            remaining&=~(1u<<uint(k));
            // Still validate the full order after an opaque/unknown hit.
            if(blocked||trans<=1e-12)continue;
            if(auth[k]==0u){flags|=1u;blocked=true;continue;}
            float a=trans*colors[k].a;
            accum+=vec4(colors[k].rgb*a,a);
            trans*=1.-colors[k].a;
        }
#ifdef RSS_BASE_COLOR
        linear_total+=accum;
#else
        uvec4 q=quantize(vec4(accum.a>1e-12?accum.rgb/accum.a:vec3(0),accum.a));
        total+=uvec4(q.rgb*q.a,q.a);
#endif
    }
    uint n=axis_samples*axis_samples;
#ifndef RSS_BASE_COLOR
    uvec3 rgb=total.a>0u?(total.rgb+total.a/2u)/total.a:uvec3(0);
#endif
    // Overflow invalidates the WHOLE frame; never publish a truncated
    // layer stack. Still write every pixel so no old contents can leak.
    if((flags&10u)!=0u)atomicOr(overflow,flags&10u);
#ifdef RSS_BASE_COLOR
    uvec4 q=quantize(vec4(linear_total.a>1e-12?display_encode(linear_total.rgb/linear_total.a):vec3(0),linear_total.a/float(n)));
#else
    uvec4 q=uvec4(rgb,(total.a+n/2u)/n);
#endif
    imageStore(output_rgba,ivec2(p),vec4(q)/255.);
    imageStore(output_unknown,ivec2(p),uvec4(flags&1u,0u,0u,0u));
}
)GLSL";
}
