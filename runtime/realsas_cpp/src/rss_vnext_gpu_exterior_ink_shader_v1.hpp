#pragma once
// Exact four-connected exterior semantics of CPU illustration policy.
// Three GPU dispatches: initialize, union empty neighbors, shade exterior.
// No morphological dilation into enclosed holes; no CPU image readback.
namespace realsas::rss_gpu_v1 {
inline constexpr const char* exterior_ink_shader=R"GLSL(
#version 430 core
layout(local_size_x=8,local_size_y=8) in;
layout(rgba8,binding=0) uniform readonly image2D source_rgba;
layout(r8ui,binding=1) uniform readonly uimage2D source_unknown;
layout(rgba8,binding=2) uniform writeonly image2D ink_rgba;
layout(std430,binding=0) coherent buffer Parents { uint parent[]; };
layout(std430,binding=5) coherent buffer Status { uint status; };
uniform uint width,height,phase,radius;
uniform uvec3 ink_color;
const uint BLOCKED=0xffffffffu;
uint address(uvec2 p){return 1u+p.y*width+p.x;}
uint load_parent(uint x){return atomicAdd(parent[x],0u);}
uint root(uint x){
    // Parents only decrease. Path splitting accelerates concurrent union;
    // bounded traversal failure invalidates the entire frame.
    for(uint k=0u;k<4096u;++k){
        uint p=load_parent(x);
        if(p==x||p==BLOCKED)return p;
        uint g=load_parent(p);
        if(g<p)atomicMin(parent[x],g);
        x=p;
    }
    atomicOr(status,4u);
    return BLOCKED;
}
void unite(uint a,uint b){
    for(uint k=0u;k<256u;++k){
        uint ra=root(a),rb=root(b);
        if(ra==BLOCKED||rb==BLOCKED||ra==rb)return;
        uint hi=max(ra,rb),lo=min(ra,rb);
        if(atomicCompSwap(parent[hi],hi,lo)==hi)return;
    }
    atomicOr(status,4u);
}
void main(){
    uvec2 p=gl_GlobalInvocationID.xy;
    if(p.x>=width||p.y>=height)return;
    ivec2 xy=ivec2(p);
    uint a=address(p);
    vec4 base=imageLoad(source_rgba,xy);
    uint unknown=imageLoad(source_unknown,xy).r;
    if(phase==0u){
        if(a==1u)parent[0]=0u;
        parent[a]=(base.a==0.&&unknown==0u)?a:BLOCKED;
        return;
    }
    if(phase==1u){
        if(load_parent(a)==BLOCKED)return;
        if(p.x==0u||p.y==0u||p.x+1u==width||p.y+1u==height)unite(a,0u);
        if(p.x+1u<width)unite(a,a+1u);
        if(p.y+1u<height)unite(a,a+width);
        return;
    }
    // Read only the original raster; never recursively grow new ink.
    if(load_parent(a)!=BLOCKED&&root(a)==0u){
        float alpha=0.;bool unresolved=false;
        int r=int(radius);
        for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x){
            if(x*x+y*y>r*r)continue;
            ivec2 q=xy+ivec2(x,y);
            if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,ivec2(width,height))))continue;
            unresolved=unresolved||imageLoad(source_unknown,q).r!=0u;
            alpha=max(alpha,imageLoad(source_rgba,q).a);
        }
        if(!unresolved&&alpha>0.)base=vec4(vec3(ink_color)/255.,alpha);
    }
    imageStore(ink_rgba,xy,base);
}
)GLSL";
}
