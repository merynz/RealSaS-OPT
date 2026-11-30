#define RSS_ENABLE_GL_COMPUTE 1
#include "../src/rss_vnext_gpu_presentation_v1.hpp"
#include <iostream>
namespace gpu=realsas::rss_gpu_v1;
namespace inp=realsas::rss_gpu_base_color_v1;
namespace bc=realsas::rss_base_color_fragment_v1;
namespace pr=realsas::rss_base_color_presentation_v1;
namespace uv=realsas::rss_uv_v1;
namespace sh=realsas::rss_base_color_shader_v1;
static void need(bool b,const char* reason){if(!b)throw std::runtime_error(reason);}
int main(){
    gpu::Context context;
    realsas::graphics_v1::State g;g.canonical_mesh_binding_hash=std::string(64,'a');
    g.face_fragment_index={0,0};g.fragment_ids={"body"};g.views.push_back({0,{1},{0},{0}});
    uv::Texture t;t.width=16;t.height=8;t.faces=2;
    t.mesh_hash=g.canonical_mesh_binding_hash;t.atlas_cas_sha256=std::string(64,'b');
    t.face_uv={bc::UV{{{{2.5f/16,2.5f/8}},{{5.5f/16,2.5f/8}},{{2.5f/16,5.5f/8}}}},
               bc::UV{{{{10.5f/16,2.5f/8}},{{13.5f/16,2.5f/8}},{{10.5f/16,5.5f/8}}}}};
    bc::Page page;page.width=16;page.height=8;page.face_uv=t.face_uv;
    page.rgb.resize(16*8*3);page.support.assign(16*8,1);
    inp::OpacityPage a{t.atlas_cas_sha256,0,std::vector<std::uint16_t>(128),std::vector<std::uint8_t>(128,1)};
    t.inferred_rgba.resize(16*8*4);t.inferred_mask.assign(128,1);
    t.source_rgba.resize(2*128*4);t.source_mask.resize(2*128);t.conflict.resize(128);
    t.inferred_log_uncertainty_half.resize(128);
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<16;++x){
        const auto i=y*16+x;const auto c=x<8?0:2;
        page.rgb[3*i+c]=65535;a.alpha[i]=x<8?32768:65535;
        t.inferred_rgba[4*i+c]=255;t.inferred_rgba[4*i+3]=x<8?128:255;
    }
    inp::Input input{{{t.atlas_cas_sha256,0,page}},{a}};
    std::vector<std::array<std::uint32_t,3>> faces{{0,1,2},{3,4,5}};
    std::vector<uv::Projected> projected{{0,0,1},{6,0,1},{0,6,1},{0,0,2},{6,0,2},{0,6,2}};
    pr::PoseNormals pose;pose.posed_xyz={{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,0,1},{0,1,1}};
    auto opacity=[](unsigned f,const bc::Vec3&){return bc::Opacity{f==0?32768./65535.:1.,true};};
    realsas::rss_illustration_v1::Policy display;display.samples_per_axis=1;display.preserve_virtual_source=false;
    gpu::Metrics m;
    gpu::Session session(t,faces,&input);
    for(auto mode:{sh::Mode::Flat,sh::Mode::Cel,sh::Mode::Smooth}){
        sh::Policy policy;policy.mode=mode;policy.light={0.,1.,1.};
        auto frame=session.dispatch_resident(g,projected,8,8,0,display,m,&pose,&policy);
        auto actual=session.readback(frame,m);
        auto expected=pr::render(g,t,input.colors,faces,projected,pose,8,8,0,policy,opacity);
        need(actual.unknown==expected.unknown_occlusion,"GPU_BASE_UNKNOWN_PARITY");
        for(std::size_t i=0;i<actual.rgba.size();++i)
            need(std::abs(int(actual.rgba[i])-int(expected.rgba[i]))<=1,"GPU_BASE_RGBA_PARITY");
    }
    auto missing=input;
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<8;++x){
        auto i=y*16+x;missing.colors[0].page.support[i]=0;
        for(unsigned c=0;c<3;++c)missing.colors[0].page.rgb[3*i+c]=0;
    }
    sh::Policy policy;
    gpu::Session blocked(t,faces,&missing);
    auto f=blocked.dispatch_resident(g,projected,8,8,0,display,m,&pose,&policy);
    auto im=blocked.readback(f,m);need(im.unknown[9]==1&&im.rgba[4*9+3]==0,"GPU_BASE_UNKNOWN_BLOCK");
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<8;++x)missing.opacity[0].alpha[y*16+x]=0;
    gpu::Session clear(t,faces,&missing);
    f=clear.dispatch_resident(g,projected,8,8,0,display,m,&pose,&policy);
    im=clear.readback(f,m);need(im.unknown[9]==0&&im.rgba[4*9+2]==255,"GPU_BASE_TRANSPARENT");
    gpu::Session legacy(t,faces);
    auto lf=legacy.dispatch_resident(g,projected,8,8,0,display,m);
    auto li=legacy.readback(lf,m);auto lc=uv::render(g,t,faces,projected,8,8,0,-1);
    need(li.unknown==lc.unknown_occlusion,"LEGACY_UNKNOWN_PARITY");
    for(std::size_t i=0;i<li.rgba.size();++i)need(std::abs(int(li.rgba[i])-int(lc.rgba[i]))<=1,"LEGACY_GPU_RGBA_PARITY");
    std::cout<<"GPU base color / legacy parity passed: "<<session.renderer<<'\n';
}
