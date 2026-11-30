#include "../src/rss_vnext_base_color_presentation_v1.hpp"
#include <iostream>
namespace bc=realsas::rss_base_color_fragment_v1;
namespace pr=realsas::rss_base_color_presentation_v1;
namespace uv=realsas::rss_uv_v1;
namespace sh=realsas::rss_base_color_shader_v1;
static void need(bool b){if(!b)throw std::runtime_error("BASE_COLOR_PRESENTATION_REGRESSION");}
int main(){
    realsas::graphics_v1::State g;
    g.canonical_mesh_binding_hash=std::string(64,'a');
    g.face_fragment_index={0,0};g.fragment_ids={"body"};
    g.views.push_back({0,{1},{0},{0}});
    uv::Texture t;t.width=16;t.height=8;t.faces=2;
    t.mesh_hash=g.canonical_mesh_binding_hash;t.atlas_cas_sha256=std::string(64,'b');
    t.face_uv={bc::UV{{{{2.5f/16,2.5f/8}},{{5.5f/16,2.5f/8}},{{2.5f/16,5.5f/8}}}},
               bc::UV{{{{10.5f/16,2.5f/8}},{{13.5f/16,2.5f/8}},{{10.5f/16,5.5f/8}}}}};
    bc::Page page;page.width=16;page.height=8;page.face_uv=t.face_uv;
    page.rgb.resize(16*8*3);page.support.assign(16*8,1);
    t.inferred_rgba.resize(16*8*4);t.inferred_mask.assign(16*8,1);
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<16;++x){
        auto i=y*16+x;auto channel=x<8?0:2;
        page.rgb[i*3+channel]=65535;
        t.inferred_rgba[i*4+channel]=255;t.inferred_rgba[i*4+3]=x<8?128:255;
    }
    std::vector<pr::BoundPage> pages{{t.atlas_cas_sha256,0,page}};
    std::vector<std::array<std::uint32_t,3>> faces{{0,1,2},{3,4,5}};
    std::vector<uv::Projected> projected{{0,0,1},{6,0,1},{0,6,1},{0,0,2},{6,0,2},{0,6,2}};
    pr::PoseNormals pose;pose.posed_xyz={{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,0,1},{0,1,1}};
    auto opacity=[](unsigned f,const bc::Vec3&){return bc::Opacity{f==0?.5:1.,true};};
    const auto legacy=uv::render(g,t,faces,projected,8,8,0,-1);
    const auto img=pr::render(g,t,pages,faces,projected,pose,8,8,0,sh::Policy{},opacity);
    const std::size_t i=9;
    need(legacy.rgba[4*i]==128&&legacy.rgba[4*i+2]==127&&legacy.color_authority[i]==2);
    need(img.rgba[4*i]==188&&img.rgba[4*i+2]==188&&img.rgba[4*i+3]==255);
    need(img.front_face==legacy.front_face&&img.unknown_occlusion==legacy.unknown_occlusion&&img.color_authority[i]==4);
    auto unknown=pages;for(unsigned y=0;y<8;++y)for(unsigned x=0;x<8;++x)unknown[0].page.support[y*16+x]=0;
    auto blocked=pr::render(g,t,unknown,faces,projected,pose,8,8,0,sh::Policy{},opacity);
    need(blocked.unknown_occlusion[i]==1&&blocked.rgba[4*i+3]==0);
    auto transparent=[](unsigned f,const bc::Vec3&){return bc::Opacity{f==0?0.:1.,true};};
    auto clear=pr::render(g,t,unknown,faces,projected,pose,8,8,0,sh::Policy{},transparent);
    need(clear.unknown_occlusion[i]==0&&clear.front_face[i]==1&&clear.rgba[4*i+2]==255);
    std::cout<<"base color presentation regression passed\n";
}
