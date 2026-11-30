#include "../src/rss_vnext_base_color_fragment_v1.hpp"
#include <stdexcept>
#include <iostream>
using namespace realsas::rss_base_color_fragment_v1;
static void need(bool b){if(!b)throw std::runtime_error("BASE_COLOR_FRAGMENT_REGRESSION");}
int main(){
    Page p; p.width=8;p.height=8;p.face_uv={UV{{{{.3125f,.3125f}},{{.6875f,.3125f}},{{.3125f,.6875f}}}}};p.rgb.resize(192);p.support.resize(64);
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<8;++x){auto i=y*8+x;p.support[i]=1;p.rgb[3*i]=65535;if(x>=2&&y>=2&&x+y<=7){p.rgb[3*i]=0;p.rgb[3*i+1]=32768;}}
    auto s=sample(p,0,{.0,.5,.5});need(s.known&&s.rgb[0]==0&&std::abs(s.rgb[1]-32768./65535)<1e-12);
    auto f=fragment(s,{.5,true},{0,0,1},{});need(f.authority==4&&f.rgba[3]==.5);
    need(fragment(s,{.5,false},{0,0,1},{}).authority==0);
    need(fragment({},{.5,true},{0,0,1},{}).authority==0);
    need(fragment({},{0,true},{0,0,0},{}).authority==4);
    shader::Policy smooth;smooth.mode=shader::Mode::Smooth;
    auto n=face_normal({0,0,0},{1,0,0},{0,1,0});auto n2=face_normal({0,0,0},{1,0,0},{0,0,1});
    auto lit=fragment(s,{1,true},n,smooth),dark=fragment(s,{1,true},n2,smooth);
    need(std::abs(dark.rgba[1]-lit.rgba[1]*.25)<1e-12&&dark.rgba[3]==lit.rgba[3]);
    need(corner_normal({Vec3{0,0,1},Vec3{0,1,0},Vec3{1,0,0}},{.5,.25,.25})==Vec3({.25,.25,.5}));
    std::fill(p.support.begin(),p.support.end(),0);need(!sample(p,0,{.2,.3,.5}).known);
    bool bad=false;try{sample(p,0,{1,1,1});}catch(const std::runtime_error&){bad=true;}need(bad);
    std::cout<<"fragment tests passed\n";
}
