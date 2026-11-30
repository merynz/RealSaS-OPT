#pragma once
// Base-color fragment contract, independent of legacy RGB/alpha transport.
#include "rss_vnext_base_color_shader_v1.hpp"
#include <vector>
#include <limits>

namespace realsas::rss_base_color_fragment_v1 {
namespace shader = rss_base_color_shader_v1;
using Vec3 = shader::Vec3;
using UV = std::array<std::array<float,2>,3>;
struct Page {
    unsigned width{},height{};
    std::vector<UV> face_uv;
    std::vector<std::uint16_t> rgb; // straight linear UNORM16
    std::vector<std::uint8_t> support;
};
struct Sample { Vec3 rgb{}; bool known{}; };
struct Opacity { double alpha{}; bool known{}; };
struct Fragment { std::array<double,4> rgba{}; std::uint8_t authority{}; };
inline double orient(const std::array<float,2>& a,const std::array<float,2>& b,double x,double y) {
    return (double(b[0])-a[0])*(y-a[1])-(double(b[1])-a[1])*(x-a[0]);
}
inline Sample sample(const Page& p,unsigned face,const Vec3& b) {
    const auto count=std::size_t(p.width)*p.height;
    if(!p.width||!p.height||p.width>2048||p.height>2048||face>=p.face_uv.size()||p.rgb.size()!=3*count||p.support.size()!=count)
        throw std::runtime_error("BASE_COLOR_FRAGMENT_PAGE");
    double total=0.;for(double v:b){if(!std::isfinite(v)||v< -1e-7||v>1.+1e-7)throw std::runtime_error("BASE_COLOR_FRAGMENT_BARY");total+=v;}
    if(std::abs(total-1.)>1e-7)throw std::runtime_error("BASE_COLOR_FRAGMENT_BARY");
    const auto& uv=p.face_uv[face];
    for(auto a:uv)for(float v:a)if(!std::isfinite(v)||v<0||v>1)throw std::runtime_error("BASE_COLOR_FRAGMENT_UV");
    const double area=orient(uv[0],uv[1],uv[2][0],uv[2][1]);
    if(std::abs(area)<=1e-15)return {};
    double u=0,v=0;for(unsigned i=0;i<3;++i){u+=b[i]*uv[i][0];v+=b[i]*uv[i][1];}
    const double gx=u*p.width-.5,gy=v*p.height-.5;
    const int x0=int(std::floor(gx)),y0=int(std::floor(gy));
    const double fx=gx-x0,fy=gy-y0;
    const double weights[4]={(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy};
    Sample out;double mass=0.;
    for(int i=0;i<4;++i){
        const int x=x0+i%2,y=y0+i/2;const double w=weights[i];
        if(w<=1e-12||x<0||y<0||x>=int(p.width)||y>=int(p.height))continue;
        const double tx=(x+.5)/p.width,ty=(y+.5)/p.height;
        bool inside=true;for(unsigned j=0;j<3;++j){const double t=orient(uv[(j+1)%3],uv[(j+2)%3],tx,ty)/area;inside=inside&&t>=-1e-7&&t<=1.+1e-7;}
        if(!inside)continue;
        const auto at=std::size_t(y)*p.width+x;
        if(p.support[at]>1)throw std::runtime_error("BASE_COLOR_FRAGMENT_SUPPORT");
        if(!p.support[at])continue;
        for(unsigned c=0;c<3;++c)out.rgb[c]+=w*p.rgb[3*at+c]/65535.;
        mass+=w;
    }
    if(mass<=1e-12)return {};
    for(auto& c:out.rgb)c/=mass;
    out.known=true;return out;
}
inline Fragment fragment(const Sample& base,const Opacity& opacity,const Vec3& posed_normal,const shader::Policy& policy){
    if(!opacity.known)return {};
    if(!std::isfinite(opacity.alpha)||opacity.alpha<0||opacity.alpha>1)throw std::runtime_error("BASE_COLOR_FRAGMENT_ALPHA");
    // An independently known transparent surface contributes no layer.
    // Missing RGB with nonzero alpha remains unresolved, never a hole.
    if(opacity.alpha==0.)return {{0.,0.,0.,0.},4};
    if(!base.known)return {};
    const auto c=shader::shade(base.rgb,posed_normal,policy);
    return {{c[0],c[1],c[2],opacity.alpha},4};
}
inline Vec3 face_normal(const Vec3& a,const Vec3& b,const Vec3& c){
    Vec3 x{},y{};for(unsigned i=0;i<3;++i){x[i]=b[i]-a[i];y[i]=c[i]-a[i];}
    return {x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};
}
inline Vec3 corner_normal(const std::array<Vec3,3>& n,const Vec3& b){
    Vec3 result{};for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)result[j]+=b[i]*n[i][j];return result;
}
} // namespace realsas::rss_base_color_fragment_v1
