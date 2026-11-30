#pragma once
// Reference shader, straight linear RGB only; caller owns alpha/depth/composition.
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace realsas::rss_base_color_shader_v1 {
using Vec3 = std::array<double,3>;
enum class Mode { Flat, Cel, Smooth };
struct Policy {
    Mode mode{Mode::Flat};
    Vec3 light{{0.,0.,1.}};
    double ambient{.25};
    unsigned bands{3};
    bool two_sided{false};
};
inline double length(const Vec3& a) {
    return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);
}
inline Vec3 shade(const Vec3& color,const Vec3& normal,const Policy& p=Policy{}) {
    if((p.mode!=Mode::Flat && p.mode!=Mode::Cel && p.mode!=Mode::Smooth) ||
       p.bands<2 || p.bands>8 || !std::isfinite(p.ambient) || p.ambient<0 || p.ambient>1)
        throw std::runtime_error("BASE_COLOR_SHADER_POLICY");
    for(unsigned i=0;i<3;++i)
        if(!std::isfinite(color[i]) || color[i]<0 || color[i]>1 || !std::isfinite(normal[i]) || !std::isfinite(p.light[i]))
            throw std::runtime_error("BASE_COLOR_SHADER_DOMAIN");
    const double ll=length(p.light);
    if(!std::isfinite(ll) || ll<=1e-12) throw std::runtime_error("BASE_COLOR_SHADER_LIGHT");
    if(p.mode==Mode::Flat) return color;
    const double nl=length(normal);
    if(!std::isfinite(nl) || nl<=1e-12) throw std::runtime_error("BASE_COLOR_SHADER_NORMAL");
    double d=0;
    for(unsigned i=0;i<3;++i) d+=(normal[i]/nl)*(p.light[i]/ll);
    if(p.two_sided) d=std::abs(d);
    d=std::clamp(d,0.,1.);
    if(p.mode==Mode::Cel) d=std::min(std::floor(d*p.bands),double(p.bands-1))/double(p.bands-1);
    const double gain=p.ambient+(1-p.ambient)*d;
    return {{color[0]*gain,color[1]*gain,color[2]*gain}};
}
inline std::uint8_t linear_to_srgb8(double x) {
    if(!std::isfinite(x)||x<0||x>1) throw std::runtime_error("BASE_COLOR_SHADER_DISPLAY_DOMAIN");
    const double s=x<=.0031308?12.92*x:1.055*std::pow(x,1./2.4)-.055;
    return static_cast<std::uint8_t>(std::floor(std::clamp(s,0.,1.)*255.+.5));
}
} // namespace realsas::rss_base_color_shader_v1
