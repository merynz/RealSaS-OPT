#pragma once
// Display-only presentation. Raw source/native pixel courts MUST keep using
// rss_uv_v1::render, not this derived RGBA. No drawable or geometry mutation.
#include "rss_vnext_uv_presentation_v1.hpp"

namespace realsas::rss_illustration_v1 {
struct Policy {
    unsigned samples_per_axis{2}; // 1 or 2, bounded CPU reference
    bool preserve_virtual_source{true};
    unsigned exterior_ink_px{0}; // opt-in, never applied to the raw witness
    std::array<std::uint8_t,3> ink_rgb{{20,22,28}};
};
struct DisplayImage {
    std::uint32_t width{},height{};
    std::vector<std::uint8_t> rgba,unknown;
};

inline void apply_exterior_ink(DisplayImage& image,const Policy& policy){
    if(!policy.exterior_ink_px)return;
    const auto w=image.width,h=image.height;
    const std::size_t n=static_cast<std::size_t>(w)*h;
    std::vector<std::uint8_t> outside(n,0);
    std::vector<std::size_t> queue;
    queue.reserve(n);
    const auto push=[&](std::size_t p){
        if(!outside[p] && !image.unknown[p] && !image.rgba[4*p+3]){
            outside[p]=1;queue.push_back(p);
        }
    };
    for(std::uint32_t x=0;x<w;++x){push(x);push((h-1)*static_cast<std::size_t>(w)+x);}
    for(std::uint32_t y=0;y<h;++y){push(y*static_cast<std::size_t>(w));push(y*static_cast<std::size_t>(w)+w-1);}
    for(std::size_t i=0;i<queue.size();++i){
        const auto p=queue[i];const auto x=p%w,y=p/w;
        if(x)push(p-1);
        if(x+1<w)push(p+1);
        if(y)push(p-w);
        if(y+1<h)push(p+w);
    }
    // Only paint previously empty exterior, never known interior/source
    // pixels, enclosed eye holes or a boundary with unresolved coverage.
    const auto original=image.rgba;
    const int radius=static_cast<int>(policy.exterior_ink_px);
    for(const auto p:queue){
        const int x=static_cast<int>(p%w),y=static_cast<int>(p/w);
        unsigned alpha=0;bool unresolved=false;
        for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx){
            if(dx*dx+dy*dy>radius*radius)continue;
            const int xx=x+dx,yy=y+dy;
            if(xx<0||yy<0||xx>=static_cast<int>(w)||yy>=static_cast<int>(h))continue;
            const auto q=static_cast<std::size_t>(yy)*w+xx;
            if(image.unknown[q])unresolved=true;
            alpha=std::max(alpha,static_cast<unsigned>(original[4*q+3]));
        }
        if(!unresolved&&alpha){
            for(unsigned ch=0;ch<3;++ch)image.rgba[4*p+ch]=policy.ink_rgb[ch];
            image.rgba[4*p+3]=static_cast<std::uint8_t>(alpha);
        }
    }
}

inline DisplayImage render(const graphics_v1::State& graphics,const rss_uv_v1::Texture& texture,
    const std::vector<std::array<std::uint32_t,3>>& faces,
    const std::vector<rss_uv_v1::Projected>& posed_vertices,
    std::uint32_t width,std::uint32_t height,std::uint32_t view,
    const Policy& policy=Policy{}){
    if(width<1||height<1||width>2048||height>2048||
       (policy.samples_per_axis!=1&&policy.samples_per_axis!=2)||
       policy.exterior_ink_px>4)
        throw std::runtime_error("RSS_ILLUSTRATION_POLICY_RESOURCE_DOMAIN");
    const std::size_t n=static_cast<std::size_t>(width)*height;
    DisplayImage image{width,height,std::vector<std::uint8_t>(4*n),std::vector<std::uint8_t>(n)};
    const unsigned axis=policy.samples_per_axis,samples=axis*axis;
    // Accumulate premultiplied color, not straight RGB. Transparent samples
    // must never darken silhouette edges. Render subpixel offsets at original
    // resolution, avoiding a 4x allocation of per-pixel hit lists.
    std::vector<std::array<std::uint32_t,4>> sums(n);
    for(unsigned sy=0;sy<axis;++sy)for(unsigned sx=0;sx<axis;++sx){
        auto shifted=posed_vertices;
        const double dx=(sx+.5)/axis-.5,dy=(sy+.5)/axis-.5;
        for(auto& v:shifted){v.x-=dx;v.y-=dy;}
        const auto sample=rss_uv_v1::render(graphics,texture,faces,shifted,
            width,height,view,-1,-1,policy.preserve_virtual_source);
        for(std::size_t p=0;p<n;++p){
            const auto a=sample.rgba[4*p+3];
            for(unsigned ch=0;ch<3;++ch)sums[p][ch]+=sample.rgba[4*p+ch]*a;
            sums[p][3]+=a;
            image.unknown[p]|=sample.unknown_occlusion[p];
        }
    }
    for(std::size_t p=0;p<n;++p){
        const auto a=sums[p][3];
        if(a)for(unsigned ch=0;ch<3;++ch)
            image.rgba[4*p+ch]=static_cast<std::uint8_t>((sums[p][ch]+a/2)/a);
        image.rgba[4*p+3]=static_cast<std::uint8_t>((a+samples/2)/samples);
    }
    apply_exterior_ink(image,policy);
    return image;
}
} // namespace realsas::rss_illustration_v1
