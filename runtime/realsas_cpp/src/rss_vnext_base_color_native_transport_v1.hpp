#pragma once
// Byte decoder only. Caller must authenticate exact native SHA256 from trusted receipt.
#include "rss_vnext_base_color_fragment_v1.hpp"
#include <string>
#include <cstring>

namespace realsas::rss_base_color_native_v1 {
namespace bc=rss_base_color_fragment_v1;
struct Identity {
    std::string mesh,parent,scene,checkpoint;
    std::uint32_t first{},faces{},width{},height{};
};
inline bool digest_ok(const std::string& s){
    return s.size()==64&&std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
inline bc::Page decode(const std::vector<std::uint8_t>& bytes,const Identity& expected,const std::vector<bc::UV>& parent_uv){
    constexpr std::size_t header=28+4*64;
    if(bytes.size()<header||std::memcmp(bytes.data(),"RSBCP001",8)!=0)throw std::runtime_error("BASE_COLOR_NATIVE_MAGIC");
    std::size_t off=8;
    const auto u32=[&](){std::uint32_t v=0;for(unsigned i=0;i<4;++i)v|=std::uint32_t(bytes[off++])<<(8*i);return v;};
    auto version=u32(),w=u32(),h=u32(),n=u32(),first=u32();
    if(version!=1||!w||w>2048||!h||h>2048||!n||n>4096||first>65536u-n||w!=expected.width||h!=expected.height||n!=expected.faces||first!=expected.first||parent_uv.size()!=n)throw std::runtime_error("BASE_COLOR_NATIVE_DOMAIN");
    for(const auto* d:{&expected.mesh,&expected.parent,&expected.scene,&expected.checkpoint}){
        if(!digest_ok(*d)||std::memcmp(bytes.data()+off,d->data(),64)!=0)throw std::runtime_error("BASE_COLOR_NATIVE_BINDING");
        off+=64;
    }
    auto pixels=std::size_t(w)*h;
    if(bytes.size()!=header+7*pixels)throw std::runtime_error("BASE_COLOR_NATIVE_SIZE");
    bc::Page p;p.width=w;p.height=h;p.face_uv=parent_uv;p.rgb.resize(3*pixels);p.support.resize(pixels);
    for(auto& v:p.rgb){v=std::uint16_t(bytes[off])|(std::uint16_t(bytes[off+1])<<8);off+=2;}
    for(std::size_t i=0;i<pixels;++i){
        auto m=bytes[off++];if(m>1||(!m&&(p.rgb[3*i]||p.rgb[3*i+1]||p.rgb[3*i+2])))throw std::runtime_error("BASE_COLOR_NATIVE_MASK");p.support[i]=m;
    }
    return p;
}
} // namespace realsas::rss_base_color_native_v1
