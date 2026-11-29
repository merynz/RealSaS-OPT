#pragma once
// Internal GPU display storage, not an archive format or a source witness.
// Unreferenced RGBA lanes are normalized to zero; every support/conflict
// bit and every supported RGBA byte is preserved exactly.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace realsas::rss_gpu_texel_v1 {
using Record=std::array<std::uint32_t,5>;
constexpr std::uint32_t kBlock=8,kOffsetMask=0x3fffffffu;
struct Page {
    std::uint32_t base{},mode{}; // 0 dense, 1 blocked
    std::size_t dense_words{},resident_words{};
};
inline unsigned pop4(std::uint32_t x){
    x&=15u;return unsigned((x&1u)+((x>>1)&1u)+((x>>2)&1u)+((x>>3)&1u));
}
inline std::uint32_t rgba(const std::vector<std::uint8_t>& a,std::size_t p){
    return std::uint32_t(a[4*p])|(std::uint32_t(a[4*p+1])<<8)|
           (std::uint32_t(a[4*p+2])<<16)|(std::uint32_t(a[4*p+3])<<24);
}
template<class Texture> Record record(const Texture& t,std::size_t p){
    const auto n=std::size_t(t.width)*t.height;
    const bool gen=!t.generated_mask.empty();
    Record r{};
    r[4]=t.source_mask[p]|(t.source_mask[n+p]<<1)|(t.inferred_mask[p]<<2)|
         (gen?(t.generated_mask[p]<<3):0u)|(t.conflict[p]<<4);
    if(r[4]&1u)r[0]=rgba(t.source_rgba,p);
    if(r[4]&2u)r[1]=rgba(t.source_rgba,n+p);
    if(r[4]&4u)r[2]=rgba(t.inferred_rgba,p);
    if(r[4]&8u)r[3]=rgba(t.generated_rgba,p);
    return r;
}
template<class Texture>
Page append(const Texture& t,std::vector<std::uint32_t>& out,std::size_t budget_bytes,bool& opaque){
    if(!t.width||!t.height||t.width>2048||t.height>2048)
        throw std::runtime_error("RSS_GPU_TEXEL_PAGE_DOMAIN");
    const std::size_t n=std::size_t(t.width)*t.height;
    if(t.source_mask.size()!=2*n||t.source_rgba.size()!=8*n||
       t.inferred_mask.size()!=n||t.inferred_rgba.size()!=4*n||t.conflict.size()!=n||
       (!t.generated_mask.empty()&&(t.generated_mask.size()!=n||t.generated_rgba.size()!=4*n)))
        throw std::runtime_error("RSS_GPU_TEXEL_PAGE_DOMAIN");
    const auto budget=budget_bytes/4;
    if(out.size()>budget||out.size()>kOffsetMask)
        throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
    const auto remaining=budget-out.size();
    const auto dense=5*n;
    const auto bx=(t.width+7u)/8u,by=(t.height+7u)/8u;
    const std::size_t descriptors=std::size_t(bx)*by;
    const auto limit=std::min(remaining,dense);
    std::vector<std::uint32_t> block;
    bool fits=descriptors<=limit;
    bool page_opaque=true;
    if(fits)block.resize(descriptors);
    for(std::uint32_t y=0;fits&&y<by;++y)for(std::uint32_t x=0;fits&&x<bx;++x){
        std::array<Record,64> records{},palette{};
        std::array<unsigned,64> ids{};
        unsigned unique=0,active_words=0;
        for(unsigned i=0;i<64;++i){
            const auto px=x*8+i%8,py=y*8+i/8;
            if(px<t.width&&py<t.height)records[i]=record(t,std::size_t(py)*t.width+px);
            const auto& r=records[i];
            for(unsigned l=0;l<4;++l)
                if((r[4]&(1u<<l))&&(r[l]>>24)!=255u)page_opaque=false;
            active_words+=pop4(r[4]);
            unsigned id=0;
            while(id<unique&&palette[id]!=r)++id;
            if(id==unique)palette[unique++]=r;
            ids[i]=id;
        }
        // Descriptor high two bits: constant / palette4 / palette8 / sparse.
        // Offset is relative to the page start. Palette entries preserve
        // complete tuples, including simultaneous sources and conflict.
        unsigned mode=unique==1?0u:unique<=16?1u:2u;
        std::size_t words=mode==0?5u:(mode==1?8u:16u)+5u*unique;
        if(32u+active_words<words){mode=3;words=32u+active_words;}
        if(words>limit-block.size()||block.size()>kOffsetMask){fits=false;break;}
        const auto at=block.size();
        block[std::size_t(y)*bx+x]=(mode<<30)|static_cast<std::uint32_t>(at);
        if(mode==0)block.insert(block.end(),palette[0].begin(),palette[0].end());
        else if(mode==1||mode==2){
            const unsigned per=mode==1?8:4,bits=mode==1?4:8;
            block.resize(at+64/per,0);
            for(unsigned i=0;i<64;++i)block[at+i/per]|=ids[i]<<((i%per)*bits);
            for(unsigned i=0;i<unique;++i)block.insert(block.end(),palette[i].begin(),palette[i].end());
        }else{
            block.resize(at+32,0);
            unsigned offset=0;
            for(unsigned i=0;i<64;++i){
                const auto& r=records[i];
                const std::uint32_t entry=(offset<<5)|r[4];
                block[at+i/2]|=entry<<((i%2)*16);
                for(unsigned l=0;l<4;++l)if(r[4]&(1u<<l)){block.push_back(r[l]);++offset;}
            }
        }
    }
    Page result{static_cast<std::uint32_t>(out.size()),0,dense,dense};
    if(fits&&block.size()<dense){
        result.mode=1;result.resident_words=block.size();
        out.insert(out.end(),block.begin(),block.end());
    }else{
        if(dense>remaining)throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
        page_opaque=true;
        for(std::size_t p=0;p<n;++p){
            const auto r=record(t,p);
            for(unsigned l=0;l<4;++l)
                if((r[4]&(1u<<l))&&(r[l]>>24)!=255u)page_opaque=false;
            out.insert(out.end(),r.begin(),r.end());
        }
    }
    opaque=opaque&&page_opaque;
    return result;
}
// CPU decoder for independent tests of the internal shader ABI.
inline Record decode(const std::vector<std::uint32_t>& a,Page page,
                     std::uint32_t width,std::uint32_t x,std::uint32_t y){
    std::size_t at=page.base;
    if(!page.mode)at+=5*(std::size_t(y)*width+x);
    else{
        const auto d=a.at(at+std::size_t(y/8)*((width+7)/8)+x/8);
        at+=d&kOffsetMask;
        const auto mode=d>>30,i=(y%8)*8+x%8;
        if(mode==1)at+=8+5*((a.at(at+i/8)>>((i%8)*4))&15u);
        else if(mode==2)at+=16+5*((a.at(at+i/4)>>((i%4)*8))&255u);
        else if(mode==3){
            const auto e=(a.at(at+i/2)>>((i%2)*16))&65535u;
            Record r{};r[4]=e&31u;at+=32+(e>>5);
            for(unsigned l=0;l<4;++l)if(r[4]&(1u<<l))r[l]=a.at(at++);
            return r;
        }
    }
    Record r{};for(unsigned i=0;i<5;++i)r[i]=a.at(at+i);return r;
}
}
