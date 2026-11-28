#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace realsas::rss_uv_archive_v1 {
constexpr std::size_t kBlock=65536,kMaxRaw=128u*1024u*1024u;
inline bool wrapped(const std::vector<std::uint8_t>& b){
    return b.size()>=8&&std::memcmp(b.data(),"RSUVR001",8)==0;
}
inline bool raw_magic(const std::vector<std::uint8_t>& b){
    return b.size()>=8&&(std::memcmp(b.data(),"RSUVT001",8)==0||
        std::memcmp(b.data(),"RSUVT002",8)==0||std::memcmp(b.data(),"RSUVT003",8)==0||
        std::memcmp(b.data(),"RSUVP001",8)==0);
}
inline std::vector<std::uint8_t> decode(const std::vector<std::uint8_t>& b){
    if(b.size()<20||b.size()>kMaxRaw||!wrapped(b))
        throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_DOMAIN");
    std::size_t pos=8;
    auto u32=[&](){
        if(b.size()-pos<4)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
        std::uint32_t v=0;for(unsigned i=0;i<4;++i)v|=std::uint32_t(b[pos++])<<(8*i);
        return v;
    };
    const auto version=u32(),size=u32(),count=u32();
    if(version!=1||size<28||size>kMaxRaw||b.size()>=size||count!=(size+kBlock-1)/kBlock)
        throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_HEADER");
    std::vector<std::uint8_t> out;out.reserve(size);
    std::vector<std::uint8_t> chunk;chunk.reserve(kBlock);
    for(std::uint32_t i=0;i<count;++i){
        if(b.size()-pos<5)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
        const auto mode=b[pos++];const auto n=u32();
        const auto expected=std::min(kBlock,std::size_t(size)-out.size());
        if(mode>2||!n||n>expected||n>b.size()-pos||
           (mode==0&&n!=expected)||(mode!=0&&n>=expected))
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_BLOCK");
        const auto end=pos+n;
        if(mode==0){out.insert(out.end(),b.begin()+pos,b.begin()+end);pos=end;continue;}
        chunk.clear();
        while(pos<end){
            const auto tag=b[pos++];const std::size_t len=(tag&127u)+1u;
            if(len>expected-chunk.size())throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_EXPANSION");
            const auto read=(tag&128u)?1u:len;
            if(read>end-pos)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
            if(tag&128u)chunk.insert(chunk.end(),len,b[pos]);
            else chunk.insert(chunk.end(),b.begin()+pos,b.begin()+pos+len);
            pos+=read;
        }
        if(chunk.size()!=expected)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_LENGTH");
        if(mode==1)out.insert(out.end(),chunk.begin(),chunk.end());
        else{
            const auto base=out.size();out.resize(base+expected);
            std::size_t cursor=0;
            for(unsigned lane=0;lane<4;++lane)
                for(std::size_t j=lane;j<expected;j+=4)out[base+j]=chunk[cursor++];
        }
    }
    if(pos!=b.size()||out.size()!=size||!raw_magic(out))
        throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRAILING_OR_INNER_MAGIC");
    return out;
}
}
