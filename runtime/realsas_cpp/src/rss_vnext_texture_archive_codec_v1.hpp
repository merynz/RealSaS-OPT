#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace realsas::rss_uv_archive_v1 {
constexpr std::size_t kBlock=65536,kMaxRaw=128u*1024u*1024u;
constexpr std::size_t kMaxPagedDecoded=512u*1024u*1024u;
inline bool wrapped(const std::vector<std::uint8_t>& b){
    return b.size()>=8&&std::memcmp(b.data(),"RSUVR001",8)==0;
}
inline bool raw_magic(const std::vector<std::uint8_t>& b){
    return b.size()>=8&&(std::memcmp(b.data(),"RSUVT001",8)==0||
        std::memcmp(b.data(),"RSUVT002",8)==0||std::memcmp(b.data(),"RSUVT003",8)==0||
        std::memcmp(b.data(),"RSUVP001",8)==0);
}
// Indexed view of the existing RSUVR001 envelope. The encoded bytes must
// outlive this view and remain immutable. One decoded block and one shuffle
// scratch block are retained; no allocation scales with decoded atlas size.
class DecodedView {
    struct Block { std::size_t offset, length; std::uint8_t mode; };
    const std::vector<std::uint8_t>& encoded_;
    std::size_t size_{};
    std::vector<Block> blocks_;
    mutable std::vector<std::uint8_t> cache_, scratch_;
    mutable std::size_t cached_=static_cast<std::size_t>(-1);
    void load(std::size_t i) const {
        if(i==cached_)return;
        if(i>=blocks_.size())throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_RANGE");
        cached_=static_cast<std::size_t>(-1);
        const auto& block=blocks_[i];
        const auto expected=std::min(kBlock,size_-i*kBlock);
        auto pos=block.offset;
        const auto end=pos+block.length;
        cache_.clear();
        if(block.mode==0){
            cache_.insert(cache_.end(),encoded_.begin()+pos,encoded_.begin()+end);
        }else{
            auto& dest=block.mode==1?cache_:scratch_;
            dest.clear();
            while(pos<end){
                const auto tag=encoded_[pos++];
                const std::size_t len=(tag&127u)+1u;
                if(len>expected-dest.size())throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_EXPANSION");
                const auto read=(tag&128u)?1u:len;
                if(read>end-pos)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
                if(tag&128u)dest.insert(dest.end(),len,encoded_[pos]);
                else dest.insert(dest.end(),encoded_.begin()+pos,encoded_.begin()+pos+len);
                pos+=read;
            }
            if(dest.size()!=expected)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_LENGTH");
            if(block.mode==2){
                cache_.resize(expected);
                std::size_t cursor=0;
                for(unsigned lane=0;lane<4;++lane)
                    for(std::size_t j=lane;j<expected;j+=4)cache_[j]=scratch_[cursor++];
            }
        }
        cached_=i;
    }
public:
    explicit DecodedView(const std::vector<std::uint8_t>& b):encoded_(b){
        if(b.size()<20||b.size()>kMaxRaw||!wrapped(b))
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_DOMAIN");
        std::size_t pos=8;
        auto u32=[&](){
            if(b.size()-pos<4)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
            std::uint32_t v=0;for(unsigned i=0;i<4;++i)v|=std::uint32_t(b[pos++])<<(8*i);
            return v;
        };
        const auto version=u32(),size=u32(),count=u32();
        if(version!=1||size<28||size>kMaxPagedDecoded||b.size()>=size||count!=(size+kBlock-1)/kBlock)
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_HEADER");
        size_=size;
        blocks_.reserve(count);
        cache_.reserve(kBlock);scratch_.reserve(kBlock);
        for(std::uint32_t i=0;i<count;++i){
            if(b.size()-pos<5)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRUNCATED");
            const auto mode=b[pos++];const auto n=u32();
            const auto expected=std::min(kBlock,size_-std::size_t(i)*kBlock);
            if(mode>2||!n||n>expected||n>b.size()-pos||
               (mode==0&&n!=expected)||(mode!=0&&n>=expected))
                throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_BLOCK");
            blocks_.push_back({pos,n,mode});pos+=n;
        }
        if(pos!=b.size())throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRAILING_OR_INNER_MAGIC");
        const auto magic=copy(0,8);
        if(!raw_magic(magic))
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_TRAILING_OR_INNER_MAGIC");
        if(size_>kMaxRaw&&std::memcmp(magic.data(),"RSUVP001",8)!=0)
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN");
    }
    std::size_t size() const {return size_;}
    std::uint8_t operator[](std::size_t pos) const {
        if(pos>=size_)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_RANGE");
        load(pos/kBlock);return cache_[pos%kBlock];
    }
    std::vector<std::uint8_t> copy(std::size_t pos,std::size_t n) const {
        if(pos>size_||n>size_-pos)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_RANGE");
        std::vector<std::uint8_t> out;out.reserve(n);
        while(n){
            load(pos/kBlock);
            const auto offset=pos%kBlock;
            const auto take=std::min(n,cache_.size()-offset);
            out.insert(out.end(),cache_.begin()+offset,cache_.begin()+offset+take);
            pos+=take;n-=take;
        }
        return out;
    }
};
// Compatibility for callers that still explicitly require a full byte array.
inline std::vector<std::uint8_t> decode(const std::vector<std::uint8_t>& b){
    const DecodedView view(b);
    return view.copy(0,view.size());
}
}
