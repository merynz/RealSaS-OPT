#include "rss_vnext_texture_archive_codec_v1.hpp"
// RSS.vNext native preview consumer: immutable CAS Graphics + canonical UV
// candidate transport + projected deformed canonical mesh -> 2D RGBA.
//
// The .rss packaging bridge will supply these three already-typed assets.
// This executable never claims observed camera rays, source-occlusion truth,
// animation quality or ProductRevision PASS.
#include "rss_vnext_illustration_presentation_v1.hpp"
#include "rss_vnext_gpu_presentation_v1.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using realsas::rss_uv_v1::Projected;
using realsas::rss_uv_v1::Texture;
using realsas::graphics_v1::State;

namespace {
std::vector<std::uint8_t> read_file(const char* filename,std::size_t max_bytes){
    std::ifstream file(filename,std::ios::binary);
    if(!file)throw std::runtime_error("RSS_UV_NATIVE_FILE_NOT_FOUND");
    file.seekg(0,std::ios::end);
    const auto size=file.tellg();
    if(size<0||static_cast<std::uint64_t>(size)>max_bytes)
        throw std::runtime_error("RSS_UV_NATIVE_INPUT_RESOURCE_LIMIT");
    file.seekg(0,std::ios::beg);
    return std::vector<std::uint8_t>(
        std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>()
    );
}
template <typename T>
void write_file(const char* filename,const std::vector<T>& values){
    std::ofstream file(filename,std::ios::binary);
    if(!file)throw std::runtime_error("RSS_UV_NATIVE_OUTPUT_OPEN_FAILED");
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size()*sizeof(T)));
    if(!file)throw std::runtime_error("RSS_UV_NATIVE_OUTPUT_WRITE_FAILED");
}
struct PoseReader {
    const std::vector<std::uint8_t>& input;
    std::size_t cursor{0};
    void need(std::size_t count)const{
        if(cursor>input.size()||count>input.size()-cursor)
            throw std::runtime_error("RSS_UV_NATIVE_POSE_TRUNCATED");
    }
    std::uint32_t u32(){
        need(4);
        const auto* ptr=input.data()+cursor;
        cursor+=4;
        return static_cast<std::uint32_t>(ptr[0]) |
            (static_cast<std::uint32_t>(ptr[1])<<8) |
            (static_cast<std::uint32_t>(ptr[2])<<16) |
            (static_cast<std::uint32_t>(ptr[3])<<24);
    }
    double f64(){
        need(8);
        std::uint64_t v=0;
        for(int i=0;i<8;++i)v|=static_cast<std::uint64_t>(input[cursor+i])<<(8*i);
        cursor+=8;
        double out{};
        static_assert(sizeof(out)==8,"IEEE float64 required");
        std::memcpy(&out,&v,8);
        if(!std::isfinite(out))throw std::runtime_error("RSS_UV_NATIVE_POSE_NONFINITE");
        return out;
    }
};
struct Poses {
    std::uint32_t width{},height{},view_count{1};
    std::vector<std::array<std::uint32_t,3>> faces;
    // All frames are computed from ONE canonical 3D mechanical pose.
    // The inner views differ only by projection, never mesh/rig/skin identity.
    std::vector<std::vector<std::vector<Projected>>> frames;
    std::vector<std::array<double,13>> cameras;
    std::vector<std::vector<Projected>> canonical_frames;
    struct FrameBlock { std::uint32_t mode;std::vector<std::uint8_t> bytes; };
    std::vector<FrameBlock> frame_blocks;
    std::size_t block_vertices{};
    mutable std::size_t cached_frame=std::size_t(-1);
    mutable std::vector<Projected> cached_xyz;
    mutable std::vector<Projected> projection;
    bool block_storage()const{return !frame_blocks.empty();}
    bool canonical_storage()const{return !cameras.empty();}
    std::size_t frame_count()const{return block_storage()?frame_blocks.size():(canonical_storage()?canonical_frames.size():frames.size());}
    std::size_t vertex_count()const{return block_storage()?block_vertices:(canonical_storage()?canonical_frames.at(0).size():frames.at(0).at(0).size());}
    Projected project(const Projected& p,std::size_t view)const{
        const auto& c=cameras.at(view);
        const double x=p.x-c[0],y=p.y-c[1],z=p.z-c[2];
        auto dot=[&](std::size_t i){return (x*c[i]+y*c[i+1])+z*c[i+2];};
        Projected q{(dot(3)/c[12]+1.)*.5*width,(-dot(6)/c[12]+1.)*.5*height,dot(9)};
        if(!std::isfinite(q.x)||!std::isfinite(q.y)||!std::isfinite(q.z)||!(q.z>0.))
            throw std::runtime_error("RSS_UV_NATIVE_POSE_PROJECTION_DOMAIN");
        return q;
    }
    const std::vector<Projected>& canonical_frame(std::size_t frame)const{
        if(!block_storage())return canonical_frames.at(frame);
        if(cached_frame==frame)return cached_xyz;
        cached_frame=std::size_t(-1);
        const auto& block=frame_blocks.at(frame);
        const std::size_t expected=block_vertices*24;
        std::vector<std::uint8_t> expanded;
        if(block.mode){
            expanded.reserve(expected);
            std::size_t pos=0;
            while(pos<block.bytes.size()){
                const auto tag=block.bytes[pos++];const std::size_t n=(tag&127u)+1u;
                const std::size_t read=(tag&128u)?1u:n;
                if(n>expected-expanded.size()||read>block.bytes.size()-pos)
                    throw std::runtime_error("RSS_POSE_FRAME_CODEC_EXPANSION_OR_TRUNCATION");
                if(tag&128u)expanded.insert(expanded.end(),n,block.bytes[pos]);
                else expanded.insert(expanded.end(),block.bytes.begin()+pos,block.bytes.begin()+pos+n);
                pos+=read;
            }
            if(expanded.size()!=expected)throw std::runtime_error("RSS_POSE_FRAME_CODEC_LENGTH");
        }
        std::vector<std::uint8_t> unshuffled;
        if(block.mode==2){
            unshuffled.resize(expected);
            std::size_t pos=0;
            for(unsigned lane=0;lane<8;++lane)
                for(std::size_t j=lane;j<expected;j+=8)unshuffled[j]=expanded[pos++];
        }
        const auto& raw=block.mode==0?block.bytes:block.mode==1?expanded:unshuffled;
        PoseReader r{raw,0};
        cached_xyz.resize(block_vertices);
        for(auto& vertex:cached_xyz)vertex={r.f64(),r.f64(),r.f64()};
        if(r.cursor!=expected)throw std::runtime_error("RSS_POSE_FRAME_CODEC_LENGTH");
        cached_frame=frame;
        return cached_xyz;
    }
    const std::vector<Projected>& projected(std::size_t frame,std::size_t view)const{
        if(!canonical_storage())return frames.at(frame).at(view);
        const auto& source=canonical_frame(frame);
        projection.resize(source.size());
        for(std::size_t i=0;i<source.size();++i)projection[i]=project(source[i],view);
        return projection;
    }
};
Poses parse_poses(const std::vector<std::uint8_t>& input, std::uint32_t face_limit=4096){
    static const char legacy[8]={'R','S','P','O','S','E','0','1'};
    static const char multi[8]={'R','S','P','O','S','E','0','2'};
    const bool blocked=input.size()>=36&&std::memcmp(input.data(),"RSPOSE04",8)==0;
    const bool canonical=blocked||(input.size()>=36&&std::memcmp(input.data(),"RSPOSE03",8)==0);
    const bool eight=canonical||(input.size()>=36&&std::memcmp(input.data(),multi,8)==0);
    if(input.size()<32 ||
       (!eight&&std::memcmp(input.data(),legacy,8)!=0))
        throw std::runtime_error("RSS_UV_NATIVE_POSE_MAGIC");
    PoseReader r{input,8};
    const auto version=r.u32();
    if(version!=(blocked?4u:(canonical?3u:(eight?2u:1u))))
        throw std::runtime_error("RSS_UV_NATIVE_POSE_VERSION");
    const auto vertices=r.u32(),faces=r.u32(),frames=r.u32();
    Poses result;
    result.view_count = eight ? r.u32() : 1u;
    result.width=r.u32();result.height=r.u32();
    if(
        vertices<3||vertices>65536||faces<1||faces>face_limit||
        frames<1||frames>512||
        result.view_count!=(eight?8u:1u)||
        result.width<1||result.height<1||
        result.width>2048||result.height>2048
    )throw std::runtime_error("RSS_UV_NATIVE_POSE_DOMAIN");
    const std::uint64_t expected=(eight?36u:32u)+
        static_cast<std::uint64_t>(faces)*12u+
        static_cast<std::uint64_t>(frames)*(canonical?1u:result.view_count)*vertices*24u+
        (canonical?result.view_count*104u:0u);
    if(blocked?(expected>256u*1024u*1024u||input.size()>64u*1024u*1024u):(expected!=input.size()))
        throw std::runtime_error("RSS_UV_NATIVE_POSE_BYTE_COUNT");
    result.faces.resize(faces);
    for(auto& face:result.faces)for(auto& vertex:face){
        vertex=r.u32();
        if(vertex>=vertices)
            throw std::runtime_error("RSS_UV_NATIVE_POSE_FACE_INDEX");
    }
    if(canonical){
        if(result.width!=result.height)throw std::runtime_error("RSS_UV_NATIVE_POSE_CAMERA_DOMAIN");
        result.cameras.resize(result.view_count);
        for(auto& c:result.cameras){
            for(auto& x:c)x=r.f64();
            if(!(c[12]>0.))throw std::runtime_error("RSS_UV_NATIVE_POSE_CAMERA_DOMAIN");
            for(unsigned i=3;i<=9;i+=3)for(unsigned j=i;j<=9;j+=3){
                const auto dot=c[i]*c[j]+c[i+1]*c[j+1]+c[i+2]*c[j+2];
                if(std::abs(dot-(i==j?1.:0.))>1.e-6)
                    throw std::runtime_error("RSS_UV_NATIVE_POSE_CAMERA_DOMAIN");
            }
        }
        if(blocked){
            result.block_vertices=vertices;
            result.frame_blocks.reserve(frames);
            const std::size_t raw_size=std::size_t(vertices)*24;
            for(std::uint32_t f=0;f<frames;++f){
                const auto mode=r.u32(),size=r.u32();
                if(mode>2||!size||size>raw_size||(mode==0&&size!=raw_size)||
                   (mode!=0&&size>=raw_size))
                    throw std::runtime_error("RSS_POSE_FRAME_CODEC_BLOCK");
                r.need(size);
                result.frame_blocks.push_back({mode,std::vector<std::uint8_t>(
                    input.begin()+r.cursor,input.begin()+r.cursor+size)});
                r.cursor+=size;
                // Validate one frame at a time at admission; retain no full
                // decoded clip. Cached XYZ is reused across yaw changes.
                for(const auto& vertex:result.canonical_frame(f))
                    for(std::size_t v=0;v<result.view_count;++v)(void)result.project(vertex,v);
            }
            if(r.cursor!=input.size())throw std::runtime_error("RSS_POSE_FRAME_CODEC_TRAILING");
            result.cached_frame=std::size_t(-1);
            result.cached_xyz.clear();
            return result;
        }
        result.canonical_frames.resize(frames);
        for(auto& frame:result.canonical_frames){
            frame.resize(vertices);
            for(auto& vertex:frame){
                vertex={r.f64(),r.f64(),r.f64()};
                // Validate every view without retaining eight projected copies.
                for(std::size_t v=0;v<result.view_count;++v)(void)result.project(vertex,v);
            }
        }
        return result;
    }
    result.frames.resize(frames);
    for(auto& frame:result.frames){
        frame.resize(result.view_count,std::vector<Projected>(vertices));
        for(auto& projected:frame)for(auto& vertex:projected){
            vertex={r.f64(),r.f64(),r.f64()};
            if(!(vertex.z>0.))
                throw std::runtime_error("RSS_UV_NATIVE_POSE_Z");
        }
    }
    return result;
}
int parse_index(const char* text){
    const std::string value(text);
    if(value.empty()||value.size()>5)
        throw std::runtime_error("RSS_UV_NATIVE_ARG_DOMAIN");
    const auto v=std::stoi(value);
    if(std::to_string(v)!=value)
        throw std::runtime_error("RSS_UV_NATIVE_ARG_NONCANONICAL");
    return v;
}

// Native archive consumers must verify the same SHA-256 entry receipts as
// Python reopen. This implementation is freestanding (the preview player is
// compiled with g++ alone) and hashes the input without a padded byte copy.
template<class Bytes> std::string rss_preview_sha256_hex_impl(const Bytes& bytes,
    std::size_t budget=160u*1024u*1024u){
    static constexpr std::uint32_t k[64]={
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
        0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
        0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
        0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
        0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
        0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
        0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
        0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
        0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    std::array<std::uint32_t,8> h={{
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    }};
    const auto rotate=[](std::uint32_t x,unsigned s){
        return (x>>s)|(x<<(32u-s));
    };
    if(bytes.size()>budget)
        throw std::runtime_error("RSS_UV_PREVIEW_DIGEST_RESOURCE_BUDGET");
    const std::uint64_t bit_length=static_cast<std::uint64_t>(bytes.size())*8u;
    const std::size_t padded=((bytes.size()+9u+63u)/64u)*64u;
    for(std::size_t base=0;base<padded;base+=64u){
        std::uint32_t words[64]={};
        for(std::size_t i=0;i<64u;++i){
            const std::size_t index=base+i;
            std::uint8_t byte=0;
            if(index<bytes.size())byte=bytes[index];
            else if(index==bytes.size())byte=0x80u;
            else if(index>=padded-8u){
                const auto shift=static_cast<unsigned>(
                    8u*(padded-1u-index)
                );
                byte=static_cast<std::uint8_t>((bit_length>>shift)&0xffu);
            }
            words[i/4u]|=static_cast<std::uint32_t>(byte)
                <<static_cast<unsigned>(24u-8u*(i%4u));
        }
        for(std::size_t i=16;i<64u;++i){
            const auto a=words[i-15u],b=words[i-2u];
            const auto s0=rotate(a,7u)^rotate(a,18u)^(a>>3u);
            const auto s1=rotate(b,17u)^rotate(b,19u)^(b>>10u);
            words[i]=words[i-16u]+s0+words[i-7u]+s1;
        }
        auto a=h[0],b=h[1],c=h[2],d=h[3],
             e=h[4],f=h[5],g=h[6],z=h[7];
        for(std::size_t i=0;i<64u;++i){
            const auto s1=rotate(e,6u)^rotate(e,11u)^rotate(e,25u);
            const auto choice=(e&f)^(~e&g);
            const auto t1=z+s1+choice+k[i]+words[i];
            const auto s0=rotate(a,2u)^rotate(a,13u)^rotate(a,22u);
            const auto majority=(a&b)^(a&c)^(b&c);
            const auto t2=s0+majority;
            z=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;
        h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
    }
    static constexpr char digits[]="0123456789abcdef";
    std::string result;
    result.reserve(64);
    for(auto word:h)for(int shift=28;shift>=0;shift-=4)
        result.push_back(digits[(word>>shift)&0x0fu]);
    return result;
}

std::string rss_preview_sha256_hex(const std::vector<std::uint8_t>& bytes){
    return rss_preview_sha256_hex_impl(bytes);
}
using RSSPreviewEntries=std::map<std::string,std::vector<std::uint8_t>>;
RSSPreviewEntries parse_existing_rss_archive_v1(
    const std::vector<std::uint8_t>& archive
){
    static constexpr char magic[8]={'R','S','A','S','V','2','R','1'};
    if(archive.size()<12||std::memcmp(archive.data(),magic,8)!=0)
        throw std::runtime_error("RSS_UV_PREVIEW_ARCHIVE_MAGIC");
    std::size_t pos=8;
    auto need=[&](std::size_t size){
        if(pos>archive.size()||size>archive.size()-pos)
            throw std::runtime_error("RSS_UV_PREVIEW_ARCHIVE_TRUNCATED");
    };
    auto u16=[&](){
        need(2);
        const auto value=static_cast<std::uint16_t>(archive[pos])|
            static_cast<std::uint16_t>(archive[pos+1]<<8);
        pos+=2;
        return value;
    };
    auto u32=[&](){
        need(4);
        std::uint32_t result=0;
        for(unsigned i=0;i<4;++i)
            result|=static_cast<std::uint32_t>(archive[pos+i])<<(i*8);
        pos+=4;
        return result;
    };
    auto u64=[&](){
        need(8);
        std::uint64_t result=0;
        for(unsigned i=0;i<8;++i)
            result|=static_cast<std::uint64_t>(archive[pos+i])<<(i*8);
        pos+=8;
        return result;
    };
    if(u32()!=8)throw std::runtime_error("RSS_UV_PREVIEW_ARCHIVE_ENTRY_COUNT");
    const std::set<std::string> required={
        "manifest.txt","mesh.json","rig.json","skin.json",
        "graphics.bin","texture.bin","pose.bin","controls.json",
    };
    RSSPreviewEntries entries;
    for(int i=0;i<8;++i){
        const auto name_length=u16();
        if(!name_length||name_length>128)
            throw std::runtime_error("RSS_UV_PREVIEW_ENTRY_NAME_LENGTH");
        need(name_length);
        const std::string name(
            reinterpret_cast<const char*>(archive.data()+pos),name_length
        );
        pos+=name_length;
        const auto length=u64();
        if(!required.count(name)||entries.count(name)||
           length>128u*1024u*1024u)
            throw std::runtime_error("RSS_UV_PREVIEW_UNKNOWN_OR_DUPLICATE_ENTRY");
        need(static_cast<std::size_t>(length));
        entries[name]=std::vector<std::uint8_t>(
            archive.begin()+static_cast<std::ptrdiff_t>(pos),
            archive.begin()+static_cast<std::ptrdiff_t>(pos+length)
        );
        pos+=static_cast<std::size_t>(length);
    }
    if(entries.size()!=required.size()||pos!=archive.size())
        throw std::runtime_error("RSS_UV_PREVIEW_ARCHIVE_TRAILING_OR_MISSING");
    return entries;
}
std::map<std::string,std::string> preview_manifest(
    const std::vector<std::uint8_t>& bytes
){
    const std::string source(bytes.begin(),bytes.end());
    if(source.size()>8192)
        throw std::runtime_error("RSS_UV_PREVIEW_MANIFEST_SIZE");
    std::map<std::string,std::string> result;
    std::size_t start=0;
    while(start<source.size()){
        auto end=source.find('\n',start);
        if(end==std::string::npos)end=source.size();
        const auto line=source.substr(start,end-start);
        if(!line.empty()){
            const auto eq=line.find('=');
            if(eq==std::string::npos||eq==0||
               !result.emplace(line.substr(0,eq),line.substr(eq+1)).second)
                throw std::runtime_error("RSS_UV_PREVIEW_MANIFEST_DUPLICATE");
        }
        start=end+1;
    }
    if(
        (result.at("schema")!="RealSaS.RSSvNext.NativeInteractivePuppetPreview.v1"
          &&result.at("schema")!="RealSaS.RSSvNext.NativeInteractivePuppetPreview.v2")
        ||result.at("admission")!="DEVELOPER_PREVIEW_NOT_PRODUCT_REVISION"
        ||result.at("product_revision_minted")!="0"
        ||result.at("original_source_camera_observed")!="0"
        ||result.at("source_rgb_surface_ownership_qualified")!="0"
        ||result.at("native_texture_preview_rendering_enabled")!="1"
        ||result.at("view_index")!="0"
    )throw std::runtime_error("RSS_UV_PREVIEW_FALSE_SOURCE_OR_PRODUCT_AUTHORITY");
    return result;
}

int self_test(){
    if(rss_preview_sha256_hex({})!=
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
       ||rss_preview_sha256_hex({'a','b','c'})!=
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        throw std::runtime_error("RSS_UV_PREVIEW_SHA256_SELFTEST");
    // Exercise raw, RLE and shuffled blocks, including a partial final
    // block, cross-block reads and streaming decoded-receipt verification.
    {
        using namespace realsas::rss_uv_archive_v1;
        std::vector<std::uint8_t> raw(2*kBlock+513,0);
        std::memcpy(raw.data(),"RSUVP001",8);
        for(std::size_t i=8;i<kBlock;++i)raw[i]=static_cast<std::uint8_t>(i%251);
        std::fill(raw.begin()+kBlock,raw.begin()+2*kBlock,17);
        for(std::size_t i=2*kBlock;i<raw.size();++i)raw[i]=static_cast<std::uint8_t>((i%4)+1);
        std::vector<std::uint8_t> encoded={'R','S','U','V','R','0','0','1'};
        auto u32=[&](std::uint32_t v){for(unsigned i=0;i<4;++i)encoded.push_back(static_cast<std::uint8_t>(v>>(8*i)));};
        u32(1);u32(static_cast<std::uint32_t>(raw.size()));u32(3);
        auto block=[&](std::uint8_t mode,const std::vector<std::uint8_t>& payload){
            encoded.push_back(mode);u32(static_cast<std::uint32_t>(payload.size()));
            encoded.insert(encoded.end(),payload.begin(),payload.end());
        };
        block(0,std::vector<std::uint8_t>(raw.begin(),raw.begin()+kBlock));
        std::vector<std::uint8_t> runs;
        for(std::size_t i=0;i<kBlock;i+=128){runs.push_back(255);runs.push_back(17);}
        block(1,runs);
        runs.clear();
        for(unsigned lane=0;lane<4;++lane){
            const std::size_t count=(513u+3u-lane)/4u;
            for(std::size_t i=0;i<count;i+=128){
                runs.push_back(static_cast<std::uint8_t>(127u+std::min<std::size_t>(128,count-i)));
                runs.push_back(static_cast<std::uint8_t>(lane+1));
            }
        }
        block(2,runs);
        const DecodedView view(encoded);
        if(view.size()!=raw.size()||view.copy(kBlock-7,19)!=
           std::vector<std::uint8_t>(raw.begin()+kBlock-7,raw.begin()+kBlock+12)||
           view.copy(2*kBlock-3,516)!=std::vector<std::uint8_t>(raw.begin()+2*kBlock-3,raw.end())||
           rss_preview_sha256_hex_impl(view)!=rss_preview_sha256_hex(raw)||
           decode(encoded)!=raw)
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_VIEW_SELFTEST");
        auto malformed=encoded;malformed.push_back(0);
        bool rejected=false;
        try{const DecodedView bad(malformed);(void)bad;}catch(const std::runtime_error&){rejected=true;}
        if(!rejected)throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_VIEW_TRAILING_SELFTEST");
        // Actual >128 MiB decoded domain without allocating a full atlas.
        // A single-page magic with the same declaration must still fail.
        auto make_extended=[&](const char* inner){
            std::vector<std::uint8_t> bytes={'R','S','U','V','R','0','0','1'};
            auto put=[&](std::uint32_t v){
                for(unsigned i=0;i<4;++i)bytes.push_back(static_cast<std::uint8_t>(v>>(8*i)));
            };
            constexpr std::uint32_t count=static_cast<std::uint32_t>(kMaxRaw/kBlock)+1;
            put(1);put(count*kBlock);put(count);
            for(std::uint32_t i=0;i<count;++i){
                bytes.push_back(1);
                if(i==0){
                    put(9+2*((kBlock-8+127)/128));
                    bytes.push_back(7);
                    bytes.insert(bytes.end(),inner,inner+8);
                    for(std::size_t n=kBlock-8;n;){
                        const auto take=std::min<std::size_t>(n,128);
                        bytes.push_back(static_cast<std::uint8_t>(127+take));bytes.push_back(0);n-=take;
                    }
                }else{
                    put(2*(kBlock/128));
                    for(std::size_t j=0;j<kBlock;j+=128){bytes.push_back(255);bytes.push_back(0);}
                }
            }
            return bytes;
        };
        auto extended=make_extended("RSUVP001");
        const DecodedView big(extended);
        if(big.size()!=kMaxRaw+kBlock||big[big.size()-1]!=0||
           big.copy(kMaxRaw-2,4)!=std::vector<std::uint8_t>(4,0))
            throw std::runtime_error("RSS_UV_ARCHIVE_EXTENDED_VIEW_SELFTEST");
        auto forged=make_extended("RSUVT003");
        rejected=false;
        try{const DecodedView bad(forged);(void)bad;}
        catch(const std::runtime_error& e){rejected=std::string(e.what())=="RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN";}
        if(!rejected)throw std::runtime_error("RSS_UV_ARCHIVE_EXTENDED_SINGLE_PAGE_SELFTEST");
    }
    Texture tex;
    tex.width=8;tex.height=8;tex.faces=2;
    tex.mesh_hash=std::string(64,'a');
    tex.face_uv={
        {{{0.1875f,0.1875f},{0.4375f,0.1875f},{0.1875f,0.4375f}}},
        {{{0.5625f,0.1875f},{0.8125f,0.1875f},{0.5625f,0.4375f}}},
    };
    tex.source_rgba.resize(2*8*8*4,0);
    tex.source_mask.resize(2*8*8,0);
    tex.inferred_rgba.resize(8*8*4,0);
    tex.inferred_mask.resize(8*8,0);
    tex.conflict.resize(8*8,0);
    for(int y=0;y<8;++y)for(int x=0;x<8;++x){
        const auto p=y*8+x;
        if((x>=1&&x<=3)||(x>=4&&x<=6)){
            tex.inferred_mask[p]=1;
            tex.inferred_rgba[4*p]=(x<4?255:0);
            tex.inferred_rgba[4*p+2]=(x>=4?255:0);
            tex.inferred_rgba[4*p+3]=255;
        }
        if(x>=1&&x<=3){
            tex.source_mask[p]=1;
            tex.source_rgba[4*p+1]=255;
            tex.source_rgba[4*p+3]=255;
        }
    }
    State graphics;
    graphics.canonical_mesh_binding_hash=std::string(64,'a');
    graphics.face_fragment_index={0,1};
    graphics.fragment_ids={"red","blue"};
    graphics.views.resize(8);
    for(unsigned i=0;i<8;++i){
        graphics.views[i].view_index=i;
        graphics.views[i].visible_fragment={1,1};
        graphics.views[i].topological_order={0,1};
        graphics.views[i].precedes={0,0,0,0};
    }
    const std::vector<std::array<std::uint32_t,3>> faces={
        {{0,1,2}},{{3,4,5}},
    };
    const auto posed=[](double z0,double z1,double shift){
        return std::vector<Projected>{
            {10+shift,10,z0},{54+shift,10,z0},{10+shift,54,z0},
            {10+shift,10,z1},{54+shift,10,z1},{10+shift,54,z1},
        };
    };
    const auto at=[](const auto& img,int x,int y){
        const std::size_t idx=4*(static_cast<std::size_t>(y)*img.width+x);
        return std::array<int,4>{
            img.rgba[idx],img.rgba[idx+1],img.rgba[idx+2],img.rgba[idx+3]
        };
    };
    auto original=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(1.,2.,0),64,64,0,-1);
    auto back=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(2.,1.,0),64,64,0,-1);
    if(at(original,20,20)!=std::array<int,4>{255,0,0,255}||
       at(back,20,20)!=std::array<int,4>{0,0,255,255}||
       original.overlapping_pixels==0)
        throw std::runtime_error("RSS_UV_NATIVE_POSE_DEPTH_ORDER_TEST_FAIL");
    graphics.views[0].precedes[2]=1; // fragment #1 in front of fragment #0
    auto override=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(1.,2.,0),64,64,0,-1);
    if(at(override,20,20)!=std::array<int,4>{0,0,255,255}||
       override.explicit_order_overrides==0)
        throw std::runtime_error("RSS_UV_NATIVE_GRAPHICS_PRECEDENCE_TEST_FAIL");
    graphics.views[0].precedes[2]=0;
    auto source=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(1.,2.,0),64,64,0,0);
    if(at(source,20,20)!=std::array<int,4>{0,255,0,255}||
       source.color_authority[20*64+20]!=1)
        throw std::runtime_error("RSS_UV_NATIVE_SOURCE_LAYER_POLICY_TEST_FAIL");
    auto unknown_source=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(1.,2.,0),64,64,0,1);
    if(at(unknown_source,20,20)!=std::array<int,4>{255,0,0,255}||
       unknown_source.color_authority[20*64+20]!=2)
        throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_SOURCE_FALLBACK_TEST_FAIL");
    // The raw renderer's old contract is unchanged. Only the explicit
    // display policy reuses original candidates on a virtual camera.
    auto display_policy=realsas::rss_illustration_v1::Policy{};
    auto display=realsas::rss_illustration_v1::render(
        graphics,tex,faces,posed(1.,2.,.5),64,64,0,display_policy);
    if(at(display,20,20)!=std::array<int,4>{0,255,0,255}||
       at(display,10,20)!=std::array<int,4>{0,255,0,128})
        throw std::runtime_error("RSS_ILLUSTRATION_SOURCE_OR_AA_FAIL");
    // Address-boundary stress, deliberately NOT a compiler-generated atlas:
    // shared chart coordinates keep this test about index width, not texture quality.
    constexpr std::uint32_t dense_count=73728; // 18 pages, face IDs above uint16
    auto u32=[](std::vector<std::uint8_t>& b,std::uint32_t v){
        for(unsigned k=0;k<4;++k)b.push_back(static_cast<std::uint8_t>(v>>(8*k)));
    };
    auto digest=[&](std::vector<std::uint8_t>& b,char ch){
        u32(b,64);b.insert(b.end(),64,static_cast<std::uint8_t>(ch));
    };
    auto f32=[&](std::vector<std::uint8_t>& b,float v){
        std::uint32_t bits;std::memcpy(&bits,&v,4);u32(b,bits);
    };
    std::vector<std::uint8_t> dense_blob{'R','S','U','V','P','0','0','1'};
    u32(dense_blob,1);u32(dense_blob,dense_count);u32(dense_blob,18);
    digest(dense_blob,'a');digest(dense_blob,'b');digest(dense_blob,'c');
    for(unsigned p=0;p<18;++p){
        std::vector<std::uint8_t> b{'R','S','U','V','T','0','0','1'};
        for(auto v:{1u,8u,8u,4096u,3u})u32(b,v);
        digest(b,'a');digest(b,'d');digest(b,'c');
        for(unsigned f=0;f<4096;++f)
            for(const auto& uv:tex.face_uv[0])for(float v:uv)f32(b,v);
        b.insert(b.end(),8*64+2*64,0);
        for(unsigned i=0;i<64;++i){
            b.push_back(p==0?255:0);b.push_back(0);
            b.push_back(p==17?255:0);b.push_back(255);
        }
        b.insert(b.end(),64,1);b.insert(b.end(),64+2*64,0);
        u32(dense_blob,p*4096);u32(dense_blob,static_cast<std::uint32_t>(b.size()));
        dense_blob.insert(dense_blob.end(),b.begin(),b.end());
    }
    auto dense_tex=realsas::rss_uv_v1::parse_texture_or_pages(dense_blob);
    auto compact_tex=realsas::rss_uv_v1::parse_texture_or_pages(dense_blob,true);
    std::size_t dense_bytes=0,compact_bytes=0;
    std::vector<std::uint32_t> packed_pages;
    bool all_opaque=true;
    for(std::size_t i=0;i<dense_tex.pages.size();++i){
        const auto& d=dense_tex.pages[i];
        const auto& s=compact_tex.pages.at(i);
        if(!s.has_compact_display()||d.inferred_log_uncertainty_half!=s.inferred_log_uncertainty_half)
            throw std::runtime_error("RSS_CPU_COMPACT_PAGE_ADMISSION");
        dense_bytes+=d.display_storage_bytes();compact_bytes+=s.display_storage_bytes();
        auto gpu=realsas::rss_uv_v1::append_display_page(s,packed_pages,128u*1024u*1024u,all_opaque);
        for(std::size_t p=0;p<std::size_t(d.width)*d.height;++p){
            const auto expected=d.display_record(p);
            if(s.display_record(p)!=expected||
               realsas::rss_gpu_texel_v1::decode(packed_pages,gpu,d.width,p%d.width,p/d.width)!=expected)
                throw std::runtime_error("RSS_CPU_COMPACT_PAGE_RECORD_DRIFT");
        }
    }
    if(compact_bytes>=dense_bytes||!all_opaque||
       dense_tex.resident_array_bytes()<dense_bytes||
       compact_tex.resident_array_bytes()<compact_bytes||
       compact_tex.resident_array_bytes()>=dense_tex.resident_array_bytes())
        throw std::runtime_error("RSS_CPU_COMPACT_PAGE_CAPACITY");
    // The production uploader keeps only the global address plan and one
    // dense fallback scratch page. Compare against the old aggregate ABI.
    {
        auto mixed=compact_tex;
        mixed.pages.at(7)=dense_tex.pages.at(7);
        const auto plan=realsas::rss_uv_v1::plan_gpu_upload(mixed,128u*1024u*1024u);
        if(plan.pages.size()!=mixed.pages.size()||plan.resident_words!=packed_pages.size()||
           !plan.opaque)
            throw std::runtime_error("RSS_GPU_UPLOAD_PLAN_DRIFT");
        std::vector<std::uint32_t> scratch;
        std::size_t offset=0;
        for(const auto& entry:plan.pages){
            const auto& words=realsas::rss_uv_v1::gpu_upload_page_words(entry,scratch);
            if(entry.storage.base!=offset||
               entry.storage.resident_words!=words.size()||
               offset+words.size()>packed_pages.size()||
               !std::equal(words.begin(),words.end(),packed_pages.begin()+offset))
                throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_ABI_DRIFT");
            if(entry.texture->has_compact_display()){
                if(&words!=&entry.texture->compact_words||!scratch.empty())
                    throw std::runtime_error("RSS_GPU_UPLOAD_COMPACT_COPY");
            }else if(&words!=&scratch)
                throw std::runtime_error("RSS_GPU_UPLOAD_DENSE_FALLBACK");
            offset+=words.size();
        }
        if(offset!=plan.resident_words)
            throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_COVERAGE");
        bool rejected=false;
        try{(void)realsas::rss_uv_v1::plan_gpu_upload(mixed,offset*4-4);}
        catch(const std::runtime_error& e){rejected=std::string(e.what())=="RSS_GPU_TEXTURE_RESIDENCY_BUDGET";}
        if(!rejected)throw std::runtime_error("RSS_GPU_UPLOAD_BUDGET_GATE");
        std::cout<<"RSS_GPU_PAGE_UPLOAD_ABI_PASS\n";
    }
    std::cout<<"RSS_CPU_COMPACT_DISPLAY_BYTES "<<dense_bytes<<" -> "<<compact_bytes<<"\n";
    if(dense_tex.faces!=dense_count||dense_tex.first_page_faces.back()!=69632u)
        throw std::runtime_error("RSS_DENSE_PAGE_ADDRESS_DRIFT");
    auto dense_gfx=graphics;
    dense_gfx.face_fragment_index.assign(dense_count,0);
    dense_gfx.face_fragment_index.back()=1;
    std::vector<std::array<std::uint32_t,3>> dense_faces(dense_count,{{3,4,5}});
    dense_faces.front()={{0,1,2}};
    dense_faces.back()={{65533,65534,65535}};
    std::vector<Projected> dense_pose(65536,{-100.,-100.,1.});
    dense_pose[0]={10.,10.,2.};dense_pose[1]={54.,10.,2.};dense_pose[2]={10.,54.,2.};
    dense_pose[65533]={10.,10.,1.};dense_pose[65534]={54.,10.,1.};dense_pose[65535]={10.,54.,1.};
    // Check the parser with the high vertex index as well.
    std::vector<std::uint8_t> pose_blob_dense{'R','S','P','O','S','E','0','1'};
    for(auto v:{1u,65536u,dense_count,1u,64u,64u})u32(pose_blob_dense,v);
    for(const auto& f:dense_faces)for(auto v:f)u32(pose_blob_dense,v);
    for(const auto& p:dense_pose)for(double v:{p.x,p.y,p.z}){
        std::uint64_t bits;std::memcpy(&bits,&v,8);
        for(unsigned k=0;k<8;++k)pose_blob_dense.push_back(static_cast<std::uint8_t>(bits>>(8*k)));
    }
    auto dense_parsed=parse_poses(pose_blob_dense,dense_count);
    if(dense_parsed.faces!=dense_faces||dense_parsed.vertex_count()!=65536u)
        throw std::runtime_error("RSS_DENSE_POSE_ADDRESS_DRIFT");
    auto dense_cpu=realsas::rss_illustration_v1::render(dense_gfx,dense_tex,dense_parsed.faces,
        dense_parsed.projected(0,0),64,64,0,display_policy);
    auto compact_front=realsas::rss_illustration_v1::render(dense_gfx,
        compact_tex,dense_parsed.faces,dense_parsed.projected(0,0),64,64,0,display_policy);
    if(compact_front.rgba!=dense_cpu.rgba||compact_front.unknown!=dense_cpu.unknown)
        throw std::runtime_error("RSS_CPU_COMPACT_FRONT_RENDER_DRIFT");
    if(at(dense_cpu,20,20)!=std::array<int,4>{0,0,255,255})
        throw std::runtime_error("RSS_DENSE_HIGH_FACE_VISIBILITY");
    // Swap physical depth, preserving addresses and page order.
    for(unsigned i:{65533u,65534u,65535u})dense_pose[i].z=3.;
    const auto dense_back=realsas::rss_illustration_v1::render(
        dense_gfx,dense_tex,dense_faces,dense_pose,64,64,0,display_policy);
    auto compact_back=realsas::rss_illustration_v1::render(dense_gfx,compact_tex,dense_faces,dense_pose,64,64,0,display_policy);
    if(compact_back.rgba!=dense_back.rgba||compact_back.unknown!=dense_back.unknown)
        throw std::runtime_error("RSS_CPU_COMPACT_BACK_RENDER_DRIFT");
    if(at(dense_back,20,20)!=std::array<int,4>{255,0,0,255})
        throw std::runtime_error("RSS_DENSE_GLOBAL_PAGE_DEPTH");
    dense_blob[12]=1;dense_blob[13]=64;dense_blob[14]=1; // 81921 faces
    bool dense_rejected=false;
    try{(void)realsas::rss_uv_v1::parse_texture_or_pages(dense_blob);}
    catch(const std::runtime_error& e){dense_rejected=std::string(e.what())=="RSS_UV_NATIVE_PAGED_CARDINALITY";}
    if(!dense_rejected)throw std::runtime_error("RSS_DENSE_ADDRESS_CAP");
    std::cout<<"RSS_DENSE_65536_ADDRESS_AND_DEPTH_PASS\n";
    // Mixed support, original disagreement, translucent generated color,
    // missing source/inferred taps and provenance retention.
    {
        auto d=tex;
        const auto n=std::size_t(d.width)*d.height;
        d.inferred_log_uncertainty_half.assign(n,0x3c00u);
        d.generated_rgba.assign(4*n,0);d.generated_mask.assign(n,0);
        d.generated_confidence.assign(n,0);d.generated_view.assign(n,255);
        for(std::size_t p=0;p<n;++p){
            if(d.source_mask[p]){
                d.source_mask[n+p]=1;
                d.source_rgba[4*(n+p)]=255;d.source_rgba[4*(n+p)+3]=255;
                d.conflict[p]=1;
            }else if(!d.source_mask[n+p]){
                d.generated_mask[p]=1;d.generated_confidence[p]=191;d.generated_view[p]=3;
                d.generated_rgba[4*p+2]=241;d.generated_rgba[4*p+3]=96;
            }
        }
        auto s=d;
        realsas::rss_uv_v1::compact_validated_display_page(s);
        if(!s.has_compact_display()||!s.has_generated()||s.compact_opaque||
           s.generated_confidence!=d.generated_confidence||s.generated_view!=d.generated_view||
           s.inferred_log_uncertainty_half!=d.inferred_log_uncertainty_half)
            throw std::runtime_error("RSS_CPU_COMPACT_MIXED_PROVENANCE_DRIFT");
        for(std::size_t p=0;p<n;++p)
            if(s.display_record(p)!=d.display_record(p))
                throw std::runtime_error("RSS_CPU_COMPACT_MIXED_RECORD_DRIFT");
        for(std::uint32_t f=0;f<d.faces;++f)for(unsigned i=0;i<=8;++i)
            for(unsigned j=0;j<=8-i;++j)for(int view=-1;view<2;++view)
                for(bool resolve:{false,true}){
                    const std::array<double,3> bary{{i/8.,j/8.,(8-i-j)/8.}};
                    const auto a=realsas::rss_uv_v1::sample_texture(d,f,bary,view,resolve);
                    const auto b=realsas::rss_uv_v1::sample_texture(s,f,bary,view,resolve);
                    if(a.rgba!=b.rgba||a.authority!=b.authority)
                        throw std::runtime_error("RSS_CPU_COMPACT_MIXED_SAMPLE_DRIFT");
                }
        Texture tiny;tiny.width=tiny.height=1;
        tiny.source_rgba.resize(8);tiny.source_mask.resize(2);
        tiny.inferred_rgba.resize(4);tiny.inferred_mask.resize(1);tiny.conflict.resize(1);
        realsas::rss_uv_v1::compact_validated_display_page(tiny);
        if(tiny.has_compact_display()||tiny.source_rgba.size()!=8)
            throw std::runtime_error("RSS_CPU_COMPACT_DENSE_FALLBACK");
    }
#ifdef RSS_ENABLE_GL_COMPUTE
    {
        // Odd width exercises integer mask packing. The downstream GPU
        // consumer samples the actual resident textures without CPU pixels.
        realsas::rss_gpu_v1::Context context;
        {
            realsas::rss_gpu_v1::Session dense_session(compact_tex,dense_faces);
            realsas::rss_gpu_v1::Metrics dense_metrics;
            for(unsigned i:{65533u,65534u,65535u})dense_pose[i].z=1.;
            auto front=dense_session.render(dense_gfx,dense_pose,64,64,0,display_policy,dense_metrics);
            for(unsigned i:{65533u,65534u,65535u})dense_pose[i].z=3.;
            auto back=dense_session.render(dense_gfx,dense_pose,64,64,0,display_policy,dense_metrics);
            if(front.rgba!=dense_cpu.rgba||front.unknown!=dense_cpu.unknown||
               back.rgba!=dense_back.rgba||back.unknown!=dense_back.unknown)
                throw std::runtime_error("RSS_GPU_DENSE_PAGE_ADDRESS_PARITY");
            std::cout<<"RSS_GPU_DENSE_65536_ADDRESS_PASS\n";
        }
        realsas::rss_gpu_v1::Session session(tex,faces);
        realsas::rss_gpu_v1::Metrics metrics;
        const auto pose=posed(1.,2.,.5);
        const auto live=session.dispatch_resident(graphics,pose,63,65,0,display_policy,metrics);
        if(metrics.readback_bytes!=4||!session.opaque_fast_path()||
           !glIsTexture(live.rgba)||!glIsTexture(live.unknown))
            throw std::runtime_error("RSS_GPU_RESIDENT_TEXTURE_HANDOFF");
        const char* probe_source=R"GLSL(
#version 430 core
layout(local_size_x=1) in;
uniform sampler2D color_tex;
uniform usampler2D unknown_tex;
layout(std430,binding=0) writeonly buffer Result { uint result[]; };
void main(){
    result[0]=packUnorm4x8(texelFetch(color_tex,ivec2(20,20),0));
    result[1]=texelFetch(unknown_tex,ivec2(20,20),0).r;
}
)GLSL";
        const auto probe=realsas::rss_gpu_v1::compile_program(probe_source);
        GLuint buffer=0;
        glGenBuffers(1,&buffer);glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,8,nullptr,GL_DYNAMIC_READ);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffer);
        glUseProgram(probe);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,live.rgba);
        glUniform1i(glGetUniformLocation(probe,"color_tex"),0);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,live.unknown);
        glUniform1i(glGetUniformLocation(probe,"unknown_tex"),1);
        glDispatchCompute(1,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        std::array<std::uint32_t,2> pixel{};
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,8,pixel.data());
        glDeleteBuffers(1,&buffer);glDeleteProgram(probe);
        glActiveTexture(GL_TEXTURE0);
        realsas::rss_gpu_v1::check_gl("resident consumer sample");
        if(pixel[0]!=0xff00ff00u||pixel[1]!=0)
            throw std::runtime_error("RSS_GPU_RESIDENT_CONSUMER_SAMPLE");
        const auto exported=session.readback(live,metrics);
        const auto cpu=realsas::rss_illustration_v1::render(
            graphics,tex,faces,pose,63,65,0,display_policy);
        if(exported.unknown!=cpu.unknown||metrics.readback_bytes!=4+63*65*5)
            throw std::runtime_error("RSS_GPU_RESIDENT_MASK_OR_READBACK_BYTES");
        for(std::size_t i=0;i<cpu.rgba.size();++i)
            if(std::abs(int(cpu.rgba[i])-int(exported.rgba[i]))>1)
                throw std::runtime_error("RSS_GPU_RESIDENT_RGBA_PARITY");
        // The declared relation overrides only its own pair, not the
        // whole depth order. Switching a view's relation invalidates the
        // cache even when mesh identity and frame geometry are unchanged.
        auto precedence=graphics;
        precedence.views[0].precedes[2]=1;
        const auto ordered=session.dispatch_resident(precedence,pose,63,65,0,display_policy,metrics);
        if(!session.explicit_order_enabled()||session.opaque_fast_path()||
           metrics.order_upload_bytes==0)
            throw std::runtime_error("RSS_GPU_ORDER_BINDING");
        const auto ordered_img=session.readback(ordered,metrics);
        const auto ordered_cpu=realsas::rss_illustration_v1::render(
            precedence,tex,faces,pose,63,65,0,display_policy);
        if(at(ordered_img,20,20)!=std::array<int,4>{0,0,255,255}||
           ordered_img.unknown!=ordered_cpu.unknown)
            throw std::runtime_error("RSS_GPU_ORDER_OVERRIDE");
        for(std::size_t i=0;i<ordered_cpu.rgba.size();++i)
            if(std::abs(int(ordered_cpu.rgba[i])-int(ordered_img.rgba[i]))>1)
                throw std::runtime_error("RSS_GPU_ORDER_RGBA_PARITY");
        const auto repeated=session.dispatch_resident(precedence,pose,63,65,0,display_policy,metrics);
        if(metrics.order_upload_bytes!=0)throw std::runtime_error("RSS_GPU_ORDER_CACHE");
        const auto physical=session.dispatch_resident(graphics,pose,63,65,0,display_policy,metrics);
        if(session.explicit_order_enabled()||!session.opaque_fast_path()||metrics.order_upload_bytes!=0||
           at(session.readback(physical,metrics),20,20)!=std::array<int,4>{0,255,0,255})
            throw std::runtime_error("RSS_GPU_ORDER_PHYSICAL_RESTORE");
        // Even an opaque foreground must not hide a cycle in a hit stack.
        auto invalid=precedence;invalid.views[0].precedes[1]=1;
        bool refused=false;
        try{session.dispatch_resident(invalid,pose,63,65,0,display_policy,metrics);}
        catch(const std::runtime_error& e){refused=std::string(e.what())=="RSS_GPU_PIXEL_ORDER_CYCLE";}
        if(!refused)throw std::runtime_error("RSS_GPU_RESIDENT_PRECEDENCE_GUARD");
        bool expired=false;
        try{session.validate_resident(physical);}
        catch(const std::runtime_error&){expired=true;}
        if(!expired)throw std::runtime_error("RSS_GPU_RESIDENT_ERROR_INVALIDATION");
        // A third, incomparable hit at depth 2 must beat the eligible blue
        // hit at depth 3, although blue is constrained ahead of green at 1.
        auto three=tex;three.faces=3;
        three.face_uv.push_back({{{.1875f,.6875f},{.4375f,.6875f},{.1875f,.9375f}}});
        for(unsigned y=5;y<8;++y)for(unsigned x=1;x<=3;++x){
            const auto p=y*8+x;three.source_mask[p]=0;
            three.inferred_mask[p]=1;
            three.inferred_rgba[4*p]=255;three.inferred_rgba[4*p+1]=255;
            three.inferred_rgba[4*p+2]=0;three.inferred_rgba[4*p+3]=255;
        }
        auto three_faces=faces;three_faces.push_back({6,7,8});
        auto three_pose=posed(1.,3.,.5);
        three_pose.insert(three_pose.end(),{{10.5,10.,2.},{54.5,10.,2.},{10.5,54.,2.}});
        auto three_graphics=graphics;
        three_graphics.face_fragment_index={0,1,2};
        three_graphics.fragment_ids={"green","blue","yellow"};
        for(auto& v:three_graphics.views){
            v.visible_fragment={1,1,1};v.topological_order={1,0,2};
            v.precedes.assign(9,0);v.precedes[3]=1;
        }
        realsas::rss_gpu_v1::Session three_session(three,three_faces);
        const auto third=three_session.dispatch_resident(three_graphics,three_pose,63,65,0,display_policy,metrics);
        const auto third_img=three_session.readback(third,metrics);
        const auto third_cpu=realsas::rss_illustration_v1::render(
            three_graphics,three,three_faces,three_pose,63,65,0,display_policy);
        if(at(third_img,20,20)!=std::array<int,4>{255,255,0,255}||
           third_img.unknown!=third_cpu.unknown)
            throw std::runtime_error("RSS_GPU_ORDER_INCOMPARABLE_DEPTH");
        for(std::size_t i=0;i<third_cpu.rgba.size();++i)
            if(std::abs(int(third_cpu.rgba[i])-int(third_img.rgba[i]))>1)
                throw std::runtime_error("RSS_GPU_ORDER_THREE_HIT_PARITY");
        std::cout<<"RSS_GPU_EXPLICIT_ORDER_AND_DEPTH_PASS\n";
        auto crowded=tex;crowded.faces=33;crowded.face_uv.resize(33,tex.face_uv[0]);
        auto crowded_graphics=graphics;crowded_graphics.face_fragment_index.assign(33,0);
        std::vector<std::array<std::uint32_t,3>> crowded_faces(33,faces[0]);
        realsas::rss_gpu_v1::Session crowded_session(crowded,crowded_faces);
        bool overflow=false;
        try{crowded_session.dispatch_resident(crowded_graphics,pose,63,65,0,display_policy,metrics);}
        catch(const std::runtime_error& e){overflow=std::string(e.what())=="RSS_GPU_LAYER_OVERFLOW";}
        if(!overflow)throw std::runtime_error("RSS_GPU_RESIDENT_OVERFLOW_GUARD");
        // A ring with a fully enclosed transparent hole and a separate
        // unknown triangle. Exact four-connectivity is required; ordinary
        // dilation or eight-connected flood fill would paint wrong pixels.
        std::vector<Projected> ring_pose;
        std::vector<std::array<std::uint32_t,3>> ring_faces;
        const auto rect=[&](double x0,double y0,double x1,double y1){
            auto v=static_cast<std::uint32_t>(ring_pose.size());
            ring_pose.insert(ring_pose.end(),{{x0,y0,1.},{x1,y0,1.},{x1,y1,1.},{x0,y1,1.}});
            ring_faces.push_back({v,v+1,v+2});ring_faces.push_back({v,v+2,v+3});
        };
        rect(10,10,50,15);rect(10,45,50,50);
        rect(10,15,15,45);rect(45,15,50,45);
        ring_pose.insert(ring_pose.end(),{{3.,23.,1.},{8.,23.,1.},{3.,28.,1.}});
        ring_faces.push_back({16,17,18});
        auto ring_tex=tex;
        ring_tex.faces=9;ring_tex.face_uv.assign(9,tex.face_uv[0]);
        ring_tex.face_uv.back()=tex.face_uv[1];
        for(unsigned y=0;y<8;++y)for(unsigned x=4;x<=6;++x)
            ring_tex.inferred_mask[y*8+x]=0;
        auto ring_graphics=graphics;ring_graphics.face_fragment_index.assign(9,0);
        realsas::rss_gpu_v1::Session ring_session(ring_tex,ring_faces);
        auto ink_policy=display_policy;ink_policy.exterior_ink_px=2;
        for(unsigned radius=1;radius<=4;++radius){
            ink_policy.exterior_ink_px=radius;
            const auto ring_frame=ring_session.dispatch_resident(
                ring_graphics,ring_pose,63,65,0,ink_policy,metrics);
            if(metrics.readback_bytes!=4)throw std::runtime_error("RSS_GPU_INK_READBACK");
            const auto gpu_ink=ring_session.readback(ring_frame,metrics);
            const auto cpu_ink=realsas::rss_illustration_v1::render(
                ring_graphics,ring_tex,ring_faces,ring_pose,63,65,0,ink_policy);
            if(gpu_ink.unknown!=cpu_ink.unknown||
               at(gpu_ink,15,30)!=std::array<int,4>{0,0,0,0}||
               at(gpu_ink,9,30)!=std::array<int,4>{20,22,28,255}||
               !gpu_ink.unknown[24*63+4]||
               at(gpu_ink,8,23)!=std::array<int,4>{0,0,0,0})
                throw std::runtime_error("RSS_GPU_INK_EXTERIOR_OR_UNKNOWN");
            for(std::size_t i=0;i<cpu_ink.rgba.size();++i)
                if(std::abs(int(cpu_ink.rgba[i])-int(gpu_ink.rgba[i]))>1)
                    throw std::runtime_error("RSS_GPU_INK_RGBA_PARITY");
        }
        std::cout<<"RSS_GPU_EXTERIOR_INK_CONNECTIVITY_PASS\n";
        std::cout<<"RSS_GPU_RESIDENT_CONSUMER_AND_OVERFLOW_PASS\n";
    }
#endif
    const std::array<double,3> virtual_bary{{.5,.25,.25}};
    const auto source_conflict=2*8+2;
    tex.source_mask[64+source_conflict]=1;
    tex.source_rgba[4*(64+source_conflict)]=255;
    tex.source_rgba[4*(64+source_conflict)+3]=255;
    tex.conflict[source_conflict]=1;
    const auto disputed=realsas::rss_uv_v1::sample_texture(tex,0,virtual_bary,-1,true);
    if(disputed.authority!=2||disputed.rgba[0]<.999)
        throw std::runtime_error("RSS_ILLUSTRATION_SOURCE_CONFLICT_FAIL");
    tex.source_mask[64+source_conflict]=0;
    for(unsigned ch=0;ch<4;++ch)tex.source_rgba[4*(64+source_conflict)+ch]=0;
    tex.conflict[source_conflict]=0;
    // Exterior ink cannot change existing colored pixels or fill unknown.
    realsas::rss_illustration_v1::DisplayImage ink{5,5,
        std::vector<std::uint8_t>(100),std::vector<std::uint8_t>(25)};
    ink.rgba[4*12]=255;ink.rgba[4*12+3]=255;ink.unknown[7]=1;
    display_policy.exterior_ink_px=1;
    realsas::rss_illustration_v1::apply_exterior_ink(ink,display_policy);
    if(at(ink,2,2)!=std::array<int,4>{255,0,0,255}||
       at(ink,2,3)!=std::array<int,4>{20,22,28,255}||
       at(ink,2,1)!=std::array<int,4>{0,0,0,0})
        throw std::runtime_error("RSS_ILLUSTRATION_EXTERIOR_INK_FAIL");
    std::cout<<"RSS_ILLUSTRATION_SOURCE_COVERAGE_INK_PASS\n";
    // The source map has isolated pixel coverage in many real character
    // assets. An observed tap must NEVER be renormalized across a missing
    // neighboring texel and given source provenance.
    const std::array<double,3> sample_bary{{.5,.25,.25}};
    const auto supported=realsas::rss_uv_v1::sample_texture(
        tex,0,sample_bary,0
    );
    if(supported.authority!=1||
       supported.rgba[1]<.999)
        throw std::runtime_error("RSS_UV_NATIVE_ORIGINAL_BILINEAR_SUPPORT_BASELINE");
    const auto missing=2*8+2;
    tex.source_mask[missing]=0;
    for(int channel=0;channel<4;++channel)
        tex.source_rgba[4*missing+channel]=0;
    const auto repaired=realsas::rss_uv_v1::sample_texture(
        tex,0,sample_bary,0
    );
    if(repaired.authority!=2||
       repaired.rgba[0]<.999||
       repaired.rgba[1]>1e-8)
        throw std::runtime_error("RSS_UV_NATIVE_SOURCE_UNKNOWN_BLEED_FORBIDDEN");
    tex.source_mask[missing]=1;
    tex.source_rgba[4*missing+1]=255;
    tex.source_rgba[4*missing+3]=255;
    auto moved=realsas::rss_uv_v1::render(graphics,tex,faces,
        posed(1.,2.,12.),64,64,0,-1);
    if(at(moved,20,20)==at(original,20,20)||at(moved,42,20)!=at(original,20,20))
        throw std::runtime_error("RSS_UV_NATIVE_POSED_TRANSLATION_TEST_FAIL");
    // A rectangular UV bounding box is NOT proof of membership in this
    // triangular face chart. The positive-weight tap at texel (3,2) is
    // outside face 0 although it is inside the chart's UV AABB; the source
    // mask there may belong to a neighboring face. Never blend/claim it.
    const std::array<double,3> near_uv_edge{{.05,.70,.25}};
    const auto chart_edge=realsas::rss_uv_v1::sample_texture(
        tex,0,near_uv_edge,0
    );
    if(chart_edge.authority!=2||chart_edge.rgba[0]<.999||
       chart_edge.rgba[1]>1e-8)
        throw std::runtime_error("RSS_UV_NATIVE_TRIANGLE_SOURCE_CHART_BLEED");
    // Inverse-depth interpolation is WRONG for an orthographic camera.
    // Paint a position-varying inferred gradient to expose UV drift when
    // a character's joints move vertices in depth without moving their XY.
    for(int y=0;y<8;++y)for(int x=1;x<=3;++x){
        const auto p=y*8+x;
        tex.inferred_rgba[4*p]=static_cast<std::uint8_t>(20+50*x);
        tex.inferred_rgba[4*p+1]=0;
        tex.inferred_rgba[4*p+2]=static_cast<std::uint8_t>(20+35*y);
        tex.inferred_rgba[4*p+3]=255;
    }
    const std::vector<Projected> depth_gradient={
        {10,10,1.},{54,10,6.},{10,54,10.},
        {10,10,30.},{54,10,30.},{10,54,30.},
    };
    const auto tilted=realsas::rss_uv_v1::render(
        graphics,tex,faces,depth_gradient,64,64,0,-1
    );
    const double w1=(20.5-10.)/44.,w2=(20.5-10.)/44.;
    const std::array<double,3> affine_bary{{1.-w1-w2,w1,w2}};
    const auto expected_gradient=realsas::rss_uv_v1::sample_texture(
        tex,0,affine_bary,-1
    );
    if(expected_gradient.authority!=2||
       tilted.front_face[20*64+20]!=0)
        throw std::runtime_error("RSS_UV_NATIVE_ORTHO_GRADIENT_DOMAIN");
    for(int channel=0;channel<4;++channel){
        const auto expected=static_cast<int>(std::floor(
            expected_gradient.rgba[channel]*255.+.5
        ));
        if(std::abs(at(tilted,20,20)[channel]-expected)>1)
            throw std::runtime_error("RSS_UV_NATIVE_ORTHO_UV_AFFINE_DRIFT");
    }
    // The same triangles can swap first-hit ownership ACROSS PIXELS due to
    // the pose's true interpolated depth, not average face depth or order.
    auto crossing=depth_gradient;
    for(int vertex=3;vertex<6;++vertex)crossing[vertex].z=3.5;
    const auto crossed=realsas::rss_uv_v1::render(
        graphics,tex,faces,crossing,64,64,0,-1
    );
    if(crossed.front_face[12*64+12]!=0||
       crossed.front_face[20*64+20]!=1||
       crossed.overlapping_pixels==0)
        throw std::runtime_error("RSS_UV_NATIVE_ORTHO_MOVING_FIRST_HIT_DRIFT");
    // Two overlapping candidate faces retain their original RGB textures.
    // A requested semantic 2D stratum can independently show only one face,
    // but the default full image never discards uncertain semantic evidence.
    tex.role_count=4u;
    tex.role_schema_digest=std::string(64,'a');
    tex.face_role_probability={
        .85f,.05f,.05f,.05f,
        .05f,.05f,.85f,.05f,
    };
    tex.face_role_candidate={0u,2u};
    const auto role0=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1,0
    );
    const auto role2=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1,2
    );
    const auto all_roles=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1
    );
    const auto role2_when_front=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(2.,1.,0),64,64,0,-1,2
    );
    if(at(role0,20,20)!=at(all_roles,20,20)||
       at(role2,20,20)!=std::array<int,4>{0,0,0,0}||
       role2.front_face[20*64+20]!=-1||
       at(role2_when_front,20,20)!=std::array<int,4>{0,0,255,255}||
       role0.front_face[20*64+20]!=0||
       role2_when_front.front_face[20*64+20]!=1)
        throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_SUBLAYER_NOT_CONSUMED");
    // The role2 back layer has a fully opaque role0 occluder in front;
    // exporting role2 must NOT expose a fake rear layer. When the posed
    // depth order reverses, the role2 pass becomes visible automatically.
    if(role2.overlapping_pixels==0)
        throw std::runtime_error("RSS_UV_NATIVE_ROLE_OCCLUSION_NOT_MEASURED");
    tex.face_role_candidate[0]=255u;
    const auto unknown=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1,0
    );
    if(unknown.front_face[20*64+20]>=0)
        throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_UNKNOWN_NOT_ABSTAINED");
    const auto still_visible=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1
    );
    if(at(still_visible,20,20)!=at(all_roles,20,20))
        throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_SUPPRESSED_PUPPET");
    // A semi-transparent nonmatching foreground cannot be removed from
    // the occlusion stack. The rear selected role receives exactly the
    // foreground's remaining transmittance, never opaque rear exposure.
    for(int y=0;y<8;++y)for(int x=1;x<=3;++x)
        tex.inferred_rgba[4*(y*8+x)+3]=128;
    const auto rear_through_alpha=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1,2
    );
    const auto visible_blue=at(rear_through_alpha,20,20);
    if(rear_through_alpha.front_face[20*64+20]!=1||
       visible_blue[0]!=0||visible_blue[1]!=0||
       visible_blue[2]!=255||
       visible_blue[3]<125||visible_blue[3]>129)
        throw std::runtime_error("RSS_UV_NATIVE_ROLE_TRANSMITTANCE_DRIFT");
    // Geometric occlusion must survive the complete absence of RGB.
    // Otherwise a blue surface behind an uncolored face leaks through.
    const auto center=static_cast<std::size_t>(20*64+20);
    for(int y=0;y<8;++y)for(int x=1;x<=3;++x){
        const auto p=static_cast<std::size_t>(y*8+x);
        tex.inferred_mask[p]=0u;
        tex.source_mask[p]=0u;
    }
    const auto unknown_front=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1
    );
    if(at(unknown_front,20,20)!=std::array<int,4>{0,0,0,0}||
       unknown_front.unknown_occlusion[center]!=1u||
       unknown_front.unknown_occlusion_pixels==0||
       unknown_front.front_face[center]!=-1)
        throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_FRONT_OCCLUSION_LEAK");
    const auto known_front=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(2.,1.,0),64,64,0,-1
    );
    if(at(known_front,20,20)!=std::array<int,4>{0,0,255,255}||
       known_front.unknown_occlusion[center]!=0u)
        throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_BACK_BLOCKED_FRONT");
    // A known alpha-zero texel must remain transparent, unlike UNKNOWN.
    for(int y=0;y<8;++y)for(int x=1;x<=3;++x){
        const auto p=static_cast<std::size_t>(y*8+x);
        tex.inferred_mask[p]=1u;
        tex.inferred_rgba[4*p+3]=0u;
    }
    const auto transparent_front=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1
    );
    if(at(transparent_front,20,20)!=std::array<int,4>{0,0,255,255}||
       transparent_front.unknown_occlusion[center]!=0u)
        throw std::runtime_error("RSS_UV_NATIVE_KNOWN_TRANSPARENCY_REGRESSION");
    // With a translucent known front and an unknown rear, preserve only
    // the known contribution and signal unresolved background ownership.
    for(int y=0;y<8;++y){
        for(int x=1;x<=3;++x){
            const auto p=static_cast<std::size_t>(y*8+x);
            // The preceding orthographic-gradient fixture changed the
            // foreground RGB; reset it before asserting exact red alpha.
            tex.inferred_rgba[4*p]=255u;
            tex.inferred_rgba[4*p+1]=0u;
            tex.inferred_rgba[4*p+2]=0u;
            tex.inferred_rgba[4*p+3]=128u;
        }
        for(int x=4;x<=6;++x)
            tex.inferred_mask[y*8+x]=0u;
    }
    const auto translucent_over_unknown=realsas::rss_uv_v1::render(
        graphics,tex,faces,posed(1.,2.,0),64,64,0,-1
    );
    if(at(translucent_over_unknown,20,20)!=std::array<int,4>{255,0,0,128}||
       translucent_over_unknown.unknown_occlusion[center]!=1u)
        throw std::runtime_error("RSS_UV_NATIVE_PARTIAL_ALPHA_UNKNOWN_REAR");
    std::cout<<"RSS_UV_NATIVE_UNKNOWN_COVERAGE_OCCLUSION_PASS\n";
    std::cout<<"RSS_UV_NATIVE_SEMANTIC_SUBLAYER_CONSUMER_PASS\n";
    std::cout<<"RSS_UV_NATIVE_ORTHOGRAPHIC_CHART_AND_MOVING_DEPTH_PASS\n";
    std::cout<<"RSS_UV_NATIVE_POSED_DEPTH_AND_PARTIAL_ORDER_PASS\n";
    return 0;
}
}
namespace {
void validate_preview_graphics_v1(const std::map<std::string,std::string>& manifest,const State& graphics){
    // This archive's virtual axis was selected from the mesh, not
    // registered to any of the eight learned/observed view schedules.
    // Never accept source-view hiding or precedence under that axis,
    // even if someone rewrites and rehashes the entire manifest.
    if(manifest.at("virtual_preview_camera_registered_to_graphics_view")!="0"||
       manifest.at("virtual_preview_draw_policy")!=
           "ALL_CANONICAL_FRAGMENTS_POSED_DEPTH_ONLY"||
       manifest.at("texture_layer_draw_order_authority")!=
           "POSED_DEPTH_ONLY_FOR_UNREGISTERED_VIRTUAL_CAMERA"||
       graphics.views.empty())
        throw std::runtime_error(
            "RSS_UV_PREVIEW_UNREGISTERED_VIEW_POLICY_DRIFT"
        );
    const bool eight=manifest.at("schema")==
        "RealSaS.RSSvNext.NativeInteractivePuppetPreview.v2";
    if(
        manifest.count("presentation_profile")!=1||
        manifest.at("presentation_profile")!=
          (eight?"EIGHT_YAW_45":"SINGLE_CAMERA_2D")||
        manifest.count("native_view_count")!=1||
        manifest.at("native_view_count")!=(eight?"8":"1")
    )throw std::runtime_error(
        "RSS_UV_PREVIEW_PRESENTATION_PROFILE_DRIFT"
    );
    if(eight&&graphics.views.size()!=8)
        throw std::runtime_error("RSS_UV_PREVIEW_EIGHT_WAY_VIEW_COUNT");
    const auto n=graphics.fragment_ids.size();
    for(std::size_t vi=0;vi<(eight?8u:1u);++vi){
        const auto& selected=graphics.views[vi];
        bool valid=selected.visible_fragment.size()==n&&
                   selected.topological_order.size()==n&&
                   (selected.precedes.empty()||selected.precedes.size()==n*n);
        if(valid)for(std::size_t i=0;i<n;++i){
            valid=valid&&selected.visible_fragment[i]==1u&&
                  selected.topological_order[i]==i;
        }
        if(valid)for(const auto edge:selected.precedes)
            valid=valid&&edge==0u;
        if(!valid)
            throw std::runtime_error(
                "RSS_UV_PREVIEW_UNREGISTERED_VIEW_POLICY_DRIFT"
            );
    }

}
void validate_preview_texture_v1(const std::map<std::string,std::string>& manifest,const Texture& texture){
    const bool paged=!texture.pages.empty();
    if(paged){
        if(manifest.at("uv_page_transport")!="RSUVP001" ||
           manifest.at("uv_page_display_only")!="1" ||
           manifest.at("uv_page_count")!=std::to_string(texture.pages.size()) ||
           manifest.at("uv_global_face_count")!=std::to_string(texture.faces) ||
           manifest.at("uv_page_plan_sha256")!=texture.atlas_cas_sha256)
            throw std::runtime_error("RSS_UV_PREVIEW_PAGED_BINDING_DRIFT");
    }else if(manifest.count("uv_page_transport")||manifest.count("uv_page_count")||
             manifest.count("uv_page_display_only")||manifest.count("uv_global_face_count")||
             manifest.count("uv_page_plan_sha256"))
        throw std::runtime_error("RSS_UV_PREVIEW_PAGED_BINDING_DRIFT");
    const bool semantic=texture.role_count>0;
    // Legacy RSUVT001 archives had no Semantic manifest keys.
    // Keep their existing read path, but version-2 must record
    // explicit non-source role authority with no silent fallback.
    const auto candidate=manifest.find("semantic_role_sublayer_model_only");
    const auto authority=manifest.find("semantic_role_sublayer_source_qualified");
    const bool generated=texture.pages.empty()?texture.has_generated():
        texture.pages.front().has_generated();
    const auto generated_flag=manifest.find("generated_rgb_uv_candidate_present");
    const auto generated_source=manifest.find("generated_rgb_original_source_authority");
    if(generated) {
        if(generated_flag==manifest.end()||generated_flag->second!="1"||
           generated_source==manifest.end()||generated_source->second!="0")
            throw std::runtime_error("RSS_UV_NATIVE_GENERATED_FALSE_SOURCE_AUTHORITY");
    } else if(
        (generated_flag!=manifest.end()&&generated_flag->second!="0")||
        (generated_source!=manifest.end()&&generated_source->second!="0")
    )throw std::runtime_error("RSS_UV_NATIVE_GENERATED_MANIFEST_DRIFT");
    if(
        (semantic && (
            candidate==manifest.end()||candidate->second!="1"||
            authority==manifest.end()||authority->second!="0"
        ))||
        (!semantic && (
            (candidate!=manifest.end() && candidate->second!="0")||
            (authority!=manifest.end() && authority->second!="0")
        ))
    )throw std::runtime_error(
        "RSS_UV_NATIVE_SEMANTIC_SUBLAYER_FALSE_AUTHORITY"
    );

}
void validate_preview_runtime_v1(const std::map<std::string,std::string>& manifest,const State& graphics,const Texture& texture,const Poses& poses){
    const auto storage=manifest.find("pose_storage_policy");
    if(poses.canonical_storage()?(storage==manifest.end()||storage->second!=(poses.block_storage()?
        "CANONICAL_XYZ_F64_INDEPENDENT_FRAME_BLOCKS_V1":"CANONICAL_XYZ_F64_ON_DEMAND_PROJECTION_V1")):(storage!=manifest.end()))
        throw std::runtime_error("RSS_UV_PREVIEW_POSE_STORAGE_POLICY_DRIFT");
    if(
        manifest.at("native_view_count") !=
            (poses.view_count==8?"8":"1")
        || manifest.at("graphics_runtime_hash")!=graphics.runtime_graphics_hash
        ||manifest.at("canonical_mesh_lineage_hash")!=texture.mesh_hash
        ||parse_index(manifest.at("frame_count").c_str())
            !=static_cast<int>(poses.frame_count())
    )throw std::runtime_error("RSS_UV_PREVIEW_MANIFEST_RUNTIME_BINDING_DRIFT");

}
RSSPreviewEntries verified_preview_entries_v1(const std::vector<std::uint8_t>& bytes,std::map<std::string,std::string>& manifest,
    bool keep_encoded_texture=false){
    auto entries=parse_existing_rss_archive_v1(bytes);
    manifest=preview_manifest(entries.at("manifest.txt"));
    for(const auto& row:entries){
        if(row.first=="manifest.txt")continue;
        const auto expected=manifest.find("sha256:"+row.first);
        if(expected==manifest.end()||expected->second!=rss_preview_sha256_hex(row.second))
            throw std::runtime_error("RSS_UV_PREVIEW_ENTRY_SHA256_MISMATCH:"+row.first);
    }
    auto& texture=entries.at("texture.bin");
    const auto policy=manifest.find("texture_storage_policy");
    if(realsas::rss_uv_archive_v1::wrapped(texture)){
        if(policy==manifest.end()||policy->second!="NATIVE_UV_LOSSLESS_BLOCK_TRANSPORT_V1"||
           !manifest.count("texture_decoded_bytes")||!manifest.count("texture_decoded_sha256"))
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_MANIFEST_DRIFT");
        const realsas::rss_uv_archive_v1::DecodedView view(texture);
        if(manifest.at("texture_decoded_bytes")!=std::to_string(view.size())||
           manifest.at("texture_decoded_sha256")!=rss_preview_sha256_hex_impl(view,
               realsas::rss_uv_archive_v1::kMaxPagedDecoded))
            throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_MANIFEST_DRIFT");
        if(!keep_encoded_texture)texture=view.copy(0,view.size());
    }else if(policy!=manifest.end()||manifest.count("texture_decoded_bytes")||
             manifest.count("texture_decoded_sha256")){
        throw std::runtime_error("RSS_UV_ARCHIVE_CODEC_MANIFEST_DRIFT");
    }
    return entries;
}
}

#ifndef RSS_PREVIEW_LIBRARY_ONLY
int main(int argc,char** argv){
    try {
        if(argc==2&&std::string(argv[1])=="--self-test")return self_test();
        const bool archive_mode=argc>1&&std::string(argv[1])=="--rss";
        if(archive_mode ? (argc<7||argc>13)
                        : (argc<8||argc>14))
            throw std::runtime_error(
                "USAGE: rss_uv_player graphics.bin uv.bin pose.bin frame view"
                " source_view output.rgba [owner.i32 authority.u8]"
                " OR --rss preview.rss frame view source_view output.rgba"
                " [owner.i32 authority.u8] [--role=K]"
                " [--unknown-mask=path] [--presentation=source|ink|gpu-source|gpu-ink|gpu-resident-source|gpu-resident-ink] [--gpu-repeat=N] (display-only)"
            );
        std::vector<std::uint8_t> graphics_blob,texture_blob,pose_blob;
        int frame=0,view=0,source_view=-1,role_filter=-1;
        const char* output_path=nullptr;
        const char* owner_path=nullptr;
        const char* authority_path=nullptr;
        const char* unknown_mask_path=nullptr;
        std::map<std::string,std::string> manifest;
        if(archive_mode){
            auto entries=verified_preview_entries_v1(read_file(argv[2],160u*1024u*1024u),manifest,true);
            graphics_blob=std::move(entries.at("graphics.bin"));
            texture_blob=std::move(entries.at("texture.bin"));
            pose_blob=std::move(entries.at("pose.bin"));
            frame=parse_index(argv[3]);
            view=parse_index(argv[4]);
            source_view=parse_index(argv[5]);
            output_path=argv[6];
            // Optional output sidecars are parsed uniformly below.
            if(manifest.at("schema")==
                "RealSaS.RSSvNext.NativeInteractivePuppetPreview.v1"&&view!=0)
                throw std::runtime_error("RSS_UV_PREVIEW_SINGLE_PROJECTED_VIEW_ONLY");
        }else{
            graphics_blob=read_file(argv[1],16u*1024u*1024u);
            texture_blob=read_file(argv[2],512u*1024u*1024u);
            pose_blob=read_file(argv[3],64u*1024u*1024u);
            frame=parse_index(argv[4]);
            view=parse_index(argv[5]);
            source_view=parse_index(argv[6]);
            output_path=argv[7];
            // Optional output sidecars are parsed uniformly below.
        }
        bool role_seen=false, unknown_seen=false;
        std::string presentation;
        bool presentation_seen=false,gpu_repeat_seen=false;
        int gpu_repeat=1;
        for(int i=archive_mode?7:8;i<argc;){
            const std::string arg(argv[i]);
            if(arg.rfind("--presentation=",0)==0){
                if(presentation_seen)
                    throw std::runtime_error("RSS_ILLUSTRATION_DUPLICATE_POLICY");
                presentation_seen=true;
                presentation=arg.substr(15);
                if(presentation!="source" && presentation!="ink" &&
                   presentation!="gpu-source" && presentation!="gpu-ink" &&
                   presentation!="gpu-resident-source" && presentation!="gpu-resident-ink")
                    throw std::runtime_error("RSS_ILLUSTRATION_POLICY_INVALID");
                ++i;
            }else if(arg.rfind("--gpu-repeat=",0)==0){
                if(gpu_repeat_seen)throw std::runtime_error("RSS_GPU_REPEAT_DUPLICATE");
                gpu_repeat_seen=true;gpu_repeat=parse_index(arg.substr(13).c_str());
                if(gpu_repeat<1||gpu_repeat>120)throw std::runtime_error("RSS_GPU_REPEAT_DOMAIN");
                ++i;
            }else if(arg.rfind("--role=",0)==0){
                if(role_seen)
                    throw std::runtime_error("RSS_UV_NATIVE_DUPLICATE_ROLE_ARG");
                role_seen=true;
                role_filter=parse_index(arg.substr(7).c_str());
                ++i;
            }else if(arg.rfind("--unknown-mask=",0)==0){
                if(unknown_seen || arg.size()<=15u)
                    throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_MASK_ARG_FORMAT");
                unknown_seen=true;
                unknown_mask_path=argv[i]+15;
                ++i;
            }else if(!owner_path && i+1<argc &&
                     arg.rfind("--",0)!=0 &&
                     std::string(argv[i+1]).rfind("--",0)!=0){
                owner_path=argv[i];
                authority_path=argv[i+1];
                i+=2;
            }else{
                throw std::runtime_error("RSS_UV_NATIVE_OPTIONAL_ARG_FORMAT");
            }
        }
        const bool resident=presentation=="gpu-resident-source"||presentation=="gpu-resident-ink";
        const bool gpu=resident||presentation=="gpu-source"||presentation=="gpu-ink";
        if(gpu_repeat_seen&&!gpu)throw std::runtime_error("RSS_GPU_REPEAT_REQUIRES_GPU");
        if(presentation_seen && (source_view!=-1 || role_seen || owner_path))
            throw std::runtime_error("RSS_ILLUSTRATION_DISPLAY_NOT_RAW_WITNESS");
        const auto graphics=realsas::graphics_v1::parse(graphics_blob);
        if(archive_mode)validate_preview_graphics_v1(manifest,graphics);
        const auto texture_stored_bytes=texture_blob.size();
        const auto texture=archive_mode&&realsas::rss_uv_archive_v1::wrapped(texture_blob)
            ?realsas::rss_uv_v1::parse_texture_or_pages(realsas::rss_uv_archive_v1::DecodedView(texture_blob),presentation_seen)
            :realsas::rss_uv_v1::parse_texture_or_pages(texture_blob,presentation_seen);
        std::vector<std::uint8_t>().swap(texture_blob);
        // A paged package is an explicit display candidate. Do not let it
        // impersonate a registered source/native qualification witness.
        if(!texture.pages.empty() && !presentation_seen)
            throw std::runtime_error("RSS_UV_NATIVE_PAGED_DISPLAY_ONLY");
        if(archive_mode)validate_preview_texture_v1(manifest,texture);
        const auto poses=parse_poses(pose_blob,texture.pages.empty()?4096u:81920u);
        if(frame<0||frame>=static_cast<int>(poses.frame_count())||
           view<0||view>=8||source_view < -1||source_view>1)
            throw std::runtime_error("RSS_UV_NATIVE_ARGUMENT_RANGE");
        if(archive_mode)validate_preview_runtime_v1(manifest,graphics,texture,poses);
        if(presentation_seen){
            std::size_t compact_pages=0;
            if(texture.pages.empty())compact_pages=texture.has_compact_display()?1:0;
            else for(const auto& page:texture.pages)if(page.has_compact_display())++compact_pages;
            const auto decoded=manifest.find("texture_decoded_bytes");
            std::cout<<"RSS_TEXTURE_RESIDENCY_AUDIT"
                     <<" stored_bytes="<<texture_stored_bytes
                     <<" decoded_equivalent_bytes="<<(decoded==manifest.end()?std::to_string(texture_stored_bytes):decoded->second)
                     <<" cpu_resident_array_bytes="<<texture.resident_array_bytes()
                     <<" page_count="<<(texture.pages.empty()?1:texture.pages.size())
                     <<" compact_pages="<<compact_pages<<"\n";
            realsas::rss_illustration_v1::Policy policy;
            policy.exterior_ink_px=(presentation=="ink"||presentation=="gpu-ink"||
                presentation=="gpu-resident-ink")?1u:0u;
            if(gpu){
#ifdef RSS_ENABLE_GL_COMPUTE
                const auto init_start=realsas::rss_gpu_v1::Clock::now();
                realsas::rss_gpu_v1::Context context;
                realsas::rss_gpu_v1::Session session(texture,poses.faces);
                const auto init_end=realsas::rss_gpu_v1::Clock::now();
                realsas::rss_gpu_v1::Metrics metrics;
                realsas::rss_illustration_v1::DisplayImage display;
                std::vector<double> timings;
                std::size_t render_readback_bytes=0,export_readback_bytes=0;
                realsas::rss_gpu_v1::ResidentFrame live,previous;
                const auto& projected=poses.projected(frame,poses.view_count==1?0u:static_cast<std::size_t>(view));
                for(int i=0;i<gpu_repeat;++i){
                    if(resident){
                        previous=live;
                        live=session.dispatch_resident(graphics,projected,
                            poses.width,poses.height,static_cast<std::uint32_t>(view),policy,metrics);
                        session.validate_resident(live);
                        if(i>0){
                            // Same-sized dispatches reuse allocation, but old
                            // generation tokens may not authorize readback.
                            if(previous.rgba!=live.rgba||previous.unknown!=live.unknown)
                                throw std::runtime_error("RSS_GPU_RESIDENT_ALLOCATION_DRIFT");
                            bool expired=false;
                            try{session.validate_resident(previous);}
                            catch(const std::runtime_error&){expired=true;}
                            if(!expired)throw std::runtime_error("RSS_GPU_RESIDENT_STALE_FRAME");
                        }
                    }else{
                        display=session.render(graphics,projected,
                            poses.width,poses.height,static_cast<std::uint32_t>(view),policy,metrics);
                    }
                    timings.push_back(metrics.total_ms);
                    render_readback_bytes+=metrics.readback_bytes;
                }
                if(resident){
                    // CLI export still requires one image readback. This is
                    // intentionally outside the resident frame timing.
                    realsas::rss_gpu_v1::Metrics export_metrics;
                    display=session.readback(live,export_metrics);
                    export_readback_bytes=export_metrics.readback_bytes;
                }
                const double first_ms=timings.front();
                if(timings.size()>1)timings.erase(timings.begin());
                std::sort(timings.begin(),timings.end());
                write_file(output_path,display.rgba);
                if(unknown_mask_path)write_file(unknown_mask_path,display.unknown);
                std::cout<<"RSS_GPU_DISPLAY_CANDIDATE"
                         <<" init_ms="<<realsas::rss_gpu_v1::ms(init_start,init_end)
                         <<" first_frame_ms="<<first_ms
                         <<" measured_median_ms="<<timings[timings.size()/2]
                         <<" repeat="<<gpu_repeat
                         <<" last_bin_ms="<<metrics.bin_ms
                         <<" last_upload_ms="<<metrics.upload_ms
                         <<" last_dispatch_readback_ms="<<metrics.dispatch_readback_ms
                         <<" gpu_ink="<<(policy.exterior_ink_px?1:0)
                         <<" last_cpu_ink_ms="<<metrics.ink_ms
                         <<" resident="<<(resident?1:0)
                         <<" render_readback_bytes="<<render_readback_bytes
                         <<" export_readback_bytes="<<export_readback_bytes
                         <<" opaque_fast_path="<<(session.opaque_fast_path()?1:0)
                         <<" explicit_order="<<(session.explicit_order_enabled()?1:0)
                         <<" order_upload_bytes="<<metrics.order_upload_bytes
                         <<" order_resident_bytes="<<metrics.order_resident_bytes
                         <<" static_texel_bytes="<<metrics.static_texel_bytes
                         <<" dense_texel_bytes="<<metrics.dense_texel_bytes
                         <<" resident_texel_bytes="<<metrics.resident_texel_bytes
                         <<" pose_upload_bytes="<<metrics.pose_upload_bytes
                         <<" dynamic_bytes="<<metrics.dynamic_bytes
                         <<" tile_references="<<metrics.tile_references
                         <<" source_qualified=0 raw_pixel_witness=0"
                         <<" renderer="<<session.renderer<<"\n";
                return 0;
#else
                throw std::runtime_error("RSS_GPU_BACKEND_NOT_BUILT");
#endif
            }
            const auto display=realsas::rss_illustration_v1::render(
                graphics,texture,poses.faces,
                poses.projected(frame,poses.view_count==1?0u:static_cast<std::size_t>(view)),
                poses.width,poses.height,static_cast<std::uint32_t>(view),policy);
            write_file(output_path,display.rgba);
            if(unknown_mask_path)write_file(unknown_mask_path,display.unknown);
            std::cout<<"RSS_ILLUSTRATION_DISPLAY_CANDIDATE"
                     <<" policy="<<presentation<<" samples=4 source_qualified=0"
                     <<" raw_pixel_witness=0\n";
            return 0;
        }
        const auto output=realsas::rss_uv_v1::render(
            graphics,texture,poses.faces,
            poses.projected(frame,poses.view_count==1?0u:static_cast<std::size_t>(view)),
            poses.width,poses.height,static_cast<std::uint32_t>(view),
            source_view,role_filter
        );
        write_file(output_path,output.rgba);
        if(owner_path){
            write_file(owner_path,output.front_face);
            write_file(authority_path,output.color_authority);
        }
        if(unknown_mask_path){
            // RGBA zero at this pixel is unresolved color, NOT a measured
            // transparent background. The explicit sidecar preserves that.
            write_file(unknown_mask_path,output.unknown_occlusion);
        }
        std::uint64_t source_pixels=0,predicted_pixels=0,generated_pixels=0;
        for(const auto authority:output.color_authority){
            if(authority==1)++source_pixels;
            if(authority==2)++predicted_pixels;
            if(authority==3)++generated_pixels;
        }
        std::cout<<"RSS_UV_NATIVE_POSED_2D_RENDER_PASS"
                 <<" frame="<<frame<<" view="<<view
                 <<" source_layer="<<source_view
                 <<" presentation_role_filter="<<role_filter
                 <<" semantic_role_is_source_truth=0"
                 <<" rss_archive="<<(archive_mode?1:0)
                 <<" overlap_pixels="<<output.overlapping_pixels
                 <<" graphics_order_overrides="<<output.explicit_order_overrides
                 <<" source_candidate_pixels="<<source_pixels
                 <<" inferred_pixels="<<predicted_pixels
                 <<" generated_prior_pixels="<<generated_pixels
                 <<" unknown_pixels="<<output.uncolored_pixels
                 <<" unknown_occlusion_pixels="<<output.unknown_occlusion_pixels
                 <<"\n";
        return 0;
    }catch(const std::exception& exc){
        std::cerr<<"ERROR "<<exc.what()<<"\n";
        return 2;
    }
}

#endif
