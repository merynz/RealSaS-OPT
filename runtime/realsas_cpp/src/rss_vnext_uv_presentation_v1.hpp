#pragma once
// RSS.vNext: native, pose-conditioned 2D presentation over canonical 3D mesh.
//
// This reuses GraphicsV1's exact per-pixel partial-order/depth solver.
// Source FRONT/BACK pixels, inferred RGB and UNKNOWN are *separate* layers.
// Selecting FRONT/BACK is a caller hypothesis, not proof of a source camera.
// The texture is an existing typed CAS artifact re-encoded for native memory.
// No reconstruction, resynthesis, hardcoded humanoid or second mesh.
#include "graphics_v1.hpp"
#include "rss_vnext_texture_archive_codec_v1.hpp"
#include "rss_vnext_gpu_texel_storage_v1.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace realsas::rss_uv_v1 {
inline std::vector<std::uint8_t> read_range(const std::vector<std::uint8_t>& input,std::size_t pos,std::size_t n){
    return {input.begin()+static_cast<std::ptrdiff_t>(pos),input.begin()+static_cast<std::ptrdiff_t>(pos+n)};
}
inline std::vector<std::uint8_t> read_range(const rss_uv_archive_v1::DecodedView& input,std::size_t pos,std::size_t n){
    return input.copy(pos,n);
}
template<class Input> struct BasicReader {
    const Input& input;
    std::size_t pos{0};
    void require(std::size_t n) const {
        if(pos > input.size() || n > input.size()-pos)
            throw std::runtime_error("RSS_UV_NATIVE_TRUNCATED");
    }
    std::uint32_t u32() {
        require(4);
        std::uint32_t v=static_cast<std::uint32_t>(input[pos])
            |(static_cast<std::uint32_t>(input[pos+1])<<8)
            |(static_cast<std::uint32_t>(input[pos+2])<<16)
            |(static_cast<std::uint32_t>(input[pos+3])<<24);
        pos+=4;
        return v;
    }
    std::uint16_t u16() {
        require(2);
        const auto value=static_cast<std::uint16_t>(input[pos])
            |static_cast<std::uint16_t>(input[pos+1]<<8);
        pos+=2;
        return value;
    }
    float f32() {
        const auto bits=u32();
        float v{};
        static_assert(sizeof(float)==4, "IEEE float32 required");
        std::memcpy(&v,&bits,4);
        if(!std::isfinite(v))throw std::runtime_error("RSS_UV_NATIVE_NONFINITE_UV");
        return v;
    }
    std::string digest() {
        if(u32()!=64)throw std::runtime_error("RSS_UV_NATIVE_DIGEST_LENGTH");
        require(64);
        const auto data=read_range(input,pos,64);
        const std::string value(data.begin(),data.end());
        pos+=64;
        for(char c:value)if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))
            throw std::runtime_error("RSS_UV_NATIVE_DIGEST_HEX");
        return value;
    }
    std::vector<std::uint8_t> bytes(std::size_t n) {
        require(n);
        auto value=read_range(input,pos,n);
        pos+=n;
        return value;
    }
};
using Reader=BasicReader<std::vector<std::uint8_t>>;
struct Color {
    std::array<double,4> rgba{};
    std::uint8_t authority{0}; // 0=unknown, 1=original, 2=same H inferred, 3=Stage B generated only
};
struct Texture {
    std::uint32_t width{}, height{}, faces{};
    std::string mesh_hash,atlas_cas_sha256,original_source_binding_sha256;
    std::vector<std::array<std::array<float,2>,3>> face_uv;
    std::vector<std::uint8_t> source_rgba;  // [2,H,W,4]
    std::vector<std::uint8_t> source_mask;  // [2,H,W]
    std::vector<std::uint8_t> inferred_rgba; // [H,W,4]
    std::vector<std::uint8_t> inferred_mask; // [H,W]
    std::vector<std::uint8_t> conflict; // [H,W] (never merged silently)
    std::vector<std::uint16_t> inferred_log_uncertainty_half;
    std::vector<std::uint8_t> generated_rgba;      // [H,W,4], NEVER original RGB
    std::vector<std::uint8_t> generated_mask;      // [H,W], virtual-depth admissible
    std::vector<std::uint8_t> generated_confidence;// [H,W], generated alpha/angle score
    std::vector<std::uint8_t> generated_view;      // [H,W], six view IDs or 255 UNKNOWN
    // Version-2 optional *predicted* 2D presentation strata, one K-way
    // distribution per canonical indexed triangle. These are not original
    // source roles, contact, alpha or draw-order authority.
    std::uint32_t role_count{};
    std::string role_schema_digest;
    std::vector<float> face_role_probability;
    std::vector<std::uint8_t> face_role_candidate; // 255 = abstain
    // A page is storage only. The top-level face index remains canonical.
    std::vector<Texture> pages;
    std::vector<std::uint32_t> first_page_faces;
    // Internal display-only representation, populated only after complete
    // native page validation. Uncertainty and generated provenance stay
    // in their original arrays. The archive/witness format is unchanged.
    std::vector<std::uint32_t> compact_words;
    rss_gpu_texel_v1::Page compact_page{};
    bool compact_opaque=true;
    bool has_compact_display() const {return !compact_words.empty();}
    bool has_generated() const {
        return has_compact_display()? !generated_view.empty(): !generated_mask.empty();
    }
    rss_gpu_texel_v1::Record display_record(std::size_t p) const {
        if(has_compact_display())
            return rss_gpu_texel_v1::decode(compact_words,compact_page,width,
                static_cast<std::uint32_t>(p%width),static_cast<std::uint32_t>(p/width));
        return rss_gpu_texel_v1::record(*this,p);
    }
    std::size_t display_storage_bytes() const {
        return compact_words.capacity()*sizeof(std::uint32_t)+
            source_rgba.capacity()+source_mask.capacity()+inferred_rgba.capacity()+
            inferred_mask.capacity()+conflict.capacity()+generated_rgba.capacity()+
            generated_mask.capacity();
    }
    // Same array-capacity accounting for the admission gate and diagnostics.
    // Excludes allocator overhead, object headers, archive/pose buffers and
    // temporary decode/packing allocations: not process RSS.
    std::size_t local_resident_array_bytes() const {
        return display_storage_bytes()+
            inferred_log_uncertainty_half.capacity()*sizeof(std::uint16_t)+
            generated_confidence.capacity()+generated_view.capacity()+
            face_uv.capacity()*sizeof(face_uv[0])+
            face_role_probability.capacity()*sizeof(float)+
            face_role_candidate.capacity()+
            first_page_faces.capacity()*sizeof(std::uint32_t);
    }
    std::size_t resident_array_bytes() const {
        auto bytes=local_resident_array_bytes();
        for(const auto& p:pages)bytes+=p.resident_array_bytes();
        return bytes;
    }
};

// The dense parser already validated every unsupported color is zero and
// every support/conflict bit. Reusing the GPU tuple codec therefore retains
// the full logical color/mask data, not merely the selected composited color.
inline void compact_validated_display_page(Texture& t){
    if(t.has_compact_display()||!t.pages.empty())
        throw std::runtime_error("RSS_UV_CPU_COMPACT_PAGE_DOMAIN");
    const auto dense=t.source_rgba.size()+t.source_mask.size()+t.inferred_rgba.size()+
        t.inferred_mask.size()+t.conflict.size()+t.generated_rgba.size()+t.generated_mask.size();
    if(dense<=4)return;
    std::vector<std::uint32_t> packed;
    bool opaque=true;
    rss_gpu_texel_v1::Page storage;
    try{
        storage=rss_gpu_texel_v1::append(t,packed,dense-1,opaque);
    }catch(const std::runtime_error& e){
        if(std::string(e.what())=="RSS_GPU_TEXTURE_RESIDENCY_BUDGET")return;
        throw;
    }
    if(packed.size()*4>=dense)return;
    // Do not retain geometric vector growth slack as a memory saving.
    if(packed.capacity()*4>=dense){
        std::vector<std::uint32_t>(packed).swap(packed);
        if(packed.capacity()*4>=dense)return;
    }
    t.compact_words=std::move(packed);
    t.compact_page=storage;
    t.compact_opaque=opaque;
    for(auto* v:{&t.source_rgba,&t.source_mask,&t.inferred_rgba,&t.inferred_mask,
                 &t.conflict,&t.generated_rgba,&t.generated_mask})
        std::vector<std::uint8_t>().swap(*v);
}

// GPU uses exactly the already packed page when available. Descriptor
// offsets are page-relative, so relocating its base preserves every address.
inline rss_gpu_texel_v1::Page append_display_page(const Texture& t,
        std::vector<std::uint32_t>& out,std::size_t budget_bytes,bool& opaque){
    if(!t.has_compact_display())return rss_gpu_texel_v1::append(t,out,budget_bytes,opaque);
    const auto budget=budget_bytes/4;
    if(out.size()>budget||out.size()>rss_gpu_texel_v1::kOffsetMask||
       t.compact_words.size()>budget-out.size())
        throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
    auto page=t.compact_page;
    page.base=static_cast<std::uint32_t>(out.size());
    out.insert(out.end(),t.compact_words.begin(),t.compact_words.end());
    opaque=opaque&&t.compact_opaque;
    return page;
}

// One global shader address space, but no aggregate host texel staging.
// The plan borrows immutable validated Texture pages for its lifetime.
// Dense fallback pages are encoded once to size the allocation, then once
// on upload. Compact pages are borrowed directly on both passes.
struct GpuUploadPage {
    const Texture* texture{};
    std::size_t first_face{};
    rss_gpu_texel_v1::Page storage{};
    bool opaque=true;
};
struct GpuUploadPlan {
    std::vector<GpuUploadPage> pages;
    std::size_t resident_words{},dense_words{};
    bool opaque=true;
};
inline GpuUploadPlan plan_gpu_upload(const Texture& texture,std::size_t budget_bytes){
    GpuUploadPlan plan;
    const auto budget=budget_bytes/sizeof(std::uint32_t);
    std::size_t next_face=0;
    auto visit=[&](const Texture& t,std::size_t first){
        if(first!=next_face||!t.faces||first>texture.faces||t.faces>texture.faces-first||
           !t.pages.empty())
            throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_FACE_DOMAIN");
        if(plan.resident_words>budget||plan.resident_words>rss_gpu_texel_v1::kOffsetMask)
            throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
        const auto remaining=budget-plan.resident_words;
        GpuUploadPage entry{&t,first,{},true};
        if(t.has_compact_display()){
            entry.storage=t.compact_page;
            entry.opaque=t.compact_opaque;
            if(entry.storage.resident_words!=t.compact_words.size())
                throw std::runtime_error("RSS_GPU_UPLOAD_COMPACT_SIZE_DRIFT");
        }else{
            std::vector<std::uint32_t> scratch;
            entry.storage=rss_gpu_texel_v1::append(t,scratch,remaining*4,entry.opaque);
        }
        if(!entry.storage.resident_words||entry.storage.resident_words>remaining)
            throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
        entry.storage.base=static_cast<std::uint32_t>(plan.resident_words);
        plan.resident_words+=entry.storage.resident_words;
        plan.dense_words+=entry.storage.dense_words;
        plan.opaque=plan.opaque&&entry.opaque;
        plan.pages.push_back(entry);
        next_face+=t.faces;
    };
    if(texture.pages.empty())visit(texture,0);
    else{
        if(texture.first_page_faces.size()!=texture.pages.size())
            throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_FACE_DOMAIN");
        for(std::size_t i=0;i<texture.pages.size();++i)
            visit(texture.pages[i],texture.first_page_faces[i]);
    }
    if(next_face!=texture.faces||!plan.resident_words)
        throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_FACE_DOMAIN");
    return plan;
}
inline const std::vector<std::uint32_t>& gpu_upload_page_words(
        const GpuUploadPage& entry,std::vector<std::uint32_t>& scratch){
    std::vector<std::uint32_t>().swap(scratch);
    if(!entry.texture)throw std::runtime_error("RSS_GPU_UPLOAD_PAGE_DOMAIN");
    const auto& t=*entry.texture;
    if(t.has_compact_display())return t.compact_words;
    bool opaque=true;
    const auto storage=rss_gpu_texel_v1::append(t,scratch,entry.storage.resident_words*4,opaque);
    if(storage.mode!=entry.storage.mode||storage.dense_words!=entry.storage.dense_words||
       storage.resident_words!=entry.storage.resident_words||opaque!=entry.opaque||
       scratch.size()!=entry.storage.resident_words)
        throw std::runtime_error("RSS_GPU_UPLOAD_REPACK_DRIFT");
    return scratch;
}

inline Texture parse_texture(const std::vector<std::uint8_t>& blob) {
    static const char legacy[8]={'R','S','U','V','T','0','0','1'};
    static const char semantic[8]={'R','S','U','V','T','0','0','2'};
    static const char generated[8]={'R','S','U','V','T','0','0','3'};
    const bool semantic_roles=blob.size()>=28 &&
        std::memcmp(blob.data(),semantic,8)==0;
    const bool generated_donor=blob.size()>=28 &&
        std::memcmp(blob.data(),generated,8)==0;
    if(blob.size()<28||blob.size()>128u*1024u*1024u||
       (!semantic_roles && !generated_donor
        && std::memcmp(blob.data(),legacy,8)!=0))
        throw std::runtime_error("RSS_UV_NATIVE_MAGIC_OR_SIZE");
    Reader r{blob,8};
    if(r.u32()!=(generated_donor?3u:semantic_roles?2u:1u))
        throw std::runtime_error("RSS_UV_NATIVE_VERSION");
    Texture t;
    t.width=r.u32();t.height=r.u32();t.faces=r.u32();
    if(r.u32()!=3 || !t.width || !t.height ||
       t.width>2048 || t.height>2048 || !t.faces || t.faces>4096)
        throw std::runtime_error("RSS_UV_NATIVE_DOMAIN");
    t.mesh_hash=r.digest();
    t.atlas_cas_sha256=r.digest();
    t.original_source_binding_sha256=r.digest();
    const std::size_t pixels=static_cast<std::size_t>(t.width)*t.height;
    t.face_uv.resize(t.faces);
    for(auto& face:t.face_uv)for(auto& uv:face)for(auto& c:uv){
        c=r.f32();
        if(c<0.0f||c>1.0f)throw std::runtime_error("RSS_UV_NATIVE_UV_RANGE");
    }
    t.source_rgba=r.bytes(2*pixels*4);
    t.source_mask=r.bytes(2*pixels);
    t.inferred_rgba=r.bytes(pixels*4);
    t.inferred_mask=r.bytes(pixels);
    t.conflict=r.bytes(pixels);
    t.inferred_log_uncertainty_half.reserve(pixels);
    for(std::size_t i=0;i<pixels;++i) {
        const std::uint16_t v=r.u16();
        if((v&0x7c00u)==0x7c00u)
            throw std::runtime_error("RSS_UV_NATIVE_UNCERTAINTY_NONFINITE");
        t.inferred_log_uncertainty_half.push_back(v);
    }
    for(std::size_t i=0;i<2*pixels;++i) {
        const auto mask=t.source_mask[i];
        if(mask>1)throw std::runtime_error("RSS_UV_NATIVE_SOURCE_MASK_DOMAIN");
        if(mask==0)for(int channel=0;channel<4;++channel)
            if(t.source_rgba[i*4+channel]!=0)
                throw std::runtime_error("RSS_UV_NATIVE_UNOBSERVED_SOURCE_COLOR_FORGED");
    }
    for(std::size_t i=0;i<pixels;++i) {
        if(t.inferred_mask[i]>1||t.conflict[i]>1)
            throw std::runtime_error("RSS_UV_NATIVE_INFERRED_MASK_DOMAIN");
        // The compiler computed this mask from TWO separately preserved
        // original colors at the SAME fitted UV texel. It is a conflict
        // candidate, never source 3D material/visibility authority.
        // Recompute rather than trusting a caller-supplied "no conflict".
        const bool both=t.source_mask[i]&&t.source_mask[pixels+i];
        bool different=false;
        if(both)for(int channel=0;channel<4;++channel){
            different=different||
                t.source_rgba[4*i+channel]!=
                t.source_rgba[4*(pixels+i)+channel];
        }
        if(t.conflict[i]!=static_cast<std::uint8_t>(both&&different))
            throw std::runtime_error("RSS_UV_NATIVE_CONFLICT_MASK_DRIFT");
        if(t.inferred_mask[i]==0)for(int channel=0;channel<4;++channel)
            if(t.inferred_rgba[4*i+channel]!=0)
                throw std::runtime_error("RSS_UV_NATIVE_UNKNOWN_INFERRED_COLOR_FORGED");
    }
    if(semantic_roles||generated_donor) {
        t.role_count=r.u32();
        if(t.role_count>16 || (semantic_roles && t.role_count<2)
           || (generated_donor && t.role_count==1))
            throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_ROLE_COUNT");
        if(t.role_count>0) {
        t.role_schema_digest=r.digest();
        t.face_role_probability.resize(
            static_cast<std::size_t>(t.faces)*t.role_count
        );
        for(auto& probability:t.face_role_probability){
            probability=r.f32();
            if(!std::isfinite(probability)||probability<0.f||probability>1.f)
                throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_PROBABILITY");
        }
        t.face_role_candidate=r.bytes(t.faces);
        for(std::size_t f=0;f<t.faces;++f){
            double sum=0.,best=-1.,second=-1.;
            std::uint8_t winner=255u;
            for(std::uint32_t k=0;k<t.role_count;++k){
                const double prob=t.face_role_probability[f*t.role_count+k];
                sum+=prob;
                if(prob>best){second=best;best=prob;
                              winner=static_cast<std::uint8_t>(k);}
                else if(prob>second)second=prob;
            }
            const auto expected=(
                best>=.5 && best-second>=.1
            )?winner:255u;
            if(std::abs(sum-1.)>1e-6||
               t.face_role_candidate[f]!=expected)
                throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_CHOICE_DRIFT");
        }
        }
    }
    if(generated_donor) {
        t.generated_rgba=r.bytes(pixels*4);
        t.generated_mask=r.bytes(pixels);
        t.generated_confidence=r.bytes(pixels);
        t.generated_view=r.bytes(pixels);
        for(std::size_t i=0;i<pixels;++i) {
            if(t.generated_mask[i]>1)
                throw std::runtime_error("RSS_UV_NATIVE_GENERATED_MASK_DOMAIN");
            const bool unknown=!t.generated_mask[i];
            if(unknown) {
                if(t.generated_confidence[i]!=0 || t.generated_view[i]!=255)
                    throw std::runtime_error("RSS_UV_NATIVE_GENERATED_UNKNOWN_PROVENANCE");
                for(std::size_t c=0;c<4;++c)
                    if(t.generated_rgba[4*i+c]!=0)
                        throw std::runtime_error("RSS_UV_NATIVE_GENERATED_UNKNOWN_COLOR");
            } else if (
                t.generated_view[i]>5 || !t.generated_confidence[i]
                || t.source_mask[i] || t.source_mask[pixels+i]
            ) {
                throw std::runtime_error("RSS_UV_NATIVE_GENERATED_FALSE_SOURCE_OR_VIEW");
            }
        }
    }
    if(r.pos!=blob.size())
        throw std::runtime_error("RSS_UV_NATIVE_TRAILING");
    return t;
}

template<class Input> bool paged_magic(const Input& blob){
    if(blob.size()<8)return false;
    constexpr char magic[]="RSUVP001";
    for(std::size_t i=0;i<8;++i)if(blob[i]!=static_cast<std::uint8_t>(magic[i]))return false;
    return true;
}
// Decode/validate one child page at a time, then optionally compact the
// display arrays before admitting the next page. Raw single-page witness
// readers retain their historical dense representation.
template<class Input> Texture parse_paged_texture(const Input& blob,bool compact_display=false) {
    if(blob.size()>512u*1024u*1024u)
        throw std::runtime_error("RSS_UV_NATIVE_PAGED_RESOURCE_BUDGET");
    BasicReader<Input> r{blob,8};
    if(r.u32()!=1)throw std::runtime_error("RSS_UV_NATIVE_PAGED_VERSION");
    Texture result;
    result.faces=r.u32();
    const auto count=r.u32();
    if(result.faces<1||result.faces>65536||count<1||count>64||count>result.faces)
        throw std::runtime_error("RSS_UV_NATIVE_PAGED_CARDINALITY");
    result.mesh_hash=r.digest();
    result.atlas_cas_sha256=r.digest(); // global page-plan digest, not single atlas
    result.original_source_binding_sha256=r.digest();
    std::uint32_t next=0;
    bool generated=false;
    std::size_t resident_bytes=0;
    for(std::uint32_t i=0;i<count;++i){
        const auto first=r.u32(),size=r.u32();
        if(first!=next || size<28 || size>128u*1024u*1024u)
            throw std::runtime_error("RSS_UV_NATIVE_PAGED_RANGE");
        // Deliberately invoke only legacy single-page parser: no nesting.
        auto page=parse_texture(r.bytes(size));
        if(page.faces>result.faces-next || page.mesh_hash!=result.mesh_hash ||
           page.original_source_binding_sha256!=result.original_source_binding_sha256)
            throw std::runtime_error("RSS_UV_NATIVE_PAGED_PARENT");
        if(i==0){
            result.role_count=page.role_count;
            result.role_schema_digest=page.role_schema_digest;
            generated=!page.generated_mask.empty();
        }else if(page.role_count!=result.role_count ||
                 page.role_schema_digest!=result.role_schema_digest ||
                 generated!=(!page.generated_mask.empty()))
            throw std::runtime_error("RSS_UV_NATIVE_PAGED_SCHEMA_DRIFT");
        result.first_page_faces.push_back(first);
        result.face_role_candidate.insert(result.face_role_candidate.end(),
            page.face_role_candidate.begin(),page.face_role_candidate.end());
        result.face_role_probability.insert(result.face_role_probability.end(),
            page.face_role_probability.begin(),page.face_role_probability.end());
        next+=page.faces;
        if(compact_display){
            compact_validated_display_page(page);
            // Include dense provenance/uncertainty and page-local geometry
            // metadata, not just the compact RGBA/support words.
            const auto bytes=page.local_resident_array_bytes();
            const auto global_role_bytes=result.local_resident_array_bytes();
            constexpr std::size_t budget=128u*1024u*1024u;
            if(bytes>budget-resident_bytes||global_role_bytes>budget-resident_bytes-bytes)
                throw std::runtime_error("RSS_UV_CPU_TEXTURE_RESIDENCY_BUDGET");
            resident_bytes+=bytes;
        }
        result.pages.push_back(std::move(page));
    }
    if(next!=result.faces || r.pos!=blob.size())
        throw std::runtime_error("RSS_UV_NATIVE_PAGED_COVERAGE");
    return result;
}
inline Texture parse_texture_or_pages(const std::vector<std::uint8_t>& blob,bool compact_display=false){
    return paged_magic(blob)?parse_paged_texture(blob,compact_display):parse_texture(blob);
}
inline Texture parse_texture_or_pages(const rss_uv_archive_v1::DecodedView& blob,bool compact_display=false){
    return paged_magic(blob)?parse_paged_texture(blob,compact_display):parse_texture(blob.copy(0,blob.size()));
}

struct Projected {
    double x{},y{},z{};
};
struct PixelImage {
    std::uint32_t width{},height{};
    std::vector<std::uint8_t> rgba;
    std::vector<std::int32_t> front_face;
    std::vector<std::uint8_t> color_authority;
    // 1 where a geometrically covered but color-unknown front hit stopped
    // compositing. This is not source alpha or an assertion of opacity.
    // Consumers MUST NOT treat a zero RGBA value at such a pixel as observed
    // transparent background. The visible color remains unresolved.
    std::vector<std::uint8_t> unknown_occlusion;
    std::uint64_t overlapping_pixels{},explicit_order_overrides{},uncolored_pixels{},
                  unknown_occlusion_pixels{};
};

inline double orient(const Projected& a,const Projected& b,double x,double y){
    return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);
}
inline bool top_left(const Projected& a,const Projected& b){
    return b.y-a.y<0.0||(b.y==a.y&&b.x-a.x>0.0);
}
inline bool accept_edge(double v,bool inclusive){
    return v>1e-12||(std::abs(v)<=1e-12&&inclusive);
}

// Sample a given source view ONLY when caller explicitly selects its binding.
// Source color can claim original-pixel provenance only when EVERY bilinear
// tap contributing nonzero weight has an original-source sample in this chart.
// Renormalizing a single observed tap into unknown neighbors would fabricate
// "observed" colors. Unknown coverage falls back to clearly INFERRED H(x).
// Bilinear taps must stay inside the CURRENT FACE'S UV TRIANGLE, not merely
// the axis-aligned UV bounding rectangle (which includes adjacent face charts).
// A disagreement between the TWO original layers remains preserved in
// tex.conflict; selecting one view never establishes 3D surface ownership.
inline Color sample_texture(const Texture& tex,std::uint32_t face,
                            const std::array<double,3>& bary,
                            int original_view_hint,bool resolve_virtual_source=false){
    if(face>=tex.faces || original_view_hint < -1 || original_view_hint>1)
        throw std::runtime_error("RSS_UV_NATIVE_SAMPLING_DOMAIN");
    if(!tex.pages.empty()){
        const auto it=std::upper_bound(tex.first_page_faces.begin(),
                                      tex.first_page_faces.end(),face);
        if(it==tex.first_page_faces.begin())
            throw std::runtime_error("RSS_UV_NATIVE_PAGED_FACE_ADDRESS");
        const auto page=static_cast<std::size_t>(it-tex.first_page_faces.begin()-1);
        return sample_texture(tex.pages[page],face-tex.first_page_faces[page],
                              bary,original_view_hint,resolve_virtual_source);
    }
    const auto& uv=tex.face_uv[face];
    const double u=bary[0]*uv[0][0]+bary[1]*uv[1][0]+bary[2]*uv[2][0];
    const double v=bary[0]*uv[0][1]+bary[1]*uv[1][1]+bary[2]*uv[2][1];
    const double gx=u*tex.width-.5,gy=v*tex.height-.5;
    const auto x0=static_cast<int>(std::floor(gx)),y0=static_cast<int>(std::floor(gy));
    const double fx=gx-x0,fy=gy-y0;
    const auto uv_orient=[](const auto& a,const auto& b,double x,double y){
        return (static_cast<double>(b[0])-a[0])*(y-a[1])-
               (static_cast<double>(b[1])-a[1])*(x-a[0]);
    };
    const double uv_area=uv_orient(uv[0],uv[1],uv[2][0],uv[2][1]);
    if(!std::isfinite(uv_area)||std::abs(uv_area)<=1e-15)
        return Color{}; // Degenerate UV chart cannot claim sampled appearance.
    const auto inside_current_chart=[&](double x,double y){
        const double u0=uv_orient(uv[1],uv[2],x,y)/uv_area;
        const double u1=uv_orient(uv[2],uv[0],x,y)/uv_area;
        const double u2=uv_orient(uv[0],uv[1],x,y)/uv_area;
        // Texel center lies on (or within) THIS triangle. The tolerance is
        // relative to barycentric coordinates, not atlas-size pixels.
        return u0>=-1e-7 && u1>=-1e-7 && u2>=-1e-7 &&
               u0<=1.+1e-7 && u1<=1.+1e-7 && u2<=1.+1e-7;
    };
    const std::array<std::array<int,2>,4> taps{{
        {x0,y0},{x0+1,y0},{x0,y0+1},{x0+1,y0+1}
    }};
    const std::array<double,4> weights={
        (1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy
    };
    const auto try_layer=[&](int view)->Color{
        Color out;
        double sum=0;
        for(std::size_t i=0;i<4;++i) {
            const int x=taps[i][0],y=taps[i][1];
            if(weights[i]<=1e-12)continue;
            if(x<0||y<0||x>=static_cast<int>(tex.width)||y>=static_cast<int>(tex.height)){
                if(view>=0)return Color{}; // source support incomplete
                continue;
            }
            const double tu=(x+.5)/tex.width,tv=(y+.5)/tex.height;
            if(!inside_current_chart(tu,tv)){
                // Any nonzero-weight source tap from OUTSIDE the current
                // chart forbids "observed-source" color authority. Inferred
                // texture can discard unsupported taps, never read a
                // neighbor's inferred color and silently normalize it in.
                if(view>=0)return Color{};
                continue;
            }
            const auto p=static_cast<std::size_t>(y)*tex.width+x;
            const auto idx=(view<0?p:static_cast<std::size_t>(view)*tex.width*tex.height+p);
            if(tex.has_compact_display()){
                const auto record=tex.display_record(p);
                const auto lane=static_cast<unsigned>(view<0?2:view);
                if(!(record[4]&(1u<<lane))){
                    if(view>=0)return Color{};
                    continue;
                }
                for(unsigned ch=0;ch<4;++ch)
                    out.rgba[ch]+=weights[i]*((record[lane]>>(8u*ch))&255u)/255.;
            }else{
                const auto& mask=(view<0?tex.inferred_mask:tex.source_mask);
                if(!mask[idx]){
                    if(view>=0)return Color{}; // UNKNOWN != observed source
                    continue;
                }
                const auto& colors=(view<0?tex.inferred_rgba:tex.source_rgba);
                for(int ch=0;ch<4;++ch)
                    out.rgba[ch]+=weights[i]*colors[4*idx+ch]/255.;
            }
            sum+=weights[i];
        }
        if(sum<=1e-12)return Color{};
        for(auto& c:out.rgba)c/=sum;
        out.authority=static_cast<std::uint8_t>(view<0?2:1);
        return out;
    };
    if(original_view_hint>=0) {
        const auto original=try_layer(original_view_hint);
        if(original.authority)return original;
    }
    // A virtual camera can reuse surface-addressed original color candidates
    // without impersonating either registered source view. Reject any conflict
    // in the footprint; never average competing original observations.
    // This path is display-only, not an independently qualified pixel witness.
    if(original_view_hint==-1 && resolve_virtual_source) {
        bool conflict=false;
        for(std::size_t i=0;i<4;++i){
            const int x=taps[i][0],y=taps[i][1];
            if(weights[i]<=1e-12 || x<0 || y<0 ||
               x>=static_cast<int>(tex.width) || y>=static_cast<int>(tex.height))
                continue;
            if(!inside_current_chart((x+.5)/tex.width,(y+.5)/tex.height))continue;
            const auto p=static_cast<std::size_t>(y)*tex.width+x;
            if(tex.has_compact_display()?(tex.display_record(p)[4]&16u):tex.conflict[p])conflict=true;
        }
        if(!conflict){
            const auto front=try_layer(0),back=try_layer(1);
            if(front.authority && back.authority){
                if(front.rgba==back.rgba)return front;
            }else if(front.authority)return front;
            else if(back.authority)return back;
        }
    }
    // Generated view pixels have a THIRD, distinct provenance. They may
    // complete unknown original texels, never override a source observation.
    // Inference may renormalize partial candidate support inside this face,
    // unlike exact original sample qualification.
    if(tex.has_generated()) {
        Color generated;
        double mass=0.;
        for(std::size_t i=0;i<4;++i){
            if(weights[i]<=1.e-12)continue;
            const int x=taps[i][0],y=taps[i][1];
            if(x<0||y<0||x>=static_cast<int>(tex.width)||
               y>=static_cast<int>(tex.height))continue;
            const double tu=(x+.5)/tex.width,tv=(y+.5)/tex.height;
            if(!inside_current_chart(tu,tv))continue;
            const auto p=static_cast<std::size_t>(y)*tex.width+x;
            if(tex.has_compact_display()){
                const auto record=tex.display_record(p);
                if(!(record[4]&8u))continue;
                for(unsigned ch=0;ch<4;++ch)
                    generated.rgba[ch]+=weights[i]*((record[3]>>(8u*ch))&255u)/255.;
            }else{
                if(!tex.generated_mask[p])continue;
                for(int ch=0;ch<4;++ch)
                    generated.rgba[ch]+=weights[i]*tex.generated_rgba[4*p+ch]/255.;
            }
            mass+=weights[i];
        }
        if(mass>1.e-12) {
            for(auto& channel:generated.rgba)channel/=mass;
            generated.authority=3; // generated-only, never source color
            return generated;
        }
    }
    return try_layer(-1);
}

// Presentation owns draw order, not UV texture. Its active cameras are
// ORTHOGRAPHIC (project_points_xyz_v3): screen-space barycentrics and depth
// MUST be affine, never perspective-correct 1/z. The latter moves UV colors
// across the mesh when joints change camera depth and breaks source pixel
// correspondence. Different poses can change physical first-hit ordering.
template<class SampleColor,class EncodeRGB>
inline PixelImage render_with_color_policy_v1(const graphics_v1::State& graphics,const Texture& texture,
                         const std::vector<std::array<std::uint32_t,3>>& faces,
                         const std::vector<Projected>& posed_vertices,
                         std::uint32_t width,std::uint32_t height,
                         std::uint32_t view,int presentation_role_filter,
                         SampleColor sample_color,EncodeRGB encode_rgb){
    if(
        texture.mesh_hash!=graphics.canonical_mesh_binding_hash
        ||texture.faces!=faces.size()
        ||graphics.face_fragment_index.size()!=faces.size()
        ||view>=graphics.views.size()
        ||width<1||height<1||width>2048||height>2048
        ||posed_vertices.empty()||posed_vertices.size()>65536
    )throw std::runtime_error("RSS_UV_NATIVE_GRAPHICS_MESH_POSE_DOMAIN");
    if(presentation_role_filter < -1
       || (presentation_role_filter >= 0
           && (texture.role_count==0 ||
               presentation_role_filter>=static_cast<int>(texture.role_count) ||
               texture.face_role_candidate.size()!=faces.size())))
        throw std::runtime_error("RSS_UV_NATIVE_SEMANTIC_ROLE_FILTER_DOMAIN");
    struct Layer {std::uint32_t face{};double z{};Color color;};
    const std::size_t pixels=static_cast<std::size_t>(width)*height;
    std::vector<std::vector<Layer>> layers(pixels);
    for(std::uint32_t f=0;f<faces.size();++f){
        // IMPORTANT: Include EVERY physical occluder in the first-hit
        // calculation even when exporting an individual Semantic stratum.
        // Hiding unselected triangles before depth would expose an arm,
        // weapon or rear surface that the complete puppet actually occludes.
        // The filter limits the *visible contribution*, not visibility.
        if(!graphics_v1::face_visible(graphics,view,f))continue;
        const auto ids=faces[f];
        if(ids[0]>=posed_vertices.size()||ids[1]>=posed_vertices.size()||
           ids[2]>=posed_vertices.size())
            throw std::runtime_error("RSS_UV_NATIVE_FACE_INDEX_INVALID");
        const auto a=posed_vertices[ids[0]],b=posed_vertices[ids[1]],c=posed_vertices[ids[2]];
        for(const auto& point:{a,b,c}){
            if(!std::isfinite(point.x)||!std::isfinite(point.y)||!std::isfinite(point.z)||
               !(point.z>0))
                throw std::runtime_error("RSS_UV_NATIVE_POSED_VERTEX_INVALID");
        }
        const double area=orient(a,b,c.x,c.y);
        if(std::abs(area)<=1e-12)continue;
        const int x0=std::max(0,static_cast<int>(std::floor(std::min({a.x,b.x,c.x})-.5)));
        const int x1=std::min(static_cast<int>(width)-1,static_cast<int>(std::ceil(std::max({a.x,b.x,c.x})-.5)));
        const int y0=std::max(0,static_cast<int>(std::floor(std::min({a.y,b.y,c.y})-.5)));
        const int y1=std::min(static_cast<int>(height)-1,static_cast<int>(std::ceil(std::max({a.y,b.y,c.y})-.5)));
        if(x1<x0||y1<y0)continue;
        const double sign=area>0?1.:-1.;
        const std::array<bool,3> inclusive=area>0
            ?std::array<bool,3>{top_left(b,c),top_left(c,a),top_left(a,b)}
            :std::array<bool,3>{top_left(c,b),top_left(a,c),top_left(b,a)};
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
            const double e0=orient(b,c,x+.5,y+.5);
            const double e1=orient(c,a,x+.5,y+.5);
            const double e2=orient(a,b,x+.5,y+.5);
            if(!accept_edge(sign*e0,inclusive[0])||
               !accept_edge(sign*e1,inclusive[1])||
               !accept_edge(sign*e2,inclusive[2]))continue;
            // Orthographic screen barycentric coordinates are already
            // linear in canonical geometry; no inverse-depth correction.
            const double w0=e0/area,w1=e1/area,w2=e2/area;
            const std::array<double,3> bary={w0,w1,w2};
            const double depth=w0*a.z+w1*b.z+w2*c.z;
            if(!(depth>0.)||!std::isfinite(depth))
                throw std::runtime_error("RSS_UV_NATIVE_ORTHOGRAPHIC_DEPTH_DOMAIN");
            const auto color=sample_color(f,bary);
            // Missing RGB != alpha=0. Retain the triangle as an unresolved
            // occluder; a known transparent texel still contributes no hit.
            if(color.authority!=0 && color.rgba[3]<=1e-12)continue;
            const auto p=static_cast<std::size_t>(y)*width+x;
            if(layers[p].size()>=32)
                throw std::runtime_error("RSS_UV_NATIVE_LAYER_OVERFLOW");
            layers[p].push_back({f,depth,color});
        }
    }
    PixelImage output;
    output.width=width;output.height=height;
    output.rgba.resize(pixels*4,0);
    output.front_face.resize(pixels,-1);
    output.color_authority.resize(pixels,0);
    output.unknown_occlusion.resize(pixels,0);
    const auto q8=[](double x)->std::uint8_t{
        return static_cast<std::uint8_t>(std::floor(std::max(0.,std::min(1.,x))*255.+.5));
    };
    for(std::size_t pixel=0;pixel<pixels;++pixel){
        const auto& hits=layers[pixel];
        if(hits.empty()){++output.uncolored_pixels;continue;}
        // The common single-hit pixel has no ordering problem. Bypass
        // per-pixel graph allocations without changing the raw pixel ABI.
        if(hits.size()==1){
            const auto& layer=hits.front();
            if(layer.color.authority==0){
                output.unknown_occlusion[pixel]=1u;
                ++output.unknown_occlusion_pixels;
                ++output.uncolored_pixels;
                continue;
            }
            const bool selected=presentation_role_filter<0 ||
                texture.face_role_candidate[layer.face]==presentation_role_filter;
            const auto& rgba=layer.color.rgba;
            if(selected && rgba[3]>1e-12){
                for(unsigned ch=0;ch<3;++ch)
                    output.rgba[4*pixel+ch]=encode_rgb((rgba[ch]*rgba[3])/rgba[3]);
                output.rgba[4*pixel+3]=q8(rgba[3]);
                output.front_face[pixel]=static_cast<std::int32_t>(layer.face);
                output.color_authority[pixel]=layer.color.authority;
            }
            continue;
        }
        ++output.overlapping_pixels;
        std::vector<std::uint32_t> face_ids;
        std::vector<double> depths;
        for(const auto& layer:hits){face_ids.push_back(layer.face);depths.push_back(layer.z);}
        const auto order=graphics_v1::order_pixel_layers(graphics,view,face_ids,depths,1e-9);
        auto physical=order;
        std::stable_sort(physical.begin(),physical.end(),[&](auto i,auto j){
            if(depths[i]<depths[j]-1e-9)return true;
            if(depths[j]<depths[i]-1e-9)return false;
            return face_ids[i]<face_ids[j];
        });
        if(order!=physical)++output.explicit_order_overrides;
        std::array<double,4> accum{};
        double physical_transmittance=1.;
        // The full physical layer stack determines the transmittance seen
        // by each candidate role, regardless of which role is exported.
        // For semitransparent front surfaces a rear role can contribute
        // only its *already attenuated* visible part.
        for(auto idx:order){
            const auto& layer=hits[idx];
            if(layer.color.authority==0){
                // UNKNOWN source/H(x) RGB is not a transparent hole. Stop
                // before a known-colored rear face can bleed through. Do not
                // invent RGB or claim an alpha value for the unknown surface.
                output.unknown_occlusion[pixel]=1u;
                ++output.unknown_occlusion_pixels;
                physical_transmittance=0.;
                break;
            }
            const auto& rgba=layer.color.rgba;
            const double contribution=physical_transmittance*rgba[3];
            const bool selected=(
                presentation_role_filter<0 ||
                texture.face_role_candidate[layer.face]==presentation_role_filter
            );
            if(selected && contribution>1e-12){
                for(int ch=0;ch<3;++ch)
                    accum[ch]+=contribution*rgba[ch];
                accum[3]+=contribution;
                if(output.front_face[pixel]<0){
                    output.front_face[pixel]=static_cast<std::int32_t>(layer.face);
                    output.color_authority[pixel]=layer.color.authority;
                }
            }
            physical_transmittance*=1.-rgba[3];
            if(physical_transmittance<=1e-12)break;
        }
        if(accum[3]<=1e-12 && output.unknown_occlusion[pixel])
            ++output.uncolored_pixels;
        if(accum[3]>1e-12)
            for(int ch=0;ch<3;++ch)
                output.rgba[4*pixel+ch]=encode_rgb(accum[ch]/accum[3]);
        output.rgba[4*pixel+3]=q8(accum[3]);
    }
    return output;
}
// Original API and legacy quantization remain unchanged. The opt-in base-color
// path supplies separate linear fragments and encodes only after composition.
inline PixelImage render(const graphics_v1::State& graphics,const Texture& texture,
                         const std::vector<std::array<std::uint32_t,3>>& faces,
                         const std::vector<Projected>& posed_vertices,
                         std::uint32_t width,std::uint32_t height,
                         std::uint32_t view,int original_view_hint,
                         int presentation_role_filter=-1,bool resolve_virtual_source=false){
    const auto sample=[&](std::uint32_t f,const std::array<double,3>& bary){
        return sample_texture(texture,f,bary,original_view_hint,resolve_virtual_source);
    };
    const auto q8=[](double x)->std::uint8_t{
        return static_cast<std::uint8_t>(std::floor(std::max(0.,std::min(1.,x))*255.+.5));
    };
    return render_with_color_policy_v1(graphics,texture,faces,posed_vertices,width,height,view,
        presentation_role_filter,sample,q8);
}
} // namespace realsas::rss_uv_v1
