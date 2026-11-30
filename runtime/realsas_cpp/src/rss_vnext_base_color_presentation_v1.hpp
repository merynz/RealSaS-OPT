#pragma once
// Optional CPU reference integration; not loaded by the legacy player.
// The caller must authenticate sidecar bytes, checkpoint and pose provenance.
#include "rss_vnext_uv_presentation_v1.hpp"
#include "rss_vnext_base_color_native_transport_v1.hpp"

namespace realsas::rss_base_color_presentation_v1 {
namespace uv = rss_uv_v1;
namespace bc = rss_base_color_fragment_v1;
namespace shader = rss_base_color_shader_v1;
struct BoundPage {
    std::string parent_uv_page_sha256;
    std::uint32_t first_global_face{};
    bc::Page page;
};
// The caller verifies the native blob SHA256 against its authenticated receipt
// before this adapter. The native decoder then checks all four identity fields.
inline BoundPage decode_bound_page(const uv::Texture& parent_page,
    std::uint32_t first,const std::string& scene,const std::string& checkpoint,
    const std::vector<std::uint8_t>& authenticated_bytes){
    if(!parent_page.pages.empty())throw std::runtime_error("BASE_COLOR_PRESENTATION_LEAF_REQUIRED");
    const rss_base_color_native_v1::Identity id{parent_page.mesh_hash,
        parent_page.atlas_cas_sha256,scene,checkpoint,first,parent_page.faces,
        parent_page.width,parent_page.height};
    return {id.parent,first,rss_base_color_native_v1::decode(authenticated_bytes,id,parent_page.face_uv)};
}
struct PoseNormals {
    // Posed XYZ and projected vertices must come from the same pose/camera.
    std::vector<bc::Vec3> posed_xyz;
    // Explicit per-corner normals preserve hard edges; no implicit welding.
    // Empty selects geometric face normals, including in Smooth light mode.
    std::vector<std::array<bc::Vec3,3>> corner_normals;
};

inline void validate_pages(const uv::Texture& parent,const std::vector<BoundPage>& pages){
    const bool paged=!parent.pages.empty();
    const auto count=paged?parent.pages.size():std::size_t(1);
    if(pages.size()!=count || (paged&&parent.first_page_faces.size()!=count))
        throw std::runtime_error("BASE_COLOR_PRESENTATION_PAGE_COUNT");
    std::size_t next=0;
    for(std::size_t i=0;i<count;++i){
        const auto& t=paged?parent.pages[i]:parent;const auto& p=pages[i];
        if(p.first_global_face!=next || (paged&&parent.first_page_faces[i]!=next) ||
           p.parent_uv_page_sha256!=t.atlas_cas_sha256 || p.parent_uv_page_sha256.size()!=64 ||
           t.mesh_hash!=parent.mesh_hash || p.page.width!=t.width || p.page.height!=t.height ||
           p.page.face_uv!=t.face_uv || p.page.face_uv.size()!=t.faces ||
           !t.width || !t.height || t.width>2048 || t.height>2048 ||
           p.page.support.size()!=std::size_t(t.width)*t.height ||
           p.page.rgb.size()!=3*p.page.support.size())
            throw std::runtime_error("BASE_COLOR_PRESENTATION_PARENT_DRIFT");
        for(auto m:p.page.support)if(m>1)throw std::runtime_error("BASE_COLOR_PRESENTATION_SUPPORT");
        next+=t.faces;
    }
    if(next!=parent.faces)throw std::runtime_error("BASE_COLOR_PRESENTATION_FACE_COUNT");
}

// OpacitySampler(f,bary) must return independent material opacity authority.
// In particular do not sample old beauty alpha or derive alpha from RGB support.
template<class OpacitySampler>
inline uv::PixelImage render(const graphics_v1::State& graphics,const uv::Texture& texture,
    const std::vector<BoundPage>& pages,
    const std::vector<std::array<std::uint32_t,3>>& faces,
    const std::vector<uv::Projected>& projected,const PoseNormals& pose,
    std::uint32_t width,std::uint32_t height,std::uint32_t view,
    const shader::Policy& policy,OpacitySampler opacity,int role_filter=-1){
    validate_pages(texture,pages);
    if(pose.posed_xyz.size()!=projected.size() ||
       (!pose.corner_normals.empty()&&pose.corner_normals.size()!=faces.size()))
        throw std::runtime_error("BASE_COLOR_PRESENTATION_POSE_DOMAIN");
    for(const auto& p:pose.posed_xyz)for(auto x:p)if(!std::isfinite(x))
        throw std::runtime_error("BASE_COLOR_PRESENTATION_POSE_NONFINITE");
    std::vector<bc::Vec3> geometric;geometric.reserve(faces.size());
    for(auto ids:faces){
        for(auto i:ids)if(i>=pose.posed_xyz.size())throw std::runtime_error("BASE_COLOR_PRESENTATION_FACE_INDEX");
        geometric.push_back(bc::face_normal(pose.posed_xyz[ids[0]],pose.posed_xyz[ids[1]],pose.posed_xyz[ids[2]]));
    }
    const auto sample=[&](std::uint32_t f,const bc::Vec3& bary)->uv::Color{
        const auto it=std::upper_bound(pages.begin(),pages.end(),f,
            [](std::uint32_t face,const BoundPage& page){return face<page.first_global_face;});
        if(it==pages.begin())throw std::runtime_error("BASE_COLOR_PRESENTATION_FACE_PAGE");
        const auto& p=*(it-1);
        const auto base=bc::sample(p.page,f-p.first_global_face,bary);
        const auto n=pose.corner_normals.empty()?geometric[f]:bc::corner_normal(pose.corner_normals[f],bary);
        const auto shaded=bc::fragment(base,opacity(f,bary),n,policy);
        return uv::Color{shaded.rgba,shaded.authority};
    };
    const auto encode=[](double x){return shader::linear_to_srgb8(std::clamp(x,0.,1.));};
    return uv::render_with_color_policy_v1(graphics,texture,faces,projected,width,height,view,role_filter,sample,encode);
}
} // namespace realsas::rss_base_color_presentation_v1
