#pragma once
// Explicit independent opacity pages, not the alpha lane of legacy beauty.
#include "rss_vnext_base_color_presentation_v1.hpp"
namespace realsas::rss_gpu_base_color_v1 {
namespace base=rss_base_color_presentation_v1;
namespace uv=rss_uv_v1;
namespace bc=rss_base_color_fragment_v1;
namespace shade=rss_base_color_shader_v1;
struct OpacityPage {
    std::string parent_uv_page_sha256;
    std::uint32_t first_global_face{};
    std::vector<std::uint16_t> alpha;
    std::vector<std::uint8_t> known;
};
struct Input {
    std::vector<base::BoundPage> colors;
    std::vector<OpacityPage> opacity;
};
inline void validate(const uv::Texture& texture,const Input& input){
    base::validate_pages(texture,input.colors);
    if(input.opacity.size()!=input.colors.size())throw std::runtime_error("RSS_GPU_BASE_OPACITY_PAGES");
    for(std::size_t i=0;i<input.colors.size();++i){
        const auto& c=input.colors[i];const auto& a=input.opacity[i];
        const auto n=std::size_t(c.page.width)*c.page.height;
        if(a.parent_uv_page_sha256!=c.parent_uv_page_sha256||a.first_global_face!=c.first_global_face||
           a.alpha.size()!=n||a.known.size()!=n)throw std::runtime_error("RSS_GPU_BASE_OPACITY_BINDING");
        for(std::size_t j=0;j<n;++j)
            if(a.known[j]>1||(!a.known[j]&&a.alpha[j])||
               (!c.page.support[j]&&(c.page.rgb[3*j]||c.page.rgb[3*j+1]||c.page.rgb[3*j+2])))
                throw std::runtime_error("RSS_GPU_BASE_TEXEL_DOMAIN");
    }
}
inline std::vector<std::uint32_t> pack_page(const base::BoundPage& c,const OpacityPage& a){
    // Must follow validate; opacity provenance authenticated by the caller.
    const auto n=c.page.support.size();std::vector<std::uint32_t> words(3*n);
    for(std::size_t i=0;i<n;++i){
        words[3*i]=std::uint32_t(c.page.rgb[3*i])|(std::uint32_t(c.page.rgb[3*i+1])<<16);
        words[3*i+1]=std::uint32_t(c.page.rgb[3*i+2])|(std::uint32_t(c.page.support[i])<<16);
        words[3*i+2]=std::uint32_t(a.alpha[i])|(std::uint32_t(a.known[i])<<16);
    }
    return words;
}
inline std::vector<std::array<float,4>> normals(const base::PoseNormals& pose,
    const std::vector<std::array<std::uint32_t,3>>& faces,std::size_t vertices,const shade::Policy& policy){
    // Validate the policy even if all surfaces happen to be hidden.
    shade::shade({0.,0.,0.},{0.,0.,1.},policy);
    if(pose.posed_xyz.size()!=vertices||(!pose.corner_normals.empty()&&pose.corner_normals.size()!=faces.size()))
        throw std::runtime_error("RSS_GPU_BASE_POSE_DOMAIN");
    for(const auto& p:pose.posed_xyz)for(auto x:p)if(!std::isfinite(x))
        throw std::runtime_error("RSS_GPU_BASE_POSE_NONFINITE");
    std::vector<std::array<float,4>> out;out.reserve(faces.size()*3);
    for(std::size_t i=0;i<faces.size();++i){
        const auto f=faces[i];for(auto j:f)if(j>=vertices)throw std::runtime_error("RSS_GPU_BASE_FACE_INDEX");
        const auto g=bc::face_normal(pose.posed_xyz[f[0]],pose.posed_xyz[f[1]],pose.posed_xyz[f[2]]);
        for(unsigned j=0;j<3;++j){
            const auto n=pose.corner_normals.empty()?g:pose.corner_normals[i][j];
            std::array<float,4> v{float(n[0]),float(n[1]),float(n[2]),0.f};
            for(auto x:v)if(!std::isfinite(x))throw std::runtime_error("RSS_GPU_BASE_NORMAL_DOMAIN");
            out.push_back(v);
        }
    }
    return out;
}
} // namespace realsas::rss_gpu_base_color_v1
