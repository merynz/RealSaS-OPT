// Browser reference session uses the identical native parser and compositor.
// Compile with emscripten, no filesystem access or OpenGL dependency.
// This is a local, read-only developer preview, NOT Studio edit authority.
#define RSS_PREVIEW_LIBRARY_ONLY
#include "rss_vnext_uv_presentation_player.cpp"
#include <memory>

namespace {
constexpr std::size_t kBrowserArchive=64u*1024u*1024u;
struct BrowserSession {
    State graphics;
    Texture texture;
    Poses poses;
    realsas::rss_illustration_v1::DisplayImage image;
};
std::unique_ptr<BrowserSession> browser;
std::string browser_error;

void check_browser_graphics_header(const std::vector<std::uint8_t>& bytes){
    if(bytes.size()<28||bytes.size()>8u*1024u*1024u)
        throw std::runtime_error("RSS_BROWSER_GRAPHICS_BUDGET");
    PoseReader r{bytes,8};
    const auto version=r.u32(),faces=r.u32(),fragments=r.u32(),views=r.u32(),attachments=r.u32();
    if(version!=1||!faces||faces>32768||!fragments||fragments>512||
       !views||views>8||attachments>32768)
        throw std::runtime_error("RSS_BROWSER_GRAPHICS_BUDGET");
}
template<class F> int browser_guard(F&& action){
    browser_error.clear();
    try{action();return 1;}
    catch(const std::exception& e){browser_error=e.what();return 0;}
    catch(...){browser_error="RSS_BROWSER_UNKNOWN_ERROR";return 0;}
}
}
extern "C" {
int rss_browser_open(const std::uint8_t* bytes,std::uint32_t size){
    browser.reset();
    return browser_guard([&]{
        if(!bytes||size<12||size>kBrowserArchive)
            throw std::runtime_error("RSS_BROWSER_ARCHIVE_BUDGET");
        std::map<std::string,std::string> manifest;
        auto entries=verified_preview_entries_v1(
            std::vector<std::uint8_t>(bytes,bytes+size),manifest);
        check_browser_graphics_header(entries.at("graphics.bin"));
        auto next=std::make_unique<BrowserSession>();
        next->graphics=realsas::graphics_v1::parse(entries.at("graphics.bin"));
        validate_preview_graphics_v1(manifest,next->graphics);
        next->texture=realsas::rss_uv_v1::parse_texture_or_pages(entries.at("texture.bin"));
        validate_preview_texture_v1(manifest,next->texture);
        next->poses=parse_poses(entries.at("pose.bin"),next->texture.pages.empty()?4096u:32768u);
        validate_preview_runtime_v1(manifest,next->graphics,next->texture,next->poses);
        if(next->poses.width>1024||next->poses.height>1024||
           next->graphics.face_fragment_index.size()!=next->poses.faces.size()||
           next->texture.faces!=next->poses.faces.size()||
           next->graphics.canonical_mesh_binding_hash!=next->texture.mesh_hash)
            throw std::runtime_error("RSS_BROWSER_POSE_OR_MESH_BUDGET");
        browser=std::move(next);
    });
}
int rss_browser_render(std::uint32_t frame,std::uint32_t view,std::uint32_t ink){
    if(browser)browser->image={};
    return browser_guard([&]{
        if(!browser||frame>=browser->poses.frames.size()||
           view>=browser->poses.view_count||ink>4)
            throw std::runtime_error("RSS_BROWSER_FRAME_DOMAIN");
        realsas::rss_illustration_v1::Policy policy;
        policy.exterior_ink_px=ink;
        const auto& p=browser->poses;
        browser->image=realsas::rss_illustration_v1::render(
            browser->graphics,browser->texture,p.faces,p.frames[frame][view],
            p.width,p.height,view,policy);
    });
}
void rss_browser_close(){browser.reset();browser_error.clear();}
const char* rss_browser_error(){return browser_error.c_str();}
std::uint32_t rss_browser_width(){return browser?browser->poses.width:0;}
std::uint32_t rss_browser_height(){return browser?browser->poses.height:0;}
std::uint32_t rss_browser_frames(){return browser?static_cast<std::uint32_t>(browser->poses.frames.size()):0;}
std::uint32_t rss_browser_views(){return browser?browser->poses.view_count:0;}
const std::uint8_t* rss_browser_rgba(){return browser&&!browser->image.rgba.empty()?browser->image.rgba.data():nullptr;}
const std::uint8_t* rss_browser_unknown(){return browser&&!browser->image.unknown.empty()?browser->image.unknown.data():nullptr;}
}
