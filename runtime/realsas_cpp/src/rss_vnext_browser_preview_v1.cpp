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
    std::vector<std::uint32_t> gpu_faces,gpu_texels,gpu_ranges,gpu_indices;
    std::vector<float> gpu_positions;
    bool gpu_opaque=true;
    std::vector<std::vector<Projected>> live_pose;
    std::uint32_t live_frame=0xffffffffu;
    const std::vector<Projected>& projected(std::uint32_t frame,std::uint32_t view)const{
        return live_frame==frame&&!live_pose.empty()?live_pose.at(view):poses.frames.at(frame).at(view);
    }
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
            browser->graphics,browser->texture,p.faces,browser->projected(frame,view),
            p.width,p.height,view,policy);
    });
}
// Browser GPU transport: same 80-byte face record and 5 words per texel
// as the GL display candidate. Only validated virtual, physical-depth
// archive views can reach this route.
int rss_browser_gpu_prepare(){
    return browser_guard([&]{
        if(!browser)throw std::runtime_error("RSS_BROWSER_GPU_NO_SESSION");
        auto& b=*browser;
        b.gpu_faces.clear();b.gpu_texels.clear();b.gpu_opaque=true;
        b.gpu_faces.resize(b.poses.faces.size()*20);
        auto bits=[](float f){std::uint32_t v;std::memcpy(&v,&f,4);return v;};
        auto pack=[](const std::vector<std::uint8_t>& a,std::size_t p){
            return std::uint32_t(a[4*p])|(std::uint32_t(a[4*p+1])<<8)|
                (std::uint32_t(a[4*p+2])<<16)|(std::uint32_t(a[4*p+3])<<24);};
        auto append=[&](const Texture& t,std::size_t first){
            const std::size_t pixels=std::size_t(t.width)*t.height;
            if(b.gpu_texels.size()+5*pixels>128u*1024u*1024u/4u)
                throw std::runtime_error("RSS_BROWSER_GPU_TEXTURE_BUDGET");
            const auto base=static_cast<std::uint32_t>(b.gpu_texels.size());
            b.gpu_texels.resize(base+5*pixels);
            for(std::size_t p=0;p<pixels;++p){
                auto* q=&b.gpu_texels[base+5*p];
                const bool gen=!t.generated_mask.empty();
                q[0]=pack(t.source_rgba,p);q[1]=pack(t.source_rgba,pixels+p);
                q[2]=pack(t.inferred_rgba,p);q[3]=gen?pack(t.generated_rgba,p):0u;
                q[4]=t.source_mask[p]|(t.source_mask[pixels+p]<<1)|
                    (t.inferred_mask[p]<<2)|(gen?(t.generated_mask[p]<<3):0u)|(t.conflict[p]<<4);
                for(unsigned l=0;l<4;++l)if((q[4]&(1u<<l))&&(q[l]>>24)!=255u)b.gpu_opaque=false;
            }
            for(std::size_t f=0;f<t.faces;++f){
                auto* q=&b.gpu_faces[20*(first+f)];
                q[0]=base;q[1]=t.width;q[2]=t.height;
                for(unsigned k=0;k<3;++k){
                    q[4+k]=b.poses.faces[first+f][k];
                    q[8+4*k]=bits(t.face_uv[f][k][0]);
                    q[9+4*k]=bits(t.face_uv[f][k][1]);
                }
            }
        };
        if(b.texture.pages.empty())append(b.texture,0);
        else for(std::size_t i=0;i<b.texture.pages.size();++i)
            append(b.texture.pages[i],b.texture.first_page_faces[i]);
    });
}
int rss_browser_gpu_pose(std::uint32_t frame,std::uint32_t view){
    return browser_guard([&]{
        if(!browser||browser->gpu_faces.empty()||frame>=browser->poses.frames.size()||
           view>=browser->poses.view_count)throw std::runtime_error("RSS_BROWSER_GPU_POSE_DOMAIN");
        auto& b=*browser;const auto& p=b.projected(frame,view);
        const auto w=b.poses.width,h=b.poses.height,tx=(w+7)/8,ty=(h+7)/8;
        b.gpu_positions.resize(p.size()*4);
        for(std::size_t i=0;i<p.size();++i){
            if(std::abs(p[i].x)>1e6||std::abs(p[i].y)>1e6||p[i].z>1e6||
                !(static_cast<float>(p[i].z)>0.f))throw std::runtime_error("RSS_BROWSER_GPU_POSE_RANGE");
            b.gpu_positions[4*i]=float(p[i].x);b.gpu_positions[4*i+1]=float(p[i].y);
            b.gpu_positions[4*i+2]=float(p[i].z);b.gpu_positions[4*i+3]=0.f;
        }
        std::vector<std::vector<std::uint32_t>> bins(std::size_t(tx)*ty);
        std::size_t refs=0;
        for(std::uint32_t f=0;f<b.poses.faces.size();++f){
            if(!realsas::graphics_v1::face_visible(b.graphics,view,f))continue;
            float lx=1e8f,ly=1e8f,hx=-1e8f,hy=-1e8f;
            for(auto vi:b.poses.faces[f]){
                const auto x=b.gpu_positions[4*vi],y=b.gpu_positions[4*vi+1];
                lx=std::min(lx,x);ly=std::min(ly,y);hx=std::max(hx,x);hy=std::max(hy,y);
            }
            if(hx<0||hy<0||lx>=w||ly>=h)continue;
            auto x0=unsigned(std::max(0.f,lx)/8),y0=unsigned(std::max(0.f,ly)/8);
            auto x1=std::min(tx-1,unsigned(std::max(0.f,hx)/8));
            auto y1=std::min(ty-1,unsigned(std::max(0.f,hy)/8));
            for(auto y=y0;y<=y1;++y)for(auto x=x0;x<=x1;++x){
                if(++refs>4u*1024u*1024u)throw std::runtime_error("RSS_BROWSER_GPU_TILE_BUDGET");
                bins[y*tx+x].push_back(f);
            }
        }
        b.gpu_ranges.resize(2*bins.size());b.gpu_indices.clear();b.gpu_indices.reserve(refs);
        for(std::size_t i=0;i<bins.size();++i){
            b.gpu_ranges[2*i]=static_cast<std::uint32_t>(b.gpu_indices.size());
            b.gpu_ranges[2*i+1]=static_cast<std::uint32_t>(bins[i].size());
            b.gpu_indices.insert(b.gpu_indices.end(),bins[i].begin(),bins[i].end());
        }
    });
}
const void* rss_browser_gpu_data(std::uint32_t kind){
    if(!browser)return nullptr;
    const auto& b=*browser;
    switch(kind){
        case 0:return b.gpu_faces.data();case 1:return b.gpu_texels.data();
        case 2:return b.gpu_positions.data();case 3:return b.gpu_ranges.data();
        case 4:return b.gpu_indices.data();default:return nullptr;
    }
}
std::uint32_t rss_browser_gpu_size(std::uint32_t kind){
    if(!browser)return 0;
    const auto& b=*browser;
    switch(kind){
        case 0:return b.gpu_faces.size()*4;case 1:return b.gpu_texels.size()*4;
        case 2:return b.gpu_positions.size()*4;case 3:return b.gpu_ranges.size()*4;
        case 4:return b.gpu_indices.size()*4;default:return 0;
    }
}
int rss_browser_gpu_opaque(){return browser&&browser->gpu_opaque?1:0;}
// Transient mechanics output: never replace canonical topology, texture,
 // archive bytes or stored frame data. This is not proof authority.
void rss_browser_clear_live_pose(){
    if(browser){browser->live_pose.clear();browser->live_frame=0xffffffffu;browser->image={};}
}
int rss_browser_set_live_pose(std::uint32_t frame,const std::uint8_t* bytes,std::uint32_t size){
    rss_browser_clear_live_pose();
    return browser_guard([&]{
        if(!browser||!bytes||size>64u*1024u*1024u||frame>=browser->poses.frames.size())
            throw std::runtime_error("RSS_BROWSER_LIVE_POSE_DOMAIN");
        auto next=parse_poses(std::vector<std::uint8_t>(bytes,bytes+size),
                              browser->texture.pages.empty()?4096u:32768u);
        const auto& old=browser->poses;
        if(next.frames.size()!=1||next.view_count!=old.view_count||
           next.width!=old.width||next.height!=old.height||next.faces!=old.faces||
           next.frames[0][0].size()!=old.frames[0][0].size())
            throw std::runtime_error("RSS_BROWSER_LIVE_POSE_ADDRESS_DRIFT");
        browser->live_pose=std::move(next.frames[0]);browser->live_frame=frame;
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
