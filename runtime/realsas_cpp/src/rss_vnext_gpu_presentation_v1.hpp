#pragma once
// Optional native OpenGL compute DISPLAY backend. Does not replace CPU proof.
// Context must be current for entire Session lifetime; resources are resident
// across frames. No hidden software/CPU fallback.
#include "rss_vnext_illustration_presentation_v1.hpp"
#include "rss_vnext_gpu_presentation_shader_v1.hpp"
#include "rss_vnext_gpu_exterior_ink_shader_v1.hpp"
#ifdef RSS_ENABLE_GL_COMPUTE
#ifndef GL_GLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES 1
#endif
#include <GL/glcorearb.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <chrono>
#include <numeric>

namespace realsas::rss_gpu_v1 {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration<double,std::milli>(b-a).count();
}
inline void check_gl(const char* where){
    if(glGetError()!=GL_NO_ERROR)throw std::runtime_error(std::string("RSS_GPU_GL_ERROR ")+where);
}
struct Context {
    EGLDisplay display=EGL_NO_DISPLAY;
    EGLContext context=EGL_NO_CONTEXT;
    EGLSurface surface=EGL_NO_SURFACE;
    Context(){
        try{
            display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
            if(display==EGL_NO_DISPLAY||!eglInitialize(display,nullptr,nullptr)||
               !eglBindAPI(EGL_OPENGL_API))
                throw std::runtime_error("RSS_GPU_EGL_DISPLAY");
            const EGLint config_attrs[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,
                EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,
                EGL_BLUE_SIZE,8,EGL_NONE};
            EGLConfig config{};EGLint count=0;
            if(!eglChooseConfig(display,config_attrs,&config,1,&count)||count!=1)
                throw std::runtime_error("RSS_GPU_EGL_CONFIG");
            const EGLint attrs[]={EGL_CONTEXT_MAJOR_VERSION_KHR,4,
                EGL_CONTEXT_MINOR_VERSION_KHR,3,EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR,
                EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR,EGL_NONE};
            context=eglCreateContext(display,config,EGL_NO_CONTEXT,attrs);
            const EGLint pbuf[]={EGL_WIDTH,1,EGL_HEIGHT,1,EGL_NONE};
            surface=eglCreatePbufferSurface(display,config,pbuf);
            if(context==EGL_NO_CONTEXT||surface==EGL_NO_SURFACE||
               !eglMakeCurrent(display,surface,surface,context))
                throw std::runtime_error("RSS_GPU_EGL_CONTEXT_43_REQUIRED");
        }catch(...){release();throw;}
    }
    Context(const Context&)=delete;
    Context& operator=(const Context&)=delete;
    void release() noexcept{
        if(display!=EGL_NO_DISPLAY){
            eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
            if(surface!=EGL_NO_SURFACE)eglDestroySurface(display,surface);
            if(context!=EGL_NO_CONTEXT)eglDestroyContext(display,context);
            eglTerminate(display);
        }
        display=EGL_NO_DISPLAY;context=EGL_NO_CONTEXT;surface=EGL_NO_SURFACE;
    }
    ~Context(){release();}
};
inline GLuint compile_program(const char* source=shader_source){
    GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader,1,&source,nullptr);glCompileShader(shader);
    GLint ok=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok){
        GLint n=0;glGetShaderiv(shader,GL_INFO_LOG_LENGTH,&n);
        std::string log(static_cast<std::size_t>(std::max(n,1)),0);
        glGetShaderInfoLog(shader,n,nullptr,log.data());glDeleteShader(shader);
        throw std::runtime_error("RSS_GPU_SHADER_COMPILE "+log);
    }
    GLuint program=glCreateProgram();glAttachShader(program,shader);
    glLinkProgram(program);glDeleteShader(shader);
    glGetProgramiv(program,GL_LINK_STATUS,&ok);
    if(!ok){glDeleteProgram(program);throw std::runtime_error("RSS_GPU_SHADER_LINK");}
    return program;
}
struct Metrics {
    double bin_ms{},upload_ms{},dispatch_readback_ms{},ink_ms{},total_ms{};
    std::size_t static_texel_bytes{},tile_references{},dynamic_bytes{},readback_bytes{},pose_upload_bytes{},order_upload_bytes{},order_resident_bytes{};
};
// Borrowed texture handles: same current GL context, valid until next
// dispatch/resize/destruction. Rows retain the CPU image's top-down order;
// a display quad should use the corresponding Y orientation. Straight alpha.
struct ResidentFrame {
    GLuint rgba{},unknown{};
    std::uint32_t width{},height{};
    std::uint64_t generation{};
    const void* owner{};
};
inline std::uint32_t pack(const std::vector<std::uint8_t>& rgba,std::size_t p){
    return std::uint32_t(rgba[4*p])|(std::uint32_t(rgba[4*p+1])<<8)|
           (std::uint32_t(rgba[4*p+2])<<16)|(std::uint32_t(rgba[4*p+3])<<24);
}
class Session {
    GLuint program_{},ink_program_{},ink_texture_{},ink_parents_{},published_rgba_{};
    std::size_t ink_capacity_{};
    std::uint32_t ink_width_{},ink_height_{};
    std::array<GLuint,7> buffers_{};
    std::array<std::size_t,7> capacities_{};
    std::size_t max_block_{},static_bytes_{};
    bool opaque_only_{true},order_enabled_{false};
    std::size_t order_fragments_{};
    std::vector<std::uint32_t> cached_face_fragments_;
    std::vector<std::uint8_t> cached_precedence_;
    static constexpr std::size_t kOrderFragments=4096;
    std::array<GLuint,2> images_{};
    std::uint32_t image_width_{},image_height_{};
    std::uint64_t generation_{};
    bool published_{false};
    std::vector<std::array<std::uint32_t,3>> faces_;
    struct alignas(16) FaceMeta {
        std::array<std::uint32_t,4> page{},vertex{};
        std::array<std::array<float,4>,3> uv{};
    };
    static_assert(sizeof(FaceMeta)==80,"std430 Face ABI");
    std::vector<std::array<float,4>> positions_;
    std::string mesh_hash_;
    static constexpr std::size_t kTexBudget=128u*1024u*1024u;
    static constexpr std::size_t kRefBudget=16u*1024u*1024u;
    void release() noexcept{
        glDeleteTextures(static_cast<GLsizei>(images_.size()),images_.data());
        glDeleteBuffers(static_cast<GLsizei>(buffers_.size()),buffers_.data());
        glDeleteTextures(1,&ink_texture_);
        glDeleteBuffers(1,&ink_parents_);
        if(ink_program_)glDeleteProgram(ink_program_);
        if(program_)glDeleteProgram(program_);
    }
    void upload(unsigned i,const void* data,std::size_t size,GLenum usage){
        // GL guarantees a minimum block limit; honor actual driver capacity.
        if(size>max_block_)throw std::runtime_error("RSS_GPU_SSBO_BUDGET");
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers_[i]);
        const auto bytes=std::max<std::size_t>(size,4);
        if(capacities_[i]<bytes){
            glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,nullptr,usage);
            capacities_[i]=bytes;
        }
        if(data&&size)glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,size,data);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buffers_[i]);
        check_gl("upload");
    }
    std::size_t bind_precedence(const graphics_v1::State& graphics,std::uint32_t view){
        const auto n=graphics.fragment_ids.size();
        const auto& v=graphics.views[view];
        if(!n||n>faces_.size()||v.precedes.size()!=n*n||
            v.visible_fragment.size()!=n||
            std::any_of(graphics.face_fragment_index.begin(),graphics.face_fragment_index.end(),
                [n](auto f){return f>=n;}))
            throw std::runtime_error("RSS_GPU_ORDER_DOMAIN");
        const bool enabled=std::any_of(v.precedes.begin(),v.precedes.end(),
                                        [](auto e){return e!=0;});
        if(!enabled){
            order_enabled_=false;
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,6,buffers_[6]);
            return 0;
        }
        if(n>kOrderFragments)throw std::runtime_error("RSS_GPU_ORDER_BUDGET");
        if(order_fragments_==n&&cached_face_fragments_==graphics.face_fragment_index&&
           cached_precedence_==v.precedes){
            order_enabled_=true;
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,6,buffers_[6]);
            return 0;
        }
        const auto stride=(n+31)/32;
        std::vector<std::uint32_t> words=graphics.face_fragment_index;
        words.resize(faces_.size()+n*stride,0);
        for(std::size_t a=0;a<n;++a)for(std::size_t b=0;b<n;++b){
            if(v.precedes[a*n+b]){
                if(a==b)throw std::runtime_error("RSS_GPU_ORDER_SELF_EDGE");
                words[faces_.size()+a*stride+b/32]|=1u<<(b%32);
            }
        }
        // Do not preserve an old cache claim if GL allocation/upload fails.
        order_fragments_=0;
        upload(6,words.data(),words.size()*sizeof(words[0]),GL_STATIC_DRAW);
        cached_face_fragments_=graphics.face_fragment_index;
        cached_precedence_=v.precedes;
        order_fragments_=n;order_enabled_=true;
        return words.size()*sizeof(words[0]);
    }
    void ensure_images(std::uint32_t width,std::uint32_t height){
        if(image_width_==width&&image_height_==height)return;
        image_width_=image_height_=0;
        glDeleteTextures(2,images_.data());
        images_.fill(0);
        glGenTextures(2,images_.data());
        GLint previous=0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D,&previous);
        for(unsigned i=0;i<2;++i){
            glBindTexture(GL_TEXTURE_2D,images_[i]);
            glTexStorage2D(GL_TEXTURE_2D,1,i==0?GL_RGBA8:GL_R8UI,width,height);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        }
        glBindTexture(GL_TEXTURE_2D,static_cast<GLuint>(previous));
        check_gl("resident allocation");
        image_width_=width;image_height_=height;
    }
    void dispatch_ink(std::uint32_t width,std::uint32_t height,
                      const rss_illustration_v1::Policy& policy){
        const auto bytes=(static_cast<std::size_t>(width)*height+1)*4;
        if(bytes>max_block_)throw std::runtime_error("RSS_GPU_INK_PARENT_BUDGET");
        if(!ink_program_)ink_program_=compile_program(exterior_ink_shader);
        if(!ink_parents_)glGenBuffers(1,&ink_parents_);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,ink_parents_);
        if(bytes>ink_capacity_){
            glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,nullptr,GL_DYNAMIC_DRAW);
            ink_capacity_=bytes;
        }
        if(ink_width_!=width||ink_height_!=height){
            ink_width_=ink_height_=0;
            glDeleteTextures(1,&ink_texture_);ink_texture_=0;
            glGenTextures(1,&ink_texture_);
            GLint previous=0;glGetIntegerv(GL_TEXTURE_BINDING_2D,&previous);
            glBindTexture(GL_TEXTURE_2D,ink_texture_);
            glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,width,height);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glBindTexture(GL_TEXTURE_2D,static_cast<GLuint>(previous));
            check_gl("ink allocation");
            ink_width_=width;ink_height_=height;
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,ink_parents_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,5,buffers_[5]);
        glBindImageTexture(0,images_[0],0,GL_FALSE,0,GL_READ_ONLY,GL_RGBA8);
        glBindImageTexture(1,images_[1],0,GL_FALSE,0,GL_READ_ONLY,GL_R8UI);
        glBindImageTexture(2,ink_texture_,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glUseProgram(ink_program_);
        glUniform1ui(glGetUniformLocation(ink_program_,"width"),width);
        glUniform1ui(glGetUniformLocation(ink_program_,"height"),height);
        glUniform1ui(glGetUniformLocation(ink_program_,"radius"),policy.exterior_ink_px);
        glUniform3ui(glGetUniformLocation(ink_program_,"ink_color"),
                     policy.ink_rgb[0],policy.ink_rgb[1],policy.ink_rgb[2]);
        const auto phase=glGetUniformLocation(ink_program_,"phase");
        for(unsigned i=0;i<3;++i){
            glUniform1ui(phase,i);
            glDispatchCompute((width+7)/8,(height+7)/8,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|
                            GL_TEXTURE_FETCH_BARRIER_BIT|GL_TEXTURE_UPDATE_BARRIER_BIT|
                            GL_BUFFER_UPDATE_BARRIER_BIT);
        }
        check_gl("resident ink dispatch");
    }
    void uniform(const char* name,unsigned value){
        auto loc=glGetUniformLocation(program_,name);
        if(loc<0)throw std::runtime_error("RSS_GPU_UNIFORM");
        glUniform1ui(loc,value);
    }
public:
    std::string renderer;
    bool opaque_fast_path() const noexcept{return opaque_only_&&!order_enabled_;}
    bool explicit_order_enabled()const noexcept{return order_enabled_;}
    Session(const rss_uv_v1::Texture& texture,
            const std::vector<std::array<std::uint32_t,3>>& faces):
        faces_(faces),mesh_hash_(texture.mesh_hash){
        if(faces.empty()||faces.size()>32768||texture.faces!=faces.size())
            throw std::runtime_error("RSS_GPU_FACE_DOMAIN");
        GLint major=0,minor=0,bindings=0,compute_blocks=0,images=0;GLint64 block=0;
        glGetIntegerv(GL_MAJOR_VERSION,&major);glGetIntegerv(GL_MINOR_VERSION,&minor);
        glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS,&bindings);
        glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS,&compute_blocks);
        glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE,&block);
        glGetIntegerv(GL_MAX_COMPUTE_IMAGE_UNIFORMS,&images);
        if(major<4||(major==4&&minor<3)||bindings<7||compute_blocks<7||images<3||block<1)
            throw std::runtime_error("RSS_GPU_GL43_CAPABILITY");
        max_block_=static_cast<std::size_t>(block);
        const auto* name=glGetString(GL_RENDERER);
        if(!name)throw std::runtime_error("RSS_GPU_GL_RENDERER");
        renderer=reinterpret_cast<const char*>(name);
        try{
            std::vector<std::uint32_t> texels;
            std::vector<FaceMeta> metadata(faces.size());
            const auto append=[&](const rss_uv_v1::Texture& page,std::size_t first){
                const auto count=static_cast<std::size_t>(page.width)*page.height;
                if(!count||first+page.faces>faces.size()||
                    count*20>std::min(kTexBudget,max_block_)-texels.size()*4)
                    throw std::runtime_error("RSS_GPU_TEXTURE_RESIDENCY_BUDGET");
                const auto base=static_cast<std::uint32_t>(texels.size());
                texels.resize(texels.size()+5*count);
                for(std::size_t p=0;p<count;++p){
                    const auto at=base+5*p;
                    texels[at]=pack(page.source_rgba,p);
                    texels[at+1]=pack(page.source_rgba,count+p);
                    texels[at+2]=pack(page.inferred_rgba,p);
                    const bool generated=!page.generated_mask.empty();
                    texels[at+3]=generated?pack(page.generated_rgba,p):0u;
                    texels[at+4]=page.source_mask[p]|(page.source_mask[count+p]<<1)|
                        (page.inferred_mask[p]<<2)|(generated?(page.generated_mask[p]<<3):0u)|
                        (page.conflict[p]<<4);
                    for(unsigned layer=0;layer<4;++layer)
                        if((texels[at+4]&(1u<<layer))&&((texels[at+layer]>>24)!=255u))
                            opaque_only_=false;
                }
                for(std::size_t f=0;f<page.faces;++f){
                    auto& m=metadata[first+f];
                    m.page={base,page.width,page.height,0};
                    for(unsigned k=0;k<3;++k){
                        m.vertex[k]=faces_[first+f][k];
                        m.uv[k]={page.face_uv[f][k][0],page.face_uv[f][k][1],0,0};
                    }
                }
            };
            if(texture.pages.empty())append(texture,0);
            else for(std::size_t i=0;i<texture.pages.size();++i)
                append(texture.pages[i],texture.first_page_faces[i]);
            program_=compile_program();
            glGenBuffers(static_cast<GLsizei>(buffers_.size()),buffers_.data());
            upload(1,metadata.data(),metadata.size()*sizeof(metadata[0]),GL_STATIC_DRAW);
            upload(2,texels.data(),texels.size()*4,GL_STATIC_DRAW);
            const std::uint32_t empty_order=0;
            upload(6,&empty_order,sizeof(empty_order),GL_STATIC_DRAW);
            static_bytes_=texels.size()*4+metadata.size()*sizeof(metadata[0]);
        }catch(...){release();throw;}
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    ~Session(){release();}
    ResidentFrame dispatch_resident(
        const graphics_v1::State& graphics,const std::vector<rss_uv_v1::Projected>& pose,
        std::uint32_t width,std::uint32_t height,std::uint32_t view,
        const rss_illustration_v1::Policy& policy,Metrics& metrics){
        const auto start=Clock::now();
        published_=false;
        ++generation_;
        if(graphics.canonical_mesh_binding_hash!=mesh_hash_||
           graphics.face_fragment_index.size()!=faces_.size()||view>=graphics.views.size()||
           !width||!height||width>2048||height>2048||pose.empty()||pose.size()>65536||
           (policy.samples_per_axis!=1&&policy.samples_per_axis!=2)||policy.exterior_ink_px>4)
            throw std::runtime_error("RSS_GPU_DISPLAY_DOMAIN");
        const auto order_bytes=bind_precedence(graphics,view);
        const unsigned tx=(width+7)/8,ty=(height+7)/8;
        const std::size_t nt=static_cast<std::size_t>(tx)*ty;
        std::vector<std::vector<std::uint32_t>> bins(nt);
        std::size_t references=0;
        positions_.resize(pose.size());
        for(std::size_t i=0;i<pose.size();++i){
            const auto& p=pose[i];
            if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||
               std::abs(p.x)>1e6||std::abs(p.y)>1e6||!(p.z>0.)||p.z>1e6||
               !(static_cast<float>(p.z)>0.f))
                throw std::runtime_error("RSS_GPU_POSE_DOMAIN");
            positions_[i]={static_cast<float>(p.x),static_cast<float>(p.y),static_cast<float>(p.z),0};
        }
        for(std::uint32_t f=0;f<faces_.size();++f){
            if(!graphics_v1::face_visible(graphics,view,f))continue;
            float lo_x=1e8f,lo_y=1e8f,hi_x=-1e8f,hi_y=-1e8f;
            for(unsigned k=0;k<3;++k){
                if(faces_[f][k]>=pose.size())throw std::runtime_error("RSS_GPU_FACE_INDEX");
                const auto& p=positions_[faces_[f][k]];
                const float x=p[0],y=p[1];
                lo_x=std::min(lo_x,x);lo_y=std::min(lo_y,y);
                hi_x=std::max(hi_x,x);hi_y=std::max(hi_y,y);
            }
            if(hi_x<0||hi_y<0||lo_x>=width||lo_y>=height)continue;
            const auto x0=static_cast<unsigned>(std::max(0.f,lo_x)/8);
            const auto y0=static_cast<unsigned>(std::max(0.f,lo_y)/8);
            const auto x1=std::min(tx-1,static_cast<unsigned>(std::max(0.f,hi_x)/8));
            const auto y1=std::min(ty-1,static_cast<unsigned>(std::max(0.f,hi_y)/8));
            for(auto y=y0;y<=y1;++y)for(auto x=x0;x<=x1;++x){
                if(++references>kRefBudget)
                    throw std::runtime_error("RSS_GPU_TILE_REFERENCE_BUDGET");
                bins[y*tx+x].push_back(f);
            }
        }
        std::vector<std::array<std::uint32_t,2>> ranges(nt);
        std::vector<std::uint32_t> indices;indices.reserve(references);
        for(std::size_t i=0;i<nt;++i){
            ranges[i]={static_cast<std::uint32_t>(indices.size()),
                       static_cast<std::uint32_t>(bins[i].size())};
            indices.insert(indices.end(),bins[i].begin(),bins[i].end());
        }
        const auto binned=Clock::now();
        const std::size_t pixels=static_cast<std::size_t>(width)*height;
        ensure_images(width,height);
        upload(0,positions_.data(),positions_.size()*sizeof(positions_[0]),GL_DYNAMIC_DRAW);
        upload(3,ranges.data(),ranges.size()*sizeof(ranges[0]),GL_DYNAMIC_DRAW);
        upload(4,indices.data(),indices.size()*4,GL_DYNAMIC_DRAW);
        const std::uint32_t clear_status=0;
        upload(5,&clear_status,sizeof(clear_status),GL_DYNAMIC_READ);
        glBindImageTexture(0,images_[0],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindImageTexture(1,images_[1],0,GL_FALSE,0,GL_WRITE_ONLY,GL_R8UI);
        // The embedding host may use these binding points between frames.
        // Rebind immutable SSBOs without transferring their bytes again.
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers_[1]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers_[2]);
        glUseProgram(program_);
        uniform("width",width);uniform("height",height);uniform("tiles_x",tx);
        uniform("axis_samples",policy.samples_per_axis);
        uniform("preserve_source",policy.preserve_virtual_source?1u:0u);
        uniform("opaque_only",opaque_only_?1u:0u);
        uniform("order_enabled",order_enabled_?1u:0u);
        uniform("order_face_count",static_cast<unsigned>(faces_.size()));
        uniform("order_stride",static_cast<unsigned>((order_fragments_+31)/32));
        const auto uploaded=Clock::now();
        glDispatchCompute(tx,ty,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|
                        GL_TEXTURE_FETCH_BARRIER_BIT|GL_TEXTURE_UPDATE_BARRIER_BIT|
                        GL_BUFFER_UPDATE_BARRIER_BIT);
        if(policy.exterior_ink_px)dispatch_ink(width,height,policy);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers_[5]);
        std::uint32_t status=0;
        // Four bytes, not a full frame. A synchronous safety gate remains.
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,sizeof(status),&status);
        check_gl("resident dispatch/status");
        if(status&2u)throw std::runtime_error("RSS_GPU_LAYER_OVERFLOW");
        if(status&8u)throw std::runtime_error("RSS_GPU_PIXEL_ORDER_CYCLE");
        if(status!=0u)throw std::runtime_error("RSS_GPU_INK_CONNECTIVITY_BUDGET");
        const auto end=Clock::now();
        metrics={ms(start,binned),ms(binned,uploaded),ms(uploaded,end),
                 0.,ms(start,end),static_bytes_,references,
                 positions_.size()*sizeof(positions_[0])+ranges.size()*sizeof(ranges[0])+
                 indices.size()*4+pixels*5+sizeof(status),sizeof(status),
                 positions_.size()*sizeof(positions_[0]),order_bytes,capacities_[6]};
        if(policy.exterior_ink_px)metrics.dynamic_bytes+=pixels*8+4;
        published_rgba_=policy.exterior_ink_px?ink_texture_:images_[0];
        published_=true;
        return {published_rgba_,images_[1],width,height,generation_,this};
    }
    void validate_resident(const ResidentFrame& frame)const{
        if(!published_||frame.owner!=this||frame.generation!=generation_||
           frame.rgba!=published_rgba_||frame.unknown!=images_[1]||
           frame.width!=image_width_||frame.height!=image_height_)
            throw std::runtime_error("RSS_GPU_RESIDENT_FRAME_EXPIRED");
    }
    // Explicit diagnostic/export boundary; not needed for display in the
    // same GL context. No CPU pixel allocation in dispatch_resident.
    rss_illustration_v1::DisplayImage readback(const ResidentFrame& frame,Metrics& metrics){
        validate_resident(frame);
        const auto start=Clock::now();
        const std::size_t pixels=static_cast<std::size_t>(frame.width)*frame.height;
        rss_illustration_v1::DisplayImage image{frame.width,frame.height,
            std::vector<std::uint8_t>(4*pixels),std::vector<std::uint8_t>(pixels)};
        GLint previous=0,pbo=0,alignment=0,row_length=0,skip_rows=0,skip_pixels=0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D,&previous);
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING,&pbo);
        glGetIntegerv(GL_PACK_ALIGNMENT,&alignment);
        glGetIntegerv(GL_PACK_ROW_LENGTH,&row_length);
        glGetIntegerv(GL_PACK_SKIP_ROWS,&skip_rows);
        glGetIntegerv(GL_PACK_SKIP_PIXELS,&skip_pixels);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        glPixelStorei(GL_PACK_ALIGNMENT,1);
        glPixelStorei(GL_PACK_ROW_LENGTH,0);
        glPixelStorei(GL_PACK_SKIP_ROWS,0);
        glPixelStorei(GL_PACK_SKIP_PIXELS,0);
        glBindTexture(GL_TEXTURE_2D,frame.rgba);
        glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_UNSIGNED_BYTE,image.rgba.data());
        glBindTexture(GL_TEXTURE_2D,frame.unknown);
        glGetTexImage(GL_TEXTURE_2D,0,GL_RED_INTEGER,GL_UNSIGNED_BYTE,image.unknown.data());
        glBindTexture(GL_TEXTURE_2D,static_cast<GLuint>(previous));
        glBindBuffer(GL_PIXEL_PACK_BUFFER,static_cast<GLuint>(pbo));
        glPixelStorei(GL_PACK_ALIGNMENT,alignment);
        glPixelStorei(GL_PACK_ROW_LENGTH,row_length);
        glPixelStorei(GL_PACK_SKIP_ROWS,skip_rows);
        glPixelStorei(GL_PACK_SKIP_PIXELS,skip_pixels);
        check_gl("explicit image readback");
        const auto elapsed=ms(start,Clock::now());
        metrics.dispatch_readback_ms+=elapsed;
        metrics.total_ms+=elapsed;
        metrics.readback_bytes+=5*pixels;
        return image;
    }
    rss_illustration_v1::DisplayImage render(
        const graphics_v1::State& graphics,const std::vector<rss_uv_v1::Projected>& pose,
        std::uint32_t width,std::uint32_t height,std::uint32_t view,
        const rss_illustration_v1::Policy& policy,Metrics& metrics){
        const auto frame=dispatch_resident(graphics,pose,width,height,view,policy,metrics);
        return readback(frame,metrics);
    }
};
} // namespace realsas::rss_gpu_v1
#endif
