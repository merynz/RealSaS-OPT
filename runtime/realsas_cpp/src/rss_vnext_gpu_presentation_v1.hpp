#pragma once
// Optional native OpenGL compute DISPLAY backend. Does not replace CPU proof.
// Context must be current for entire Session lifetime; resources are resident
// across frames. No hidden software/CPU fallback.
#include "rss_vnext_illustration_presentation_v1.hpp"
#include "rss_vnext_gpu_presentation_shader_v1.hpp"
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
inline GLuint compile_program(){
    GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader,1,&shader_source,nullptr);glCompileShader(shader);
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
    std::size_t static_texel_bytes{},tile_references{},dynamic_bytes{};
};
inline std::uint32_t pack(const std::vector<std::uint8_t>& rgba,std::size_t p){
    return std::uint32_t(rgba[4*p])|(std::uint32_t(rgba[4*p+1])<<8)|
           (std::uint32_t(rgba[4*p+2])<<16)|(std::uint32_t(rgba[4*p+3])<<24);
}
class Session {
    GLuint program_{};
    std::array<GLuint,6> buffers_{};
    std::array<std::size_t,6> capacities_{};
    std::size_t max_block_{},static_bytes_{};
    bool opaque_only_{true};
    std::vector<std::array<std::uint32_t,3>> faces_;
    std::vector<std::array<float,4>> data_;
    std::string mesh_hash_;
    static constexpr std::size_t kTexBudget=128u*1024u*1024u;
    static constexpr std::size_t kRefBudget=16u*1024u*1024u;
    void release() noexcept{
        glDeleteBuffers(static_cast<GLsizei>(buffers_.size()),buffers_.data());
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
    void uniform(const char* name,unsigned value){
        auto loc=glGetUniformLocation(program_,name);
        if(loc<0)throw std::runtime_error("RSS_GPU_UNIFORM");
        glUniform1ui(loc,value);
    }
public:
    std::string renderer;
    bool opaque_fast_path() const noexcept{return opaque_only_;}
    Session(const rss_uv_v1::Texture& texture,
            const std::vector<std::array<std::uint32_t,3>>& faces):
        faces_(faces),mesh_hash_(texture.mesh_hash){
        if(faces.empty()||faces.size()>32768||texture.faces!=faces.size())
            throw std::runtime_error("RSS_GPU_FACE_DOMAIN");
        GLint major=0,minor=0,bindings=0,compute_blocks=0;GLint64 block=0;
        glGetIntegerv(GL_MAJOR_VERSION,&major);glGetIntegerv(GL_MINOR_VERSION,&minor);
        glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS,&bindings);
        glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS,&compute_blocks);
        glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE,&block);
        if(major<4||(major==4&&minor<3)||bindings<6||compute_blocks<6||block<1)
            throw std::runtime_error("RSS_GPU_GL43_CAPABILITY");
        max_block_=static_cast<std::size_t>(block);
        const auto* name=glGetString(GL_RENDERER);
        if(!name)throw std::runtime_error("RSS_GPU_GL_RENDERER");
        renderer=reinterpret_cast<const char*>(name);
        try{
            std::vector<std::uint32_t> texels;
            std::vector<std::array<std::uint32_t,4>> metadata(faces.size());
            data_.resize(faces.size()*6);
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
                    metadata[first+f]={base,page.width,page.height,0};
                    for(unsigned k=0;k<3;++k)
                        data_[6*(first+f)+2*k+1]={page.face_uv[f][k][0],page.face_uv[f][k][1],0,0};
                }
            };
            if(texture.pages.empty())append(texture,0);
            else for(std::size_t i=0;i<texture.pages.size();++i)
                append(texture.pages[i],texture.first_page_faces[i]);
            program_=compile_program();
            glGenBuffers(static_cast<GLsizei>(buffers_.size()),buffers_.data());
            upload(1,metadata.data(),metadata.size()*sizeof(metadata[0]),GL_STATIC_DRAW);
            upload(2,texels.data(),texels.size()*4,GL_STATIC_DRAW);
            static_bytes_=texels.size()*4+metadata.size()*sizeof(metadata[0]);
        }catch(...){release();throw;}
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    ~Session(){release();}
    rss_illustration_v1::DisplayImage render(
        const graphics_v1::State& graphics,const std::vector<rss_uv_v1::Projected>& pose,
        std::uint32_t width,std::uint32_t height,std::uint32_t view,
        const rss_illustration_v1::Policy& policy,Metrics& metrics){
        const auto start=Clock::now();
        if(graphics.canonical_mesh_binding_hash!=mesh_hash_||
           graphics.face_fragment_index.size()!=faces_.size()||view>=graphics.views.size()||
           !width||!height||width>2048||height>2048||pose.empty()||pose.size()>65536||
           (policy.samples_per_axis!=1&&policy.samples_per_axis!=2)||policy.exterior_ink_px>4)
            throw std::runtime_error("RSS_GPU_DISPLAY_DOMAIN");
        // GPU v1 is physical depth only. Registered artistic precedence
        // must be evaluated by the explicit CPU reference, never ignored.
        const auto& v=graphics.views[view];
        if(std::any_of(v.precedes.begin(),v.precedes.end(),[](auto e){return e!=0;}))
            throw std::runtime_error("RSS_GPU_EXPLICIT_ORDER_UNSUPPORTED");
        const unsigned tx=(width+7)/8,ty=(height+7)/8;
        const std::size_t nt=static_cast<std::size_t>(tx)*ty;
        std::vector<std::vector<std::uint32_t>> bins(nt);
        std::size_t references=0;
        for(std::uint32_t f=0;f<faces_.size();++f){
            if(!graphics_v1::face_visible(graphics,view,f))continue;
            float lo_x=1e8f,lo_y=1e8f,hi_x=-1e8f,hi_y=-1e8f;
            for(unsigned k=0;k<3;++k){
                if(faces_[f][k]>=pose.size())throw std::runtime_error("RSS_GPU_FACE_INDEX");
                const auto& p=pose[faces_[f][k]];
                if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||
                   std::abs(p.x)>1e6||std::abs(p.y)>1e6||!(p.z>0.)||p.z>1e6)
                    throw std::runtime_error("RSS_GPU_POSE_DOMAIN");
                const float x=static_cast<float>(p.x),y=static_cast<float>(p.y);
                data_[6*f+2*k]={x,y,static_cast<float>(p.z),0};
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
        std::vector<std::array<std::uint32_t,2>> result(pixels);
        upload(0,data_.data(),data_.size()*sizeof(data_[0]),GL_DYNAMIC_DRAW);
        upload(3,ranges.data(),ranges.size()*sizeof(ranges[0]),GL_DYNAMIC_DRAW);
        upload(4,indices.data(),indices.size()*4,GL_DYNAMIC_DRAW);
        upload(5,nullptr,result.size()*sizeof(result[0]),GL_DYNAMIC_READ);
        glUseProgram(program_);
        uniform("width",width);uniform("height",height);uniform("tiles_x",tx);
        uniform("axis_samples",policy.samples_per_axis);
        uniform("preserve_source",policy.preserve_virtual_source?1u:0u);
        uniform("opaque_only",opaque_only_?1u:0u);
        const auto uploaded=Clock::now();
        glDispatchCompute(tx,ty,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers_[5]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,result.size()*sizeof(result[0]),result.data());
        check_gl("dispatch/readback");
        const auto readback=Clock::now();
        rss_illustration_v1::DisplayImage image{width,height,
            std::vector<std::uint8_t>(4*pixels),std::vector<std::uint8_t>(pixels)};
        for(std::size_t p=0;p<pixels;++p){
            if(result[p][1]&2u)throw std::runtime_error("RSS_GPU_LAYER_OVERFLOW");
            image.unknown[p]=result[p][1]&1u;
            for(unsigned c=0;c<4;++c)image.rgba[4*p+c]=(result[p][0]>>(8*c))&255u;
        }
        rss_illustration_v1::apply_exterior_ink(image,policy);
        const auto end=Clock::now();
        metrics={ms(start,binned),ms(binned,uploaded),ms(uploaded,readback),
                 ms(readback,end),ms(start,end),static_bytes_,references,
                 data_.size()*sizeof(data_[0])+ranges.size()*sizeof(ranges[0])+
                 indices.size()*4+result.size()*sizeof(result[0])};
        return image;
    }
};
} // namespace realsas::rss_gpu_v1
#endif
