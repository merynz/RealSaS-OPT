#include "rss_vnext_gpu_texel_storage_v1.hpp"
#include <cassert>
#include <iostream>
#include <random>
using namespace realsas::rss_gpu_texel_v1;
struct Texture {
    unsigned width,height;
    std::vector<std::uint8_t> source_mask,source_rgba,inferred_mask,inferred_rgba,
        generated_mask,generated_rgba,conflict;
    Texture(unsigned w,unsigned h):width(w),height(h),source_mask(2*w*h),
        source_rgba(8*w*h,177),inferred_mask(w*h),inferred_rgba(4*w*h,177),
        generated_mask(w*h),generated_rgba(4*w*h,177),conflict(w*h){}
};
void fill(Texture& t,unsigned x,unsigned y,unsigned support,unsigned c,unsigned alpha){
    auto p=y*t.width+x,n=t.width*t.height;
    t.source_mask[p]=support&1u?1:0;t.source_mask[n+p]=support&2u?1:0;
    t.inferred_mask[p]=support&4u?1:0;t.generated_mask[p]=support&8u?1:0;
    t.conflict[p]=support&16u?1:0;
    for(unsigned l=0;l<4;++l){
        auto& a=l<2?t.source_rgba:l==2?t.inferred_rgba:t.generated_rgba;
        auto at=4*(p+(l==1?n:0));
        a[at]=c;a[at+1]=c^l;a[at+2]=c+l;a[at+3]=alpha;
    }
}
void verify(const Texture& t,const std::vector<std::uint32_t>& words,Page page){
    const auto n=t.width*t.height;
    assert(page.resident_words<=page.dense_words);
    for(unsigned y=0;y<t.height;++y)for(unsigned x=0;x<t.width;++x){
        const auto p=y*t.width+x;
        auto got=decode(words,page,t.width,x,y);
        unsigned flags=t.source_mask[p]+2*t.source_mask[n+p]+4*t.inferred_mask[p]+
                       8*t.generated_mask[p]+16*t.conflict[p];
        assert(got[4]==flags);
        for(unsigned l=0;l<4;++l){
            const auto& a=l<2?t.source_rgba:l==2?t.inferred_rgba:t.generated_rgba;
            const auto at=4*(p+(l==1?n:0));
            unsigned expected=0;
            if(flags&(1u<<l))for(unsigned j=0;j<4;++j)expected|=unsigned(a[at+j])<<(8*j);
            assert(got[l]==expected);
        }
    }
}
int main(){
    std::vector<std::uint32_t> words;
    bool opaque=true;
    Texture mixed(32,8);
    for(unsigned y=0;y<8;++y)for(unsigned x=0;x<32;++x){
        unsigned i=y*8+x%8;
        if(x<8)fill(mixed,x,y,0,177,0);
        else if(x<16)fill(mixed,x,y,4u|(i%2?16u:0u),i%4,255);
        else if(x<24)fill(mixed,x,y,15,i%24,128);
        else fill(mixed,x,y,4,i,255);
    }
    auto a=append(mixed,words,1024*1024,opaque);
    assert(a.mode==1&&!opaque);
    for(unsigned i=0;i<4;++i)assert((words[a.base+i]>>30)==i);
    verify(mixed,words,a);
    // Different page base and odd dimensions; padding is never sampled.
    Texture odd(13,17);
    for(unsigned y=0;y<odd.height;++y)for(unsigned x=0;x<odd.width;++x)
        fill(odd,x,y,(x+3*y)%32,(x*19+y*13)%256,(x+y)%3?255:0);
    auto b=append(odd,words,1024*1024,opaque);
    assert(b.base==a.resident_words);verify(odd,words,b);verify(mixed,words,a);
    // A single pixel is smaller dense than a padded block.
    Texture tiny(1,1);fill(tiny,0,0,31,19,255);
    auto c=append(tiny,words,1024*1024,opaque);
    assert(c.mode==0&&c.resident_words==5);verify(tiny,words,c);
    auto before=words;bool previous=opaque;
    try{append(mixed,words,words.size()*4+4,opaque);assert(false);}
    catch(const std::runtime_error& e){assert(std::string(e.what())=="RSS_GPU_TEXTURE_RESIDENCY_BUDGET");}
    assert(words==before&&opaque==previous);
    std::vector<std::uint32_t> tight;bool o=true;
    auto d=append(mixed,tight,a.resident_words*4,o);
    assert(d.resident_words==a.resident_words&&tight.size()==d.resident_words);
    verify(mixed,tight,d);
    std::mt19937 rng(841);std::size_t tested=0;
    for(unsigned k=0;k<128;++k){
        Texture t(1+rng()%65,1+rng()%65);
        for(unsigned y=0;y<t.height;++y)for(unsigned x=0;x<t.width;++x)
            fill(t,x,y,rng()%32,rng()%256,rng()%256);
        std::vector<std::uint32_t> storage;bool op=true;
        auto page=append(t,storage,1024*1024,op);verify(t,storage,page);tested+=t.width*t.height;
    }
    std::cout<<"RSS_GPU_TEXEL_STORAGE_PASS dense="<<a.dense_words*4
             <<" resident="<<a.resident_words*4<<" random_texels="<<tested<<"\n";
}
