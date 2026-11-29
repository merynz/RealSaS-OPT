#include <algorithm>
#include <vector>
#include <limits>

namespace rss_snapshot_bvh {
struct Box { double lo[3],hi[3]; };
Box unite(Box a,const Box& b) {
    for(int k=0;k<3;++k){a.lo[k]=std::min(a.lo[k],b.lo[k]);a.hi[k]=std::max(a.hi[k],b.hi[k]);}
    return a;
}
bool near(const Box& a,const Box& b,double margin) {
    for(int k=0;k<3;++k) if(a.lo[k]-b.hi[k]>margin||b.lo[k]-a.hi[k]>margin)return false;
    return true;
}
struct Node { Box box; std::size_t begin,end; int left=-1,right=-1; };
struct Tree {
    const std::vector<Box>& boxes;
    std::vector<std::size_t> ids;
    std::vector<Node> nodes;
    explicit Tree(const std::vector<Box>& b):boxes(b) {
        ids.resize(b.size());for(std::size_t i=0;i<b.size();++i)ids[i]=i;
        if(!ids.empty())build(0,ids.size());
    }
    int build(std::size_t lo,std::size_t hi) {
        Box bound=boxes[ids[lo]];for(auto i=lo+1;i<hi;++i)bound=unite(bound,boxes[ids[i]]);
        int index=static_cast<int>(nodes.size());nodes.push_back({bound,lo,hi});
        if(hi-lo<=8)return index;
        int axis=0;for(int k=1;k<3;++k)if(bound.hi[k]-bound.lo[k]>bound.hi[axis]-bound.lo[axis])axis=k;
        auto mid=lo+(hi-lo)/2;
        std::nth_element(ids.begin()+lo,ids.begin()+mid,ids.begin()+hi,[&](auto a,auto b){
            double x=boxes[a].lo[axis]+boxes[a].hi[axis],y=boxes[b].lo[axis]+boxes[b].hi[axis];
            return x<y||(x==y&&a<b);
        });
        int l=build(lo,mid),r=build(mid,hi);nodes[index].left=l;nodes[index].right=r;return index;
    }
    template<class F> int query(int node,const Box& q,double margin,std::size_t& work,F& hit) const {
        if(++work>8000000)return 3;
        const auto& n=nodes[node];if(!near(q,n.box,margin))return 0;
        if(n.left>=0){int s=query(n.left,q,margin,work,hit);return s?s:query(n.right,q,margin,work,hit);}
        for(auto i=n.begin;i<n.end;++i){if(++work>8000000)return 3;auto j=ids[i];if(near(q,boxes[j],margin)){int s=hit(j);if(s)return s;}}
        return 0;
    }
};
}

// Snapshot discrete broadphase only. No CCD or projection authority.
// Output (kind,vertex/edge index,face/edge index). Caller sorts by canonical ID.
extern "C" RSS_EXPORT int rss_xpbd_snapshot_bvh_v1(const double* xyz,std::size_t nv,
    const std::int64_t* faces,std::size_t nf,const std::int64_t* edges,std::size_t ne,
    const std::int64_t* offsets,const std::int64_t* neighbors,std::size_t nn,double thickness,
    std::int64_t* out,std::size_t cap,std::size_t* count,std::size_t* visits) noexcept {
    using namespace rss_snapshot_bvh;
    if(!xyz||!offsets||!out||!count||!visits||!nv||nv>65536||nf>262144||ne>262144||nn>2000000||
       (nf&&!faces)||(ne&&!edges)||(nn&&!neighbors)||!cap||cap>32768||!std::isfinite(thickness)||thickness<=0.)return 1;
    *count=0;*visits=0;
    try {
        double magnitude=thickness;std::vector<Box> vertices(nv),fb(nf),eb(ne);
        for(std::size_t i=0;i<nv;++i)for(int k=0;k<3;++k){double x=xyz[3*i+k];if(!std::isfinite(x)||std::abs(x)>1e100)return 1;magnitude=std::max(magnitude,std::abs(x));vertices[i].lo[k]=vertices[i].hi[k]=x;}
        if(offsets[0]!=0||offsets[nv]!=static_cast<std::int64_t>(nn))return 1;
        for(std::size_t i=0;i<nv;++i){auto a=offsets[i],b=offsets[i+1];if(a<0||b<a||static_cast<std::size_t>(b)>nn)return 1;for(auto j=a;j<b;++j)if(neighbors[j]<0||static_cast<std::size_t>(neighbors[j])>=nv||(j>a&&neighbors[j]<=neighbors[j-1]))return 1;}
        auto excluded=[&](std::int64_t a,std::int64_t b){return a==b||(offsets[a]!=offsets[a+1]&&std::binary_search(neighbors+offsets[a],neighbors+offsets[a+1],b));};
        auto boxes=[&](const std::int64_t* ids,std::size_t n,int width,std::vector<Box>& dst){for(std::size_t i=0;i<n;++i){for(int k=0;k<width;++k){auto v=ids[i*width+k];if(v<0||static_cast<std::size_t>(v)>=nv)return false;for(int j=0;j<k;++j)if(ids[i*width+j]==v)return false;dst[i]=k?unite(dst[i],vertices[v]):vertices[v];}}return true;};
        if(!boxes(faces,nf,3,fb)||!boxes(edges,ne,2,eb))return 1;
        for(std::size_t i=0;i<nf;++i){const auto a=load(xyz+3*faces[3*i]),b=load(xyz+3*faces[3*i+1]),c=load(xyz+3*faces[3*i+2]);const auto n=cross(sub(b,a),sub(c,a));double d=dot(n,n);if(!std::isfinite(d)||d<=1e-24)return 5;}
        const double margin=thickness+16.*std::numeric_limits<double>::epsilon()*magnitude;
        auto emit=[&](int kind,std::size_t a,std::size_t b){if(*count>=cap)return 2;auto p=out+3*(*count)++;p[0]=kind;p[1]=a;p[2]=b;return 0;};
        Tree ft(fb),et(eb);
        if(nf)for(std::size_t i=0;i<nv;++i){auto hit=[&](std::size_t j){for(int k=0;k<3;++k)if(excluded(i,faces[3*j+k]))return 0;return emit(0,i,j);};int s=ft.query(0,vertices[i],margin,*visits,hit);if(s)return s;}
        if(ne)for(std::size_t i=0;i<ne;++i){auto hit=[&](std::size_t j){if(j<=i)return 0;for(int a=0;a<2;++a)for(int b=0;b<2;++b)if(excluded(edges[2*i+a],edges[2*j+b]))return 0;return emit(1,i,j);};int s=et.query(0,eb[i],margin,*visits,hit);if(s)return s;}
        return 0;
    } catch(...) {return 4;}
}
