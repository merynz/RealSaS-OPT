// Internal experimental Mechanics kernel. No public runtime ABI change.
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define RSS_EXPORT __declspec(dllexport)
#else
#define RSS_EXPORT __attribute__((visibility("default")))
#endif

extern "C" RSS_EXPORT std::uint32_t rss_xpbd_distance_abi_v1() noexcept { return 1; }

// rows: (a,b), coefficients: (rest,wa,wb,alpha,denominator).
// Ordered Gauss-Seidel; caller owns all buffers. On failure scratch may
// have partial writes and MUST be discarded by the enclosing step.
extern "C" RSS_EXPORT int rss_xpbd_distance_sweep_v1(
    double* xyz, std::size_t vertices, const std::int64_t* addresses,
    const double* coefficients, double* lambda, std::size_t edges) noexcept {
    if (!xyz || !vertices || vertices>65536 || edges>262144 ||
        (edges && (!addresses || !coefficients || !lambda))) return 1;
    for (std::size_t i=0;i<vertices*3;++i)
        if (!std::isfinite(xyz[i])) return 1;
    // Validate the immutable table before writing positions.
    for (std::size_t i=0;i<edges;++i) {
        const auto a=addresses[2*i],b=addresses[2*i+1];
        if(a<0||b<0||a==b||static_cast<std::size_t>(a)>=vertices||
            static_cast<std::size_t>(b)>=vertices||!std::isfinite(lambda[i])) return 1;
        const auto* c=coefficients+5*i;
        for(int k=0;k<5;++k) if(!std::isfinite(c[k])||c[k]<0.) return 1;
        if(c[0]<=0.||c[4]!=c[1]+c[2]+c[3]) return 1;
    }
    for (std::size_t i=0;i<edges;++i) {
        auto* a=xyz+3*addresses[2*i];auto* b=xyz+3*addresses[2*i+1];
        const auto* c=coefficients+5*i;
        const double dx=a[0]-b[0],dy=a[1]-b[1],dz=a[2]-b[2];
        const double length=std::sqrt((dx*dx+dy*dy)+dz*dz);
        if(!std::isfinite(length)||length<=1e-12) return 2;
        if(c[4]<=1e-18) {
            if(std::abs(length-c[0])>1e-8) return 3;
            continue;
        }
        const double dl=-(length-c[0]+c[3]*lambda[i])/c[4];
        const double n[3]={dx/length,dy/length,dz/length};
        for(int k=0;k<3;++k) {
            a[k]=a[k]+(c[1]*dl)*n[k];
            b[k]=b[k]-(c[2]*dl)*n[k];
            if(!std::isfinite(a[k])||!std::isfinite(b[k])) return 4;
        }
        lambda[i]+=dl;
        if(!std::isfinite(lambda[i])) return 4;
    }
    return 0;
}


namespace {
struct Vec3 {
    double x,y,z;
};
Vec3 sub(Vec3 a, Vec3 b) noexcept { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
double dot(Vec3 a, Vec3 b) noexcept { return (a.x*b.x+a.y*b.y)+a.z*b.z; }
Vec3 scale(Vec3 a,double s) noexcept { return {a.x*s,a.y*s,a.z*s}; }
Vec3 load(const double* p) noexcept { return {p[0],p[1],p[2]}; }
bool finite(Vec3 p) noexcept {return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);}
}

// Additional optional ABI symbol. Rows: (a,b,c), coefficients:
// (rest area, inverse mass a/b/c, compliance / h^2).
extern "C" RSS_EXPORT int rss_xpbd_area_sweep_v1(
    double* xyz, std::size_t vertices, const std::int64_t* addresses,
    const double* coefficients, double* lambda, std::size_t faces) noexcept {
    if(!xyz||!vertices||vertices>65536||faces>262144||
        (faces&&(!addresses||!coefficients||!lambda))) return 1;
    for(std::size_t i=0;i<vertices*3;++i) if(!std::isfinite(xyz[i])) return 1;
    for(std::size_t i=0;i<faces;++i) {
        const auto* id=addresses+3*i;
        const auto* c=coefficients+5*i;
        for(int j=0;j<3;++j)
            if(id[j]<0||static_cast<std::size_t>(id[j])>=vertices) return 1;
        if(id[0]==id[1]||id[0]==id[2]||id[1]==id[2]||!std::isfinite(lambda[i])) return 1;
        for(int j=0;j<5;++j) if(!std::isfinite(c[j])||c[j]<0.) return 1;
        if(c[0]<=0.) return 1;
    }
    for(std::size_t i=0;i<faces;++i) {
        const auto* id=addresses+3*i;
        const auto* c=coefficients+5*i;
        double* p[3]={xyz+3*id[0],xyz+3*id[1],xyz+3*id[2]};
        const auto a=load(p[0]),b=load(p[1]),d=load(p[2]);
        const auto cp=cross(sub(b,a),sub(d,a));
        const double length=std::sqrt(dot(cp,cp));
        if(!std::isfinite(length)||length<=1e-12) return 2;
        const Vec3 n{cp.x/length,cp.y/length,cp.z/length};
        const double area=.5*length;
        const Vec3 g[3]={scale(cross(sub(b,d),n),.5),
            scale(cross(sub(d,a),n),.5),scale(cross(sub(a,b),n),.5)};
        const double den=(c[1]*dot(g[0],g[0])+c[2]*dot(g[1],g[1]))+c[3]*dot(g[2],g[2]);
        const double alpha=c[4];
        if(!std::isfinite(den+alpha)) return 4;
        if(den+alpha<=1e-18) {
            if(std::abs(area-c[0])>1e-8) return 3;
            continue;
        }
        const double dl=-(area-c[0]+alpha*lambda[i])/(den+alpha);
        for(int j=0;j<3;++j) {
            const auto delta=scale(g[j],c[j+1]*dl);
            const Vec3 result{p[j][0]+delta.x,p[j][1]+delta.y,p[j][2]+delta.z};
            if(!finite(result)) return 4;
            p[j][0]=result.x;p[j][1]=result.y;p[j][2]=result.z;
        }
        lambda[i]+=dl;
        if(!std::isfinite(lambda[i])) return 4;
    }
    return 0;
}
