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
