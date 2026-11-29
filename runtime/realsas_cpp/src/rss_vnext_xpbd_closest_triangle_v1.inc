// Internal optional vertex-triangle closest-point query. No projection authority.
extern "C" RSS_EXPORT int rss_xpbd_closest_triangle_v1(
    const double* points, double* result) noexcept {
    if(!points||!result) return 1;
    for(int i=0;i<12;++i) if(!std::isfinite(points[i])) return 1;
    const auto p=load(points),a=load(points+3),b=load(points+6),c=load(points+9);
    const auto ab=sub(b,a),ac=sub(c,a),n=cross(ab,ac);
    const double norm2=dot(n,n);
    if(!std::isfinite(norm2)) return 4;
    if(norm2<=1e-24) return 2;
    auto emit=[&](double u,double v,double w) noexcept {
        const double values[6]={a.x*u+b.x*v+c.x*w,a.y*u+b.y*v+c.y*w,
            a.z*u+b.z*v+c.z*w,u,v,w};
        for(int i=0;i<6;++i) if(!std::isfinite(values[i])) return 4;
        for(int i=0;i<6;++i) result[i]=values[i];
        return 0;
    };
    const auto ap=sub(p,a),bp=sub(p,b),cp=sub(p,c);
    const double d1=dot(ab,ap),d2=dot(ac,ap),d3=dot(ab,bp),d4=dot(ac,bp),
        d5=dot(ab,cp),d6=dot(ac,cp);
    if(!std::isfinite(d1)||!std::isfinite(d2)||!std::isfinite(d3)||!std::isfinite(d4)||
       !std::isfinite(d5)||!std::isfinite(d6)) return 4;
    if(d1<=0.&&d2<=0.) return emit(1.,0.,0.);
    if(d3>=0.&&d4<=d3) return emit(0.,1.,0.);
    const double vc=d1*d4-d3*d2,vb=d5*d2-d1*d6,va=d3*d6-d5*d4;
    if(!std::isfinite(vc)||!std::isfinite(vb)||!std::isfinite(va)) return 4;
    if(vc<=0.&&d1>=0.&&d3<=0.) {
        const double t=d1/(d1-d3); return emit(1.-t,t,0.);
    }
    if(d6>=0.&&d5<=d6) return emit(0.,0.,1.);
    if(vb<=0.&&d2>=0.&&d6<=0.) {
        const double t=d2/(d2-d6); return emit(1.-t,0.,t);
    }
    if(va<=0.&&(d4-d3)>=0.&&(d5-d6)>=0.) {
        const double t=(d4-d3)/((d4-d3)+(d5-d6)); return emit(0.,1.-t,t);
    }
    const double den=va+vb+vc;
    if(!std::isfinite(den)) return 4;
    if(std::abs(den)<=1e-20) return 3;
    const double v=vb/den,w=vc/den;return emit(1.-v-w,v,w);
}
