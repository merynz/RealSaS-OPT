"""Source-space fixed six-view camera bank candidate. No inferred anatomy."""
import numpy as np
VIEWS=(("front",0),("front_right",45),("right",90),("back",180),("left",-90),("front_left",-45))

def build_fixed_camera_bank_candidate_v1(vertices, anatomical_basis, *, margin=1.06):
    x=np.asarray(vertices,dtype=np.float64); R=np.asarray(anatomical_basis,dtype=np.float64)
    if (x.ndim!=2 or x.shape[1]!=3 or not 3<=len(x)<=262144 or not np.isfinite(x).all()
            or R.shape!=(3,3) or not np.isfinite(R).all()
            or not np.allclose(R.T@R,np.eye(3),atol=1e-7,rtol=0) or np.linalg.det(R)<=0
            or type(margin) not in (float,int) or not np.isfinite(margin) or not 1<margin<=2):
        raise ValueError('FIXED_CAMERA_DOMAIN_HOLD')
    local=x@R; center=((local.min(0)+local.max(0))/2)@R.T; delta=x-center
    up=R[:,1]; lateral=R[:,0]; back=R[:,2]; dirs=[]
    for name,angle in VIEWS:
        t=np.deg2rad(angle);d=np.cos(t)*back-np.sin(t)*lateral;right=np.cross(d,up);right/=np.linalg.norm(right);dirs.append((name,d,right))
    span=2*margin*max(max(np.max(abs(delta@r)),np.max(abs(delta@up))) for _,d,r in dirs)
    if not np.isfinite(span) or span<=0:raise ValueError('FIXED_CAMERA_EXTENT_HOLD')
    distance=span+max(np.max(abs(delta@d)) for _,d,r in dirs);cams=[]
    for name,d,r in dirs:
        origin=center-distance*d;v=x-origin;near=span*.25;far=distance*2+span
        if not (np.max(abs(v@r))<span/2 and np.max(abs(v@up))<span/2 and np.min(v@d)>near and np.max(v@d)<far):
            raise ValueError('FIXED_CAMERA_FRUSTUM_HOLD')
        cams.append(dict(view=name,origin=origin.tolist(),right=r.tolist(),up=up.tolist(),forward=d.tolist(),ortho_width=float(span),ortho_height=float(span),clip_start=float(near),clip_end=float(far)))
    return dict(cameras=cams,center=center.tolist(),ortho_span=float(span),front_qualified=False,teacher_admission=False)
