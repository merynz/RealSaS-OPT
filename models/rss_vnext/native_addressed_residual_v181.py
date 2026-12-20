"""Selected V177 ACTION, V178 COORD and V181 anchored MIRA transforms.

These are codec density transforms, not generative FLOW. Their normalization
and checkpoint must be supplied by an independently pinned decoder bundle.
No source truth is needed by the decode functions.
"""
import math
import torch
from torch import nn
from .material_bind_relation_v1 import NativeMaterialBindRelationV1, basis6d_v1
from .native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .factory_reference_layer_bank_v1 import digest_json

COND177=11
C178=24
D178=21
B179=12
C179=29
MAXJ179=512
SKIN_J_CAP173=512
MOTION172=('translation','rotation6d','logscale')

def _finite(x):return bool(torch.isfinite(x).all())

def require180(ok,reason):
    if not ok:raise ValueError("NATIVE_ADDRESS_CODEC_"+reason)

def relative_rotation173(base,target):
    # The source-native encoder stores the actual relative rotation as 3D
    # log(SO3), not the arbitrary magnitudes of two raw 6D vectors.
    from scipy.spatial.transform import Rotation
    a=basis6d_v1(base.double());b=basis6d_v1(target.double())
    r=(a.transpose(-1,-2)@b).detach().cpu().numpy()
    v=Rotation.from_matrix(r).as_rotvec()
    return torch.from_numpy(v.copy()).to(base).float()

def compose_rotation173(base,rotvec):
    # Stable exponential map, including zero angle. All arithmetic until
    # final 6D representation in FP64 for sensitive affine binds.
    v=rotvec.double();x,y,z=v.unbind(-1);zero=torch.zeros_like(x)
    K=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)
    theta=v.norm(dim=-1)
    a=torch.sinc(theta/math.pi)[:,None,None]
    b=(.5*torch.sinc(theta/(2*math.pi)).square())[:,None,None]
    R=torch.eye(3,device=v.device,dtype=v.dtype)[None]+a*K+b*(K@K)
    out=basis6d_v1(base.double())@R
    return torch.cat((out[...,0],out[...,1]),-1).to(base)

@torch.no_grad()
def rank_bank173(base):
    # A deterministic relation chart built ONLY from native decoded
    # reference geometry, joints, parent graph and decoded MIRA hard weights.
    # Geometry orders zero-score ties; no raw source joint IDs are ranked.
    xyz=base['out'].xyz[0].float();c=base['core'];p=c['joint_xyz'].float()
    parents=c['parents'];n,j=len(xyz),len(p)
    if not (0<j<=SKIN_J_CAP173 and base['skin'].shape==(n,j)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    idx=torch.tensor([i if q==-1 else q for i,q in enumerate(parents)],device=xyz.device)
    pa=p[idx];seg=p-pa;den=seg.square().sum(-1).clamp_min(1e-12)
    geo=[];hybrid=[]
    for st in range(0,n,512):
        x=xyz[st:st+512,None,:]-pa[None]
        t=((x*seg[None]).sum(-1)/den[None]).clamp(0,1)
        dist=(x-t[...,None]*seg[None]).square().sum(-1)
        if not (_finite(dist)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
        order=dist.argsort(dim=-1,stable=True)
        score=base['skin'][st:st+len(order)].gather(1,order)
        # descending decoder W, then mechanical distance, then latent joint order
        secondary=score.argsort(dim=-1,descending=True,stable=True)
        geo.append(order);hybrid.append(order.gather(1,secondary))
    return dict(geometry=torch.cat(geo),hybrid=torch.cat(hybrid))

@torch.no_grad()
def chart_action177(base,axis,skin):
    # Geometry-independent per-vertex linear reference action from the
    # actual decoded AXIS and MIRA, not source matrices or evaluator commands.
    p=axis['pose'];M=native_local_trs_skin_matrices_v1(axis['parents'],**{k:p[k] for k in MOTION172},inverse_bind=axis['inverse'])
    A=torch.einsum('vj,jkl->vkl',skin.double(),M[:,:3,:3].double())
    G=A.transpose(-1,-2)@A
    # CPU chunked eig avoids V177 CUDA workspace OOM.
    parts=[torch.linalg.eigh(g) for g in G.detach().cpu().split(2048,dim=0)]
    val=torch.cat([p[0] for p in parts]).to(G.device);V=torch.cat([p[1] for p in parts]).to(G.device)
    del parts
    sigma=val.clamp_min(0).sqrt()
    s=sigma.clamp(.03,1000.)
    C=(V*s[:,None,:])@V.transpose(-1,-2)
    inv=(V*s.reciprocal()[:,None,:])@V.transpose(-1,-2)
    if not (_finite(C) and _finite(inv)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    x=base['out'].xyz[0].float();b=base['core']['bind_relation'].xyz.float()
    extent=(x.amax(0)-x.amin(0)).norm().clamp_min(1e-5)
    ctx=torch.cat(((x-x.mean(0))/extent,(b-b.mean(0))/extent,s.log().float()/7,
        skin.amax(-1,keepdim=True),-(skin*skin.clamp_min(1e-12).log()).sum(-1,keepdim=True)/5),-1)
    if not (ctx.shape==(len(b),COND177) and _finite(ctx)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return dict(C=C,inv=inv,extent=extent,base=b,context=ctx,
        spectral_stats=dict(singular_min=float(sigma.min()),singular_max=float(sigma.max()),
            clamped_low=int((sigma<.03).sum()),clamped_high=int((sigma>1000.).sum()),
            median_condition=float(torch.median(sigma[:,-1]/sigma[:,0].clamp_min(1e-12)))))

def chart_encode177(bind,chart,kind):
    # Privileged source-native encoder reads only the canonical bind target.
    u=(bind.double()-chart['base'].double())/chart['extent'].double()
    if kind=='ACTION':u=(chart['C']@u[...,None]).squeeze(-1)
    if not (_finite(u)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return u.float()

def chart_decode177(code,chart,kind):
    # Exact inverse depends only on decoded chart and code. No source input.
    u=code.double()
    if kind=='ACTION':u=(chart['inv']@u[...,None]).squeeze(-1)
    x=chart['base'].double()+u*chart['extent'].double()
    if not (_finite(x)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return x.to(chart['base'])

def replay_bind177(axis,skin,bx,reference=None):
    # One authoritative bind surface. Reference is the executed native
    # pose, except the explicit dual-field control which keeps its own X.
    p=axis['pose'];b=NativeMaterialBindRelationV1(bx,axis['bind'].parameters)
    inverse=b.inverse_bind()
    M=native_local_trs_skin_matrices_v1(axis['parents'],**{k:p[k] for k in MOTION172},inverse_bind=inverse)
    ref=posed_lbs_from_joint_matrices(b.xyz[None],skin[None],M[None,None])[0,0]+p['output_origin_offset']
    if not (_finite(ref)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return dict(xyz=ref if reference is None else reference,bind=b,pose=p,skin=skin,reference_replay=ref,inverse=inverse,parents=axis['parents'])

class Reversible177(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        self.register_buffer('mean',mean.detach().clone());self.register_buffer('std',std.detach().clone())
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(2+COND177,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2)) for _ in range(6)])
        for net177 in self.layers:
            nn.init.zeros_(net177[-1].weight);nn.init.zeros_(net177[-1].bias)
    def _couple(self,x,c,k,reverse):
        slot=k%3;others=[i for i in range(3) if i!=slot]
        st=self.layers[k](torch.cat((x[:,others],c),-1))
        log_s=.6*st[:,0].tanh();shift=2*st[:,1].tanh()
        val=(x[:,slot]-shift)*(-log_s).exp() if reverse else x[:,slot]*log_s.exp()+shift
        y=torch.stack([val if i==slot else x[:,i] for i in range(3)],-1)
        return y,(-log_s if reverse else log_s)
    def encode(self,x,c):
        y=(x-self.mean)/self.std;det=-self.std.log().sum().expand(len(y))
        for k in range(len(self.layers)):
            y,d=self._couple(y,c,k,False);det=det+d
        return y,det
    def decode(self,z,c):
        y=z
        for k in reversed(range(len(self.layers))):y,_=self._couple(y,c,k,True)
        return y*self.std+self.mean

def axis_chart178(base):
    c=base['core'];b=c['bind_relation'].parameters.float();p=c['pose']
    x=base['out'].xyz[0].float();s=(x.amax(0)-x.amin(0)).norm().clamp_min(1e-5)
    piv=c['joint_xyz'].float();parents=tuple(int(q) for q in c['parents']);j=len(parents)
    mass=base['skin'].float().mean(0)
    root=torch.tensor([q<0 for q in parents],device=x.device)
    dep=[];adj=torch.zeros(j,j,dtype=torch.bool,device='cpu')
    for i in range(j):
        path=[];k=i
        while k>=0:
            if not (k<j and k not in path):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
            adj[k,i]=True;path.append(k);k=parents[k]
        dep.append(len(path)-1)
    adj=adj.to(x.device)
    sub=adj.float()@mass
    # Weighted distance to influenced descendant pivots: decoded-base proxy,
    # not ground-truth mechanical metric nor Jacobian of animation.
    dist=torch.cdist(piv/s,piv/s)
    lever=((dist.square()*adj*mass[None,:]).sum(-1)/sub.clamp_min(1e-8)).sqrt()
    par=torch.tensor([max(0,q) for q in parents],device=x.device)
    bone=(piv-piv[par]).norm(dim=-1)/s;bone[root]=0
    M=native_local_trs_skin_matrices_v1(parents,**{k:p[k] for k in MOTION172},
        inverse_bind=c['bind_relation'].inverse_bind())
    amp=(M[:,:3,:3].double().square().sum((-1,-2))/3).sqrt().float().clamp(.1,100.)
    importance=(amp*(1+j*sub).sqrt()).clamp(.2,100.)
    angular=(importance*(.1+lever)).clamp(.1,100.)
    # 7 typed Vec3 groups: both translation fields / decoded base extent,
    # relative rotations / pi; unitless logscale + shear unchanged.
    unit=torch.stack((s,s.new_tensor(math.pi),s.new_tensor(1.),s.new_tensor(1.),s,s.new_tensor(math.pi),s.new_tensor(1.))).repeat_interleave(3)
    factor=torch.stack((importance,angular,angular,angular,importance,angular,angular),-1).repeat_interleave(3,dim=-1)
    depth=x.new_tensor(dep)/max(1,max(dep))
    ctx=torch.cat((b[:,:3]/s,p['translation'].float()/s,b[:,9:12],b[:,12:15],p['logscale'].float(),
        (piv-x.mean(0))/s,torch.stack((bone,mass,sub,depth,root.float(),amp.log()/5),-1)),-1)
    if not (ctx.shape==(j,C178) and factor.shape==(j,D178) and _finite(ctx) and _finite(factor)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return dict(context=ctx.clamp(-20,20),unit=unit,factor=factor,extent=s,parents=parents,
        factor_min=float(factor.min()),factor_max=float(factor.max()),subtree_mass_max=float(sub.max()))

class AxisRev178(nn.Module):
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
        self.layers=nn.ModuleList();self.indices=[]
        for k in range(6):
            a=[i for i in range(D178) if i%2==k%2];b=[i for i in range(D178) if i not in a]
            self.indices.append((a,b))
            m=nn.Sequential(nn.Linear(len(a)+C178,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2*len(b)))
            nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias);self.layers.append(m)
    def _couple(self,x,c,k,reverse):
        a,b=self.indices[k];r=self.layers[k](torch.cat((x[:,a],c),-1));log_s,shift=r.chunk(2,-1)
        log_s=.5*log_s.tanh();shift=2*shift.tanh()
        y=(x[:,b]-shift)*(-log_s).exp() if reverse else x[:,b]*log_s.exp()+shift
        return x.index_copy(1,torch.tensor(b,device=x.device),y),(-log_s if reverse else log_s).sum(-1)
    def encode(self,x,c):
        z=(x-self.mean)/self.std;ld=-self.std.log().sum().expand(len(z))
        for k in range(len(self.layers)):z,d=self._couple(z,c,k,False);ld=ld+d
        return z,ld
    def decode(self,z,c):
        for k in reversed(range(len(self.layers))):z,_=self._couple(z,c,k,True)
        return z*self.std+self.mean

def base_context179(base):
    x=base['out'].xyz[0].float();b=base['core']['bind_relation'].xyz.float();w=base['skin'].float()
    j=w.shape[1]
    if not (4<=j<=MAXJ179):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    ext=(x.amax(0)-x.amin(0)).norm().clamp_min(1e-5)
    c=torch.cat(((x-x.mean(0))/ext,(b-b.mean(0))/ext,w.topk(4,dim=-1).values,
        -(w*w.clamp_min(1e-12).log()).sum(-1,keepdim=True)/5,x.new_full((len(x),1),math.log(j)/6)),-1)
    if not (c.shape==(len(x),B179) and _finite(c)):raise ValueError("NATIVE_ADDRESS_CODEC_DOMAIN")
    return c.clamp(-20,20),ext

def mask179(count):return torch.arange(3,device=count.device)[None]<count[:,None]-1

def validate_support179(count,r,j):
    if count.dtype!=torch.long or r.dtype!=torch.long or count.ndim!=1:
        raise ValueError("NATIVE_ADDRESS_SUPPORT_DTYPE")
    active=torch.arange(4,device=r.device)[None]<count[:,None]
    if not (count.ndim==1 and r.shape==(len(count),4) and bool(((count>=1)&(count<=4)&(count<=j)).all())
        and bool((((r>=0)&(r<j))|~active).all()) and bool(((r[:,1:]>r[:,:-1])|~active[:,1:]).all())
        and bool(((r==0)|active).all())):raise ValueError('V179_INVALID_CANONICAL_SUPPORT')
    return active

def weight_encode179(w,count,kind):
    tail=torch.flip(torch.cumsum(torch.flip(w.double(),[-1]),-1),[-1])
    if kind=='STICK':u=w[:,:3]/tail[:,:3].clamp_min(1e-30)
    else:u=torch.atan2(tail[:,1:].clamp_min(0).sqrt(),w[:,:3].clamp_min(0).sqrt())/(math.pi/2)
    return (u*mask179(count)).float()

def weight_inverse179(u,count,kind):
    # All corrupted finite continuous codes map back to the simplex.
    if not _finite(u):raise ValueError('V179_NONFINITE_SIMPLEX_CODE')
    active=mask179(count);v=u.double().clamp(0,1)
    f=v if kind=='STICK' else torch.cos(v*math.pi/2).square()
    # At the final active slot consume all remaining probability.
    f=torch.where(active,f,torch.ones_like(f));remaining=torch.cumprod(1-f,dim=-1)
    w=torch.cat((f[:,:1],remaining[:,:1]*f[:,1:2],remaining[:,1:2]*f[:,2:3],remaining[:,2:3]),-1)
    return w/w.sum(-1,keepdim=True)

class SkinRev179(nn.Module):
    # Masked coupling; one-hot confidence and two-weight rows have
    # respectively zero and one active continuous degrees of freedom.
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(2+C179,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2)) for _ in range(6)])
        for l in self.layers:nn.init.zeros_(l[-1].weight);nn.init.zeros_(l[-1].bias)
    def couple(self,x,c,mask,k,reverse):
        i=k%3;other=[q for q in range(3) if q!=i];ss=self.layers[k](torch.cat((x[:,other],c),-1))
        a=.5*ss[:,0].tanh()*mask[:,i];b=2*ss[:,1].tanh()*mask[:,i]
        y=(x[:,i]-b)*(-a).exp() if reverse else x[:,i]*a.exp()+b
        return torch.stack([y if q==i else x[:,q] for q in range(3)],-1),(-a if reverse else a)
    def encode(self,x,c,mask):
        z=((x-self.mean)/self.std)*mask;ld=-(self.std.log()*mask).sum(-1)
        for k in range(6):z,d=self.couple(z,c,mask,k,False);ld+=d
        return z,ld
    def decode(self,z,c,mask):
        z=z*mask
        for k in reversed(range(6)):z,_=self.couple(z,c,mask,k,True)
        return (z*self.std+self.mean)*mask

def axis_order181(base):
    j=base['skin'].shape[1];o=torch.tensor(base['core']['material_order'],dtype=torch.long,device=base['skin'].device)
    require180(o.shape==(j,) and torch.equal(o.sort().values,torch.arange(j,device=o.device)),'AXIS_ORDER')
    return o

def graph_digest181(base):
    return digest_json(dict(order=list(base['core']['material_order']),parents=list(base['core']['parents']),
        raw_parents=list(base['report']['raw_parents'])))

def raw_to_local181(raw,count,base):
    j=base['skin'].shape[1]
    require180(raw.dtype==torch.long and count.dtype==torch.long and count.ndim==1 and
               bool(((count>=1)&(count<=4)&(count<=j)).all()),'RAW_SUPPORT_COUNT')
    active=torch.arange(4,device=raw.device)[None]<count[:,None]
    require180(raw.shape==(len(count),4) and bool((((raw>=0)&(raw<j))|~active).all()) and bool(((raw==0)|active).all()),'RAW_SUPPORT_RANGE')
    # Raw latent row IDs unique within active support, irrespective of sorted local rank.
    match=(raw[:,:,None]==raw[:,None,:]) & active[:,:,None] & active[:,None,:]
    require180(not bool((match&~torch.eye(4,dtype=torch.bool,device=raw.device)[None]).any()),'RAW_SUPPORT_DUPLICATE')
    order=axis_order181(base);inv=torch.empty_like(order);inv[order]=torch.arange(j,device=order.device)
    return inv[raw],active

def raw_weight_context181(base,bc,extent,count,r,raw):
    # Original rank is explicitly transmitted as conditioning coordinate,
    # but is NO longer authoritative for choosing the influenced joint.
    j=base['skin'].shape[1];validate_support179(count,r,j);ids,active=raw_to_local181(raw,count,base)
    w=base['skin'].gather(1,ids)
    d=(base['out'].xyz[0][:,None]-base['core']['joint_xyz'][ids]).norm(dim=-1)/extent
    slot=torch.stack((r.float()/max(j-1,1),w,d,active.float()),-1)*active[...,None]
    c=torch.cat((bc,slot.flatten(1),count.float()[:,None]/4),-1)
    require180(c.shape==(len(count),C179) and _finite(c),'RAW_CONTEXT')
    return c.clamp(-20,20)

def raw_skin181(base,count,raw,w):
    ids,active=raw_to_local181(raw,count,base);val=(w*active).float()
    require180(_finite(val) and bool((val>=0).all()) and bool((val.sum(-1)>0).all()),'RAW_SIMPLEX')
    return torch.zeros_like(base['skin']).scatter_add_(1,ids,val/val.sum(-1,keepdim=True))


def _normalization(mean,std,width):
    require180(mean.shape==std.shape==(width,) and _finite(mean) and _finite(std)
               and bool((std>0).all()),"NORMALIZATION")

class NativeResidualCodecV181(nn.Module):
    """One shared selected residual codec, separate from frozen V164 owners.

    Checkpoint-compatible component submodules; no independent actor module.
    Statistics are fit-only calibration; unit defaults are for fresh training
    and synthetic ABI tests, never permission to use a checkpoint.
    """
    def __init__(self,*,surface_mean,surface_std,axis_mean,axis_std,
                 skin_mean,skin_std,origin_mean,origin_std):
        super().__init__()
        for a,b,w in ((surface_mean,surface_std,3),(axis_mean,axis_std,21),
                      (skin_mean,skin_std,3),(origin_mean,origin_std,3)):
            _normalization(a,b,w)
        self.surface=Reversible177(surface_mean,surface_std)
        self.axis=AxisRev178(axis_mean,axis_std)
        self.mira=SkinRev179(skin_mean,skin_std)
        self.register_buffer("origin_mean",origin_mean.clone())
        self.register_buffer("origin_std",origin_std.clone())

    def check_normalization(self):
        for a,b,w in ((self.surface.mean,self.surface.std,3),
                      (self.axis.mean,self.axis.std,21),
                      (self.mira.mean,self.mira.std,3),
                      (self.origin_mean,self.origin_std,3)):
            _normalization(a,b,w)

def axis_target_v181(base,targets,ch):
    """Encoder only: targets already in decoded causal address order."""
    b=base["core"]["bind_relation"].parameters
    p=base["core"]["pose"];t=targets["bind_parameters"];q=targets["pose"]
    raw=torch.cat((t[:,:3]-b[:,:3],relative_rotation173(b[:,3:9],t[:,3:9]),
        t[:,9:12]-b[:,9:12],t[:,12:15]-b[:,12:15],
        q["translation"]-p["translation"],
        relative_rotation173(p["rotation6d"],q["rotation6d"]),
        q["logscale"]-p["logscale"]),-1)
    return raw/ch["unit"],(q["output_origin_offset"]-p["output_origin_offset"])[None]/ch["extent"]

def decode_axis_v181(base,codec,joint,origin,ch):
    c=base["core"];b=c["bind_relation"];p=c["pose"];j=len(c["parents"])
    require180(joint.shape==(j,21) and origin.shape==(1,3) and _finite(joint) and _finite(origin),"AXIS_CODE")
    raw=codec.axis.decode(joint,ch["context"])*ch["unit"]
    off=((origin*codec.origin_std+codec.origin_mean)*ch["extent"])[0]
    require180(_finite(raw) and _finite(off),"AXIS_NONFINITE")
    bp=torch.cat((b.parameters[:,:3]+raw[:,:3],
        compose_rotation173(b.parameters[:,3:9],raw[:,3:6]),
        b.parameters[:,9:12]+raw[:,6:9],b.parameters[:,12:15]+raw[:,9:12]),-1)
    pp=dict(translation=p["translation"]+raw[:,12:15],
        rotation6d=compose_rotation173(p["rotation6d"],raw[:,15:18]),
        logscale=p["logscale"]+raw[:,18:21],
        output_origin_offset=p["output_origin_offset"]+off)
    bind=NativeMaterialBindRelationV1(b.xyz,bp)
    return dict(bind=bind,pose=pp,inverse=bind.inverse_bind(),parents=c["parents"])

def support_target_v181(w,base):
    """K4 capability court. No silent truncation or source reassignment."""
    n,j=base["skin"].shape
    require180(w.shape==(n,j) and _finite(w) and bool((w>=0).all())
        and torch.allclose(w.sum(-1),torch.ones_like(w[:,0]),atol=1e-6,rtol=0),"SOURCE_SIMPLEX")
    count=(w>0).sum(-1).long()
    require180(bool(((count>=1)&(count<=4)).all()),"SOURCE_TOP_K_CAPABILITY_HOLD")
    bank=rank_bank173(base)["hybrid"]
    ranked=w.gather(1,bank)
    rank=torch.arange(j,device=w.device)[None].expand(n,j)
    r=torch.where(ranked>0,rank,j).sort(-1).values[:,:4]
    active=torch.arange(4,device=w.device)[None]<count[:,None]
    r=torch.where(active,r,torch.zeros_like(r))
    v=ranked.gather(1,r)*active
    v=v.double()/v.double().sum(-1,keepdim=True)
    raw=torch.where(active,axis_order181(base)[bank.gather(1,r)],torch.zeros_like(r))
    return count,r,raw,v

@torch.no_grad()
def encode_residual_v181(base,codec,targets):
    """Source permitted here only; targets already record/action-addressed."""
    codec.check_normalization()
    ac=axis_chart178(base)
    q,o=axis_target_v181(base,targets,ac)
    jcode,_=codec.axis.encode(q,ac["context"])
    ocode=(o-codec.origin_mean)/codec.origin_std
    ax=decode_axis_v181(base,codec,jcode,ocode,ac)
    bc,extent=base_context179(base)
    count,r,raw,w=support_target_v181(targets["skin"],base)
    wc=raw_weight_context181(base,bc,extent,count,r,raw)
    mask=mask179(count)
    code,_=codec.mira.encode(weight_encode179(w,count,"SPHERE"),wc,mask)
    sk=raw_skin181(base,count,raw,weight_inverse179(codec.mira.decode(code,wc,mask),count,"SPHERE"))
    chart=chart_action177(base,ax,sk)
    bind=targets["bind_xyz"]
    require180(bind.shape==chart["base"].shape and _finite(bind),"SOURCE_BIND")
    geom,_=codec.surface.encode(chart_encode177(bind,chart,"ACTION"),chart["context"])
    return dict(axis_order=axis_order181(base),graph_sha256=graph_digest181(base),
                count=count,r=r,raw=raw,weight=code,axis_code=jcode,
                origin_code=ocode,geometry_code=geom)

@torch.no_grad()
def decode_residual_v181(base,codec,ext):
    """Target-free one-bind-surface replay; rank is conditioning only."""
    codec.check_normalization()
    n,j=base["skin"].shape
    require180(set(ext)=={"axis_order","graph_sha256","count","r","raw","weight",
                         "axis_code","origin_code","geometry_code"},"RESIDUAL_FIELDS")
    require180(torch.equal(axis_order181(base),ext["axis_order"]) and
               graph_digest181(base)==ext["graph_sha256"],"AXIS_GRAPH_DRIFT")
    count,r,raw=ext["count"],ext["r"],ext["raw"]
    require180(count.shape==(n,) and ext["weight"].shape==(n,3) and
               ext["geometry_code"].shape==(n,3),"RESIDUAL_CARDINALITY")
    weight=ext["weight"];mask=mask179(count)
    require180(_finite(weight) and _finite(ext["geometry_code"]) and
               bool((weight[~mask]==0).all()),"RESIDUAL_CODE")
    ac=axis_chart178(base)
    ax=decode_axis_v181(base,codec,ext["axis_code"],ext["origin_code"],ac)
    bc,extent=base_context179(base)
    wc=raw_weight_context181(base,bc,extent,count,r,raw)
    w=weight_inverse179(codec.mira.decode(weight,wc,mask),count,"SPHERE")
    sk=raw_skin181(base,count,raw,w)
    chart=chart_action177(base,ax,sk)
    bx=chart_decode177(codec.surface.decode(ext["geometry_code"],chart["context"]),chart,"ACTION")
    return replay_bind177(ax,sk,bx)
