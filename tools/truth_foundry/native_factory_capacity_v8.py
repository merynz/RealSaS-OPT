"""Source-measured capacity preflight; no GPU or learning qualification."""
import torch
from models.rss_vnext.humanoid_skin_capacity_v1 import MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
from models.rss_vnext.material_record_address_v1 import native_material_record_targets_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1


@torch.no_grad()
def measure_native_actor_capacity_v8(*,vertices,faces,skin,sequence_events,domain,cfg,
                                    max_replay_faces,max_steps_per_owner,surface_mass_vertices=None):
    if (vertices.ndim!=2 or vertices.shape[-1]!=3 or len(vertices)<3
            or skin.ndim!=2 or len(skin)!=len(vertices) or skin.shape[1]<1
            or faces.ndim!=2 or faces.shape[-1]!=3 or not len(faces)
            or type(sequence_events) is not int or sequence_events<1
            or any(type(n) is not int or n<1 for n in (max_replay_faces,max_steps_per_owner))):
        raise ValueError("FACTORY_CAPACITY_INPUT_DOMAIN")
    v,j=skin.shape;f=len(faces)
    target=native_material_record_targets_v1(vertices,faces,policy=domain.record_codec.policy)
    p=len(target.record_cells);b=domain.record_codec.policy.max_vertices
    k=cfg.skin_max_influences
    if type(k) is not int or k<1:raise ValueError("FACTORY_CAPACITY_SKIN_K")
    max_support=0;discarded=[]
    mass_xyz=vertices if surface_mass_vertices is None else surface_mass_vertices
    if mass_xyz.shape!=vertices.shape:raise ValueError("FACTORY_CAPACITY_MASS_ADDRESS")
    mass=tessa_vertex_surface_mass_v1(mass_xyz[None],faces)[0].double()
    # The best K-sparse simplex approximation has TV >= omitted top-K mass.
    for x in skin.split(1024):
        if (not bool(torch.isfinite(x).all()) or bool((x<0).any())
                or not torch.allclose(x.sum(-1),torch.ones_like(x[:,0]),atol=1e-4,rtol=0.)):
            raise ValueError("FACTORY_CAPACITY_SKIN_DOMAIN")
        max_support=max(max_support,int((x>0).sum(-1).max()))
        discarded.append((x.double().sum(-1)-x.topk(min(k,j),dim=-1).values.double().sum(-1)).clamp_min(0))
    omitted=torch.cat(discarded)
    limits=dict(vertex_rows=domain.vertex_cap,joint_rows=domain.joint_cap,
        record_rows=domain.flow.record_cap,skin_pairs=MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS,
        native_influences=12,axis_events=cfg.control_max_seq,axis_joint_pointers=cfg.control_max_pointer_entities,
        owner_faces=max_steps_per_owner,replay_faces=max_replay_faces)
    values=dict(vertex_rows=v,joint_rows=j,record_rows=p,skin_pairs=v*j,native_influences=max_support,
        axis_events=sequence_events,axis_joint_pointers=j,owner_faces=int(target.owner_offsets.diff().max()),
        replay_faces=f)
    return dict(schema="BUSTED.NativeActorCapacity.v8.1",
        budgets={n:dict(actual=values[n],limit=cap,headroom=cap-values[n],
                       within_limit=values[n]<=cap) for n,cap in limits.items()},
        record_padded_slots=p*b,cross_record_faces=int(target.cross_record.sum()),
        one_dense_skin_fp32_bytes=v*j*4,one_geodesic_fp64_bytes=v*j*8,
        skin_decoder_max_influences=k,minimum_topk_surface_tv=float((mass*omitted).sum()),
        max_vertex_omitted_mass=float(omitted.max()),
        exact_native_skin_support_representable=max_support<=k,
        all_listed_bounds_satisfied=all(values[n]<=c for n,c in limits.items()),
        gpu_throughput_qualified=False,training_admission=False)
