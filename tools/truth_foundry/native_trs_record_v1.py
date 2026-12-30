"""Read the pinned F00/TRS record into native teacher-side tensors.

This is a consistency/transport court, not source rights or anatomical
authority. No topology, skin normalization, nearest match or role inference.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_bind_parameter_v1 import inverse_bind_from_parameters_v1
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_supervision_candidate_v1 import _replay

_FLOATS=("bind_vertices","bind_parameters","inverse_bind","reference_xyz","posed_xyz",
         "weights","output_origin_offset","node_scale","input_scale","replay_error",
         "translation","rotation6d","logscale")
_INTS=("faces","native_vertex_rows","native_face_ids","primitive_owner","indptr",
       "columns","node_ids","parents")
_FIELDS=set(_FLOATS+_INTS)


def _need(ok, reason):
    if not ok:
        raise ValueError("FACTORY_NATIVE_TRS_RECORD_"+reason)


@dataclass(frozen=True)
class NativeTRSRecordV1:
    candidate_sha256: str
    source_asset_sha256: str
    source_candidate_sha256: str
    array_hashes: Mapping
    state_ids: tuple
    parents: tuple
    node_ids: tuple
    arrays: Mapping
    reference_state_index: int = 0
    terminal_projection_sha256: str | None = None

    @property
    def reference_state_id(self):
        return self.state_ids[self.reference_state_index]

    @property
    def motion_state_ids(self):
        """Only independently sampled authored states outside the reference.

        The source default is always retained for audit, not a clip command.
        The selected authored reference is already supervised by the reference
        objective and must not leak into a pose holdout.
        """
        return tuple(k for k in self.state_ids[1:] if k!=self.reference_state_id)

    def reference_targets(self, *, device=None):
        """Use the exact pinned reference row, never assume default==reference."""
        a=self.arrays
        _need(all(array_digest_v1(v)==self.array_hashes[k] for k,v in a.items()),"ARRAY_PIN")
        t=lambda k: torch.from_numpy(a[k].copy()).to(device=device)
        with torch.no_grad():
            pose={k:torch.from_numpy(a[k][self.reference_state_index].copy()).to(device=device)
                  for k in ("translation","rotation6d","logscale")}
            offset=t("output_origin_offset")
            joints=native_local_trs_worlds_v1(self.parents,**pose)[:,:3,3]+offset
            # Preserve the actual source coefficients and source action order.
            # Dense conversion only at the current model's indexed skin ABI.
            n=len(a["bind_vertices"]);j=len(self.parents)
            from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
            qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=j)
            dense=torch.zeros((n,j),device=device,dtype=torch.float64)
            rows=torch.repeat_interleave(torch.arange(n,device=device),
                                        t("indptr").diff())
            dense.index_put_((rows,t("columns")),t("weights"),accumulate=False)
            return dict(bind_xyz=t("bind_vertices"),bind_parameters=t("bind_parameters"),
                reference_xyz=t("reference_xyz"),reference_joints=joints,
                skin=dense,parents=self.parents,node_ids=self.node_ids,
                faces=t("faces"),reference_pose={**pose,"output_origin_offset":offset,
                    "reference_xyz":t("reference_xyz")},teacher_admission=False)


    def authored_targets(self,state_ids,*,device=None):
        """Transfer only sampled non-reference authored commands, at most eight."""
        _need(type(state_ids) is tuple and 1<=len(state_ids)<=8
              and len(set(state_ids))==len(state_ids)
              and all(k in self.motion_state_ids for k in state_ids),"AUTHORED_STATE_ADDRESS")
        a=self.arrays
        keys=("translation","rotation6d","logscale","posed_xyz")
        _need(all(array_digest_v1(a[k])==self.array_hashes[k] for k in keys),"ARRAY_PIN")
        ids=[self.state_ids.index(k) for k in state_ids]
        t=lambda k:torch.from_numpy(a[k][ids].copy()).to(device=device)
        return dict(state_ids=state_ids,local_trs={k:t(k) for k in keys[:-1]},
                    posed_xyz=t("posed_xyz"),teacher_admission=False)


def read_native_trs_record_v1(identity,arrays,*,expected_candidate_sha256):
    """Verify the exact serialized binder record, including FP64 replay.

    The externally supplied candidate digest pins every array and graph.
    An internally consistent fabricated record is not training authority.
    """
    _need(isinstance(identity,Mapping) and isinstance(arrays,Mapping),"TYPE")
    schema=identity.get("schema")
    _need(schema in ("BUSTED.NativeTRSSupervisionCandidate.v1","BUSTED.NativeTRSSupervisionCandidate.v2")
          and digest_json(identity)==expected_candidate_sha256
          and all(identity.get(k) is False for k in
                  ("reference_frame_qualified","source_rights_qualified","teacher_admission"))
          and identity.get("sampled_replay_within_existing_reference_tolerance") is True,"IDENTITY")
    _need(set(arrays)==_FIELDS and set(identity.get("arrays",{}))==_FIELDS,"FIELDS")
    a={k:np.asarray(arrays[k]) for k in _FIELDS}
    _need(all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() for k in _FLOATS)
          and all(a[k].dtype==np.int64 for k in _INTS)
          and all(array_digest_v1(v)==identity["arrays"][k] for k,v in a.items()),"ARRAY_PIN")
    x,f,ip,cols,w=(a[k] for k in ("bind_vertices","faces","indptr","columns","weights"))
    n=len(x);j=len(a["node_ids"]);s=len(identity["state_ids"])
    _need(3<=n<=262144 and 1<=j<=16384 and 1<=s<=4096 and x.shape==(n,3)
          and f.ndim==2 and f.shape[1]==3 and 0<len(f)<=524288
          and np.all(f>=0) and np.all(f<n)
          and np.all(f[:,0]!=f[:,1]) and np.all(f[:,1]!=f[:,2]) and np.all(f[:,0]!=f[:,2])
          and np.array_equal(a["native_vertex_rows"],np.arange(n))
          and np.array_equal(a["native_face_ids"],np.arange(len(f)))
          and a["primitive_owner"].shape==(len(f),) and np.all(a["primitive_owner"]>=0),"NATIVE_ADDRESS")
    _need(ip.shape==(n+1,) and ip[0]==0 and ip[-1]==len(cols)==len(w)
          and np.all(np.diff(ip)>0) and cols.ndim==w.ndim==1
          and np.all(cols>=0) and np.all(cols<j) and np.all(w>0)
          and np.max(abs(np.add.reduceat(w,ip[:-1])-1))<=1e-5,"CSR")
    rows=np.repeat(np.arange(n,dtype=np.int64),np.diff(ip))
    # Parent-first permutation need not keep sorted CSR column order.
    _need(len(np.unique(rows*j+cols))==len(cols),"CSR_DUPLICATE")
    p=tuple(a["parents"].tolist());nodes=tuple(a["node_ids"].tolist())
    g=identity["source_graph"]
    _need(a["parents"].shape==(j,) and a["node_ids"].shape==(j,)
          and len(set(nodes))==j and all(k>=0 for k in nodes)
          and all(-1<=k<i for i,k in enumerate(p))
          and list(nodes)==g["axis_nodes"] and list(p)==g["axis_parents"]
          and len(g["source_palette"])==len(g["palette_to_axis"])==j
          and sorted(g["palette_to_axis"])==list(range(j))
          and all(nodes[k]==node for node,k in zip(g["source_palette"],g["palette_to_axis"])),"GRAPH")
    ids=tuple(identity["state_ids"])
    _need(ids[0]=="default" and len(set(ids))==s and all(type(k) is str and k for k in ids),"STATE_ADDRESS")
    selected_fields={"reference_state_id","reference_state_index",
        "reference_state_evidence_sha256","selected_source_world_sha256",
        "selected_independent_xyz_sha256"}
    if schema=="BUSTED.NativeTRSSupervisionCandidate.v1":
        _need(not selected_fields.intersection(identity),"REFERENCE_STATE_ADDRESS")
        ri=0
    else:
        ri=identity.get("reference_state_index")
        _need(selected_fields.issubset(identity) and type(ri) is int and 0<ri<s
              and identity["reference_state_id"]==ids[ri]
              and all(type(identity[k]) is str and len(identity[k])==64
                      and all(c in "0123456789abcdef" for c in identity[k])
                      for k in ("reference_state_evidence_sha256",
                                "selected_source_world_sha256","selected_independent_xyz_sha256")),
              "REFERENCE_STATE_ADDRESS")
    shapes=dict(bind_parameters=(j,15),inverse_bind=(j,4,4),reference_xyz=(n,3),
        posed_xyz=(s,n,3),output_origin_offset=(3,),node_scale=(j,),input_scale=(),
        replay_error=(s,2),translation=(s,j,3),rotation6d=(s,j,6),logscale=(s,j,3))
    _need(all(a[k].shape==v for k,v in shapes.items()) and np.all(a["node_scale"]>0)
          and float(a["input_scale"])>0 and np.array_equal(a["posed_xyz"][ri],a["reference_xyz"])
          and np.all(a["replay_error"]>=0) and float(a["replay_error"].max())<=2e-5
          and float(a["replay_error"][:,0].max())==identity["max_fp64_error"]
          and float(a["replay_error"][:,1].max())==identity["max_fp32_error"],"TARGET_DOMAIN")
    with torch.no_grad():
        b=inverse_bind_from_parameters_v1(torch.from_numpy(a["bind_parameters"]))
        _need(np.allclose(b.numpy(),a["inverse_bind"],atol=1e-9,rtol=1e-9),"INVERSE_BIND")
        worlds=native_local_trs_worlds_v1(p,**{k:torch.from_numpy(a[k])
              for k in ("translation","rotation6d","logscale")})
        m=(worlds@b).numpy()
        for k in range(s):
            y=_replay(x,rows,cols,w,m[k],a["output_origin_offset"])
            _need(float(np.linalg.norm(y-a["posed_xyz"][k],axis=1).max())<=2e-5,"INDEPENDENT_XYZ_REPLAY")
    terminal_projection_sha256=identity.get("terminal_projection_sha256")
    _need(terminal_projection_sha256 is None or
          (type(terminal_projection_sha256) is str and len(terminal_projection_sha256)==64
           and all(c in "0123456789abcdef" for c in terminal_projection_sha256)
           and identity.get("candidate_kind")=="EXPLICIT_TERMINAL_DEFORMATION_VIEW_CANDIDATE"),
          "TERMINAL_PROJECTION_IDENTITY")
    # Keep an owned read-only snapshot. Callers cannot mutate input arrays
    # through the returned record; teacher receipts must bind any later casts.
    from types import MappingProxyType
    a={k:np.array(v,copy=True) for k,v in a.items()}
    for v in a.values():v.setflags(write=False)
    return NativeTRSRecordV1(expected_candidate_sha256,identity["source_asset_sha256"],
        identity["source_candidate_sha256"],MappingProxyType(dict(identity["arrays"])),ids,p,nodes,
        MappingProxyType(a),ri,terminal_projection_sha256)


def verify_native_trs_source_join_v1(raw_candidate, record, *, terminal_projection=None):
    """Exact F00 parent/address/chart join shared by native source channels.

    Does not qualify the record, source rights, carrier or any optional target.
    In particular a numerical scale match alone cannot substitute for the
    exact raw identity and all native address/skin fields.
    """
    from .native_source_gauge_v8 import _valid
    from .native_palette_graph_v8 import project_native_palette_graph_v8
    _need(type(record) is NativeTRSRecordV1,"RECORD_REQUIRED")
    a,i=_valid(raw_candidate);z=record.arrays
    _need(raw_candidate["candidate_sha256"]==record.source_candidate_sha256
          and i["source_asset_sha256"]==record.source_asset_sha256
          and all(array_digest_v1(v)==record.array_hashes[k] for k,v in z.items())
          and a["support"].all(),"F00_PIN")
    if terminal_projection is None:
        _need(record.terminal_projection_sha256 is None,"EXPLICIT_TERMINAL_PROJECTION_REQUIRED")
        g=project_native_palette_graph_v8(a["parent_ids"],a["palette_node_ids"],list(record.node_ids))
        mapped=np.asarray(g["palette_to_axis"])[a["columns"]]
    else:
        from .native_terminal_deformation_projection_candidate_v1 import verify_native_terminal_deformation_projection_candidate_v1
        _need(type(terminal_projection) is tuple and len(terminal_projection)==2,"PROJECTION_ARGUMENT")
        projection,pin=terminal_projection
        _need(record.terminal_projection_sha256==pin,"TERMINAL_RECORD_PROJECTION_PIN")
        evidence=verify_native_terminal_deformation_projection_candidate_v1(raw_candidate,projection,
            expected_projection_sha256=pin)["identity"]
        g=project_native_palette_graph_v8(a["parent_ids"],np.asarray(evidence["deformation_palette"],np.int64),
            list(record.node_ids))
        axis_index={n:k for k,n in enumerate(record.node_ids)}
        full_map=np.asarray([axis_index.get(int(n),-1) for n in a["palette_node_ids"]],np.int64)
        mapped=full_map[a["columns"]]
        _need(np.all(mapped>=0),"EXCLUDED_DEFORMATION_ENTRY")
        g={**g,"terminal_projection_sha256":pin,
           "original_source_graph":evidence["source_graph"],
           "structural_only_native_nodes":evidence["excluded_native_nodes"]}
    _need(tuple(g["axis_parents"])==record.parents
          and np.array_equal(mapped,z["columns"])
          and all(np.array_equal(a[k],z[k]) for k in
                  ("faces","native_vertex_rows","native_face_ids","primitive_owner","indptr","weights"))
          and np.array_equal(a["bind_vertices"].astype(np.float64)*float(z["input_scale"]),z["bind_vertices"]),
          "F00_ADDRESS_OR_CHART")
    return a,i,z,g


def prepare_native_trs_encoder_payload_v1(raw_candidate, record, *,
        carrier_layer_ids, carrier_component_ids, carrier_layer_namespace_sha256,
        sample_face_ids, sample_barycentric, sample_mask):
    """Existing full reviewed carrier path; no change to its authority."""
    return _prepare_native_trs_payload_v1(raw_candidate,record,
        carrier_layer_ids=carrier_layer_ids,carrier_component_ids=carrier_component_ids,
        carrier_layer_namespace_sha256=carrier_layer_namespace_sha256,
        sample_face_ids=sample_face_ids,sample_barycentric=sample_barycentric,
        sample_mask=sample_mask,geometry_candidate=False)


def prepare_native_trs_geometry_payload_v1(raw_candidate, record, *,
        sample_face_ids,sample_barycentric,sample_mask,terminal_projection=None):
    """Candidate-only structural route. Derive raw connectivity; no layer labels."""
    return _prepare_native_trs_payload_v1(raw_candidate,record,
        carrier_layer_ids=None,carrier_component_ids=None,carrier_layer_namespace_sha256=None,
        sample_face_ids=sample_face_ids,sample_barycentric=sample_barycentric,
        sample_mask=sample_mask,geometry_candidate=True,terminal_projection=terminal_projection)


def _prepare_native_trs_payload_v1(raw_candidate, record, *,
        carrier_layer_ids,carrier_component_ids,carrier_layer_namespace_sha256,
        sample_face_ids,sample_barycentric,sample_mask,geometry_candidate,terminal_projection=None):
    """Join the raw F00 owner and verified chart record on original addresses.

    The two witness types are deliberately disjoint. The structural candidate
    supplies no semantic target. Both paths share the existing exact chart,
    skin cast and dense model replay checks. Neither issues teacher admission.
    """
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,NativeFaceGeometryCandidateV1
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    _need(terminal_projection is None or geometry_candidate,"PROJECTION_GEOMETRY_ONLY")
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record,terminal_projection=terminal_projection)
    n=len(z["bind_vertices"]);m=len(z["faces"]);j=len(record.parents)
    qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=j)
    sf=np.asarray(sample_face_ids);b=np.asarray(sample_barycentric);mask=np.asarray(sample_mask)
    _need(sf.ndim==1 and len(sf)>0 and sf.dtype.kind in "iu" and np.all((sf>=0)&(sf<m))
          and b.shape==(len(sf),3) and b.dtype.kind=="f" and np.isfinite(b).all()
          and mask.shape==sf.shape and mask.dtype==np.bool_ and mask.any(),"CARRIER_REVIEW_DOMAIN")
    if geometry_candidate:
        from .native_carrier_review_v1 import raw_face_components_v1
        _need(np.array_equal(a["native_face_ids"],np.arange(m))
              and np.array_equal(a["native_vertex_rows"],np.arange(n)),"GEOMETRY_ADDRESS_DOMAIN")
        c=raw_face_components_v1(a["faces"],n)
    else:
        l=np.asarray(carrier_layer_ids);c=np.asarray(carrier_component_ids)
        ns=carrier_layer_namespace_sha256
        _need(type(ns) is str and len(ns)==64 and all(k in "0123456789abcdef" for k in ns)
              and l.shape==c.shape==(m,) and l.dtype.kind in "iu" and c.dtype.kind in "iu"
              and np.all(l>=0) and np.all(c>=0),"CARRIER_REVIEW_DOMAIN")
    t=record.reference_targets()
    x=t["bind_xyz"].float()
    w=t["skin"].float()
    _need(bool(torch.isfinite(x).all()) and bool(torch.equal(w>0,t["skin"]>0))
          and float((w.double()-t["skin"]).abs().max())<=1e-7,"FP32_CAST")
    component=torch.from_numpy(c.astype(np.int64))
    sample_ids=torch.from_numpy(sf.astype(np.int64));bary=torch.from_numpy(b.astype(np.float32))
    if geometry_candidate:
        witness=NativeFaceGeometryCandidateV1(x,t["faces"],component,sample_ids,bary,
            record.source_asset_sha256,record.source_candidate_sha256)
        witness.replay_geometry_v1()
    else:
        witness=NativeFaceLayerSamplesV1(x,t["faces"],torch.from_numpy(l.astype(np.int64)),
            component,sample_ids,bary,record.source_asset_sha256,ns)
        witness.replay()
    # Recheck the actual dense model ABI, not just the sparse binder.
    from models.rss_vnext.material_record_pose_v1 import native_trs_replay_candidate_v1
    from models.rss_vnext.native_bind_parameter_v1 import inverse_bind_from_parameters_v1
    pose=t["reference_pose"]
    with torch.no_grad():
        y=native_trs_replay_candidate_v1(x,w,parents=record.parents,
            translation=pose["translation"].float(),rotation6d=pose["rotation6d"].float(),
            logscale=pose["logscale"].float(),
            inverse_bind=inverse_bind_from_parameters_v1(t["bind_parameters"].float()),
            output_origin_offset=pose["output_origin_offset"].float())
        dense_error=float((y.double()-t["reference_xyz"]).norm(dim=-1).max())
    _need(np.isfinite(dense_error) and dense_error<=2e-5,"MODEL_DENSE_REFERENCE_REPLAY")
    return dict(witness=witness,skin=w,reference=t,graph=g,
        max_model_dense_reference_error=dense_error,
        sample_mask=torch.from_numpy(mask.copy()),binder_sha256=record.candidate_sha256,
        source_candidate_sha256=record.source_candidate_sha256,teacher_admission=False)
