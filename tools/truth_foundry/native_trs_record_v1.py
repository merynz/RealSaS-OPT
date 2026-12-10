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
    state_ids: tuple
    parents: tuple
    node_ids: tuple
    arrays: Mapping

    def reference_targets(self, *, device=None):
        """Default state only; reference identity is explicit, not arbitrary."""
        a=self.arrays
        t=lambda k: torch.from_numpy(a[k].copy()).to(device=device)
        with torch.no_grad():
            pose={k:t(k)[0] for k in ("translation","rotation6d","logscale")}
            offset=t("output_origin_offset")
            joints=native_local_trs_worlds_v1(self.parents,**pose)[:,:3,3]+offset
            # Preserve the actual source coefficients and source action order.
            # Dense conversion only at the current model's indexed skin ABI.
            n=len(a["bind_vertices"]);j=len(self.parents)
            dense=torch.zeros((n,j),device=device,dtype=torch.float64)
            rows=torch.repeat_interleave(torch.arange(n,device=device),
                                        t("indptr").diff())
            dense.index_put_((rows,t("columns")),t("weights"),accumulate=False)
            return dict(bind_xyz=t("bind_vertices"),bind_parameters=t("bind_parameters"),
                reference_xyz=t("reference_xyz"),reference_joints=joints,
                skin=dense,parents=self.parents,node_ids=self.node_ids,
                faces=t("faces"),reference_pose={**pose,"output_origin_offset":offset,
                    "reference_xyz":t("reference_xyz")},teacher_admission=False)


def read_native_trs_record_v1(identity,arrays,*,expected_candidate_sha256):
    """Verify the exact serialized binder record, including FP64 replay.

    The externally supplied candidate digest pins every array and graph.
    An internally consistent fabricated record is not training authority.
    """
    _need(isinstance(identity,Mapping) and isinstance(arrays,Mapping),"TYPE")
    _need(identity.get("schema")=="BUSTED.NativeTRSSupervisionCandidate.v1"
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
    shapes=dict(bind_parameters=(j,15),inverse_bind=(j,4,4),reference_xyz=(n,3),
        posed_xyz=(s,n,3),output_origin_offset=(3,),node_scale=(j,),input_scale=(),
        replay_error=(s,2),translation=(s,j,3),rotation6d=(s,j,6),logscale=(s,j,3))
    _need(all(a[k].shape==v for k,v in shapes.items()) and np.all(a["node_scale"]>0)
          and float(a["input_scale"])>0 and np.array_equal(a["posed_xyz"][0],a["reference_xyz"])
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
    # Keep an owned read-only snapshot. Callers cannot mutate input arrays
    # through the returned record; teacher receipts must bind any later casts.
    from types import MappingProxyType
    a={k:np.array(v,copy=True) for k,v in a.items()}
    for v in a.values():v.setflags(write=False)
    return NativeTRSRecordV1(expected_candidate_sha256,identity["source_asset_sha256"],ids,p,nodes,
                             MappingProxyType(a))
