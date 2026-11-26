from __future__ import annotations

"""Pieta real-data single-step CUDA architecture *smoke*, never overfit FIT.

Only observed two RGBA + source-declared camera metadata enter IRIS H(x).
The native source face graph is deliberately teacher-forced into the geometry
candidate; source JOINT/FRAME input uses authentic glTF world matrices. This
is NOT a teacher-free inference/product test, nor a valid M* correspondence
for learned surfaces. There is exactly ONE optimizer step, no epoch loop.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
import tempfile
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.unified_character_model import (
    RSSvNextUnifiedCharacterModel, RSSvNextFrozenDINOv2,
)
from models.rss_vnext.tessa_seeded_surface_v1 import build_tessa_seeded_surface_v1
from models.rss_vnext.mira_sparse_source_fsq_v1 import sparse_source_ste_fsq_tokens_v1
from models.rss_vnext.pieta_source_mira_decoder_court_v1 import load_pieta_v4_sparse_source
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, RigProgramEventV6, RigTokenKindV6,
)

SCHEMA = "BUSTED.PietaUnifiedGPUArchitectureSmoke.v6"
SOURCE_ID = "SK190"
ONE_COMPONENT = 3  # 3242 authentic vertices / 3949 authentic source faces
MIN_GPU_TOTAL_GIB = 38.0  # A100-40GB *candidate*; true peak is measured by the smoke


def _sha_file(path: Path) -> str:
    h=sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def _img_rgba(payload: bytes) -> torch.Tensor:
    with Image.open(BytesIO(payload)) as im:
        x = np.asarray(im.convert('RGBA'),dtype=np.uint8).copy()
    if x.shape != (384,384,4):
        raise RuntimeError("PIETA_GPU_SOURCE_RGBA_DIMENSION_DRIFT")
    return torch.from_numpy(x).permute(2,0,1).to(torch.float32).div_(255.)


def _inputs(inference_zip: Path, device: torch.device):
    with zipfile.ZipFile(inference_zip) as z:
        names=set(z.namelist())
        if names!={"front.png","back.png","observations.json","sha256.json"}:
            raise RuntimeError("PIETA_GPU_2VIEW_FORWARD_ALLOWLIST_DRIFT")
        hashes=json.loads(z.read("sha256.json"))
        for filename in ("front.png", "back.png", "observations.json"):
            if sha256(z.read(filename)).hexdigest()!=hashes.get(filename):
                raise RuntimeError("PIETA_GPU_OBSERVED_IMAGE_SHA256_DRIFT:"+filename)
        obs=json.loads(z.read("observations.json"))
        if (obs.get("source_id")!=SOURCE_ID
            or obs.get("observed_views")!=["front","back"]
            or obs.get("teacher_fields_allowed_in_model_forward")!=[]):
            raise RuntimeError("PIETA_GPU_2VIEW_CONTRACT_DRIFT")
        views=obs.get("views")
        if (not isinstance(views,list) or len(views)!=2
            or [row.get("name") if isinstance(row,dict) else None for row in views]
               != ["front","back"]):
            raise RuntimeError("PIETA_GPU_EXACT_TWO_OBSERVED_VIEW_ROWS_REQUIRED")
        images=[];cameras=[]
        for row in views:
            name=row["name"]
            if name not in ("front","back") or row["filename"]!=name+".png":
                raise RuntimeError("PIETA_GPU_VIEW_ADDRESS_DRIFT")
            images.append(_img_rgba(z.read(row["filename"])))
            camera=row["camera"]
            cameras.append(np.asarray(
                camera["eye"]+camera["right"]+camera["up"]+
                camera["forward"]+[float(camera["ortho_scale"])],
                dtype=np.float32,
            ))
        if not all(c.size==13 and np.isfinite(c).all() for c in cameras):
            raise RuntimeError("PIETA_GPU_DIAGNOSTIC_CAMERA_DOMAIN")
        return (torch.stack(images)[None].to(device),
                torch.from_numpy(np.stack(cameras))[None].to(device))


def _source_teacher_arrays(source, component: int, tensor_archive: Path):
    with np.load(tensor_archive,allow_pickle=False) as z:
        v0,v1=map(int,z["source_component_vertex_offsets_i32"][component])
        f0,f1=map(int,z["source_component_face_offsets_i32"][component])
        faces=z["source_faces_i32"][f0:f1].astype(np.int64)-v0
        indices=z["source_joint_indices_4_i32"][v0:v1].astype(np.int64)
        weights=z["source_skin_weights_4_f32"][v0:v1].astype(np.float32)
        xyz=z["source_rest_xyz_f32"][v0:v1].astype(np.float32)
        source_nodes=z["source_skin_joint_node_ids_i32"].copy()
    if (not (np.array_equal(source_nodes,source.joint_node_ids)
            and len(xyz)==3242 and len(faces)==3949
            and faces.min()>=0 and faces.max()<len(xyz)
            and indices.min()>=0 and indices.max()<len(source_nodes)
            and np.allclose(weights.sum(-1),1.,atol=1.e-6,rtol=0))):
        raise RuntimeError("PIETA_GPU_NATIVE_COMPONENT_OR_RIG_ADDRESS_DRIFT")
    return xyz,faces,indices,weights,v0,v1


def _verify_source_truth_crosswalk(source, truth_zip: Path, component: int, xyz, faces, idx, w):
    """Exact independent source-native arrays, not student correspondence."""
    with zipfile.ZipFile(truth_zip) as z:
        with np.load(BytesIO(z.read("surface/source_rest_pose.npz")),allow_pickle=False) as native:
            rest = native["source_rest_world_canonical_zup"]
        with np.load(BytesIO(z.read("surface/source_surface.npz")),allow_pickle=False) as native:
            name="n00013_p000"
            check=(
                np.array_equal(faces,native[name+"_triangles"]),
                np.array_equal(idx,native[name+"_skin_joints_local"]),
                np.array_equal(w,native[name+"_skin_weights"]),
                np.array_equal(source.joint_node_ids,native["skin_000_joint_nodes"]),
            )
    if (component!=3 or not np.array_equal(source.rest,rest)
            or not all(check)):
        raise RuntimeError("PIETA_GPU_INDEPENDENT_SOURCE_TRUTH_CROSSWALK_DRIFT")
    return True


def _source_joint_program(source, v3_joint_npz: Path, truth_zip: Path,
                          config, device):
    with np.load(v3_joint_npz,allow_pickle=False) as j3:
        nodes=j3["source_skin_joint_source_node_i32"]
        parents=j3["source_skin_nearest_joint_parent_node_i32"]
        world_xyz=j3["source_joint_world_xyz_7x495x3_f32"]
    with zipfile.ZipFile(truth_zip) as z:
        with np.load(BytesIO(z.read("motion/clip_0000.npz")),allow_pickle=False) as p:
            all_world_matrices=p["world_matrices_canonical_z_up"].copy()
    if (not np.array_equal(nodes,source.joint_node_ids)
        or len(nodes)!=495 or world_xyz.shape!=(7,495,3)
        or all_world_matrices.ndim!=4
        or all_world_matrices.shape[0]!=7
        or all_world_matrices.shape[-2:]!=(4,4)
        or not np.isfinite(world_xyz).all()
        or not np.isfinite(all_world_matrices).all()
        or max(nodes)>=all_world_matrices.shape[1]):
        raise RuntimeError("PIETA_GPU_AXIS_NATIVE_SOURCE_JOINT_BIND_DRIFT")
    # Independently extracted V3 temporal positions MUST equal the original
    # seven native glTF world matrix translations; no pose-label approximation.
    if not np.array_equal(
        np.take(all_world_matrices,nodes,axis=1)[:,:,:3,3],
        world_xyz,
    ):
        raise RuntimeError("PIETA_GPU_AXIS_NATIVE_SEVEN_POSE_MATRIX_PARITY_DRIFT")
    world_matrices=all_world_matrices[0]
    slot={int(node):k for k,node in enumerate(nodes)}
    parent=[slot.get(int(p),-1) for p in parents]
    if any(not -1<=p<i for i,p in enumerate(parent)):
        raise RuntimeError("PIETA_GPU_AXIS_PARENT_CAUSAL_ORDER_INVALID")
    # Coordinates are real source-authored bind-pose joints normalized to the
    # fixed source-asset extent. Unknown DOF/IK/control remain unqualified.
    lo=source.rest.min(axis=0);hi=source.rest.max(axis=0)
    center=(lo+hi)/2.;scale=float(np.max(hi-lo))
    if scale<=1.e-8:raise RuntimeError("PIETA_GPU_SOURCE_EXTENT_INVALID")
    normalized=np.clip((world_xyz[0]-center)/scale,-1.,1.)
    bins=config.coord_bins
    coord=np.rint((normalized+1.)*.5*(bins-1)).astype(np.int64)
    events=[RigProgramEventV6(RigTokenKindV6.BOS)]
    for i in range(len(nodes)):
        events.append(RigProgramEventV6(
            RigTokenKindV6.JOINT,
            pointer_a=int(parent[i]),
            coord_indices=tuple(int(x) for x in coord[i]),
        ))
    events.append(RigProgramEventV6(RigTokenKindV6.FRAMES_START))
    for i,node in enumerate(nodes):
        matrix=world_matrices[int(node)]
        frame=np.concatenate((matrix[:3,0],matrix[:3,1])).astype(np.float32)
        if not np.isfinite(frame).all():
            raise RuntimeError("PIETA_GPU_NATIVE_FRAME_NONFINITE")
        events.append(RigProgramEventV6(
            RigTokenKindV6.FRAME,
            pointer_a=i,
            frame_6d=tuple(float(x) for x in frame),
        ))
    for kind in (RigTokenKindV6.CONTROLS_START,RigTokenKindV6.CHAINS_START,
                 RigTokenKindV6.CONSTRAINTS_START,RigTokenKindV6.ANCHORS_START,
                 RigTokenKindV6.SKIN_START):
        events.append(RigProgramEventV6(kind))
    # These zeros are *unqualified placeholders*, never FSQ token ground truth.
    # No skin-code CE or DOF/constraint supervision is activated in this smoke.
    events.extend(RigProgramEventV6(RigTokenKindV6.SKIN_CODE,skin_code_id=0)
                  for _ in range(len(nodes)*4))
    events.append(RigProgramEventV6(RigTokenKindV6.EOS))
    sequence=AXISSequenceV6.from_events(events,device=device)
    sequence.validate(config)
    if len(events)!=2978 or config.max_pointer_entities<495:
        raise RuntimeError("PIETA_GPU_AXIS_495_JOINT_CAPACITY_INSUFFICIENT")
    return sequence


def _mass(xyz:torch.Tensor, faces:torch.Tensor):
    tri=xyz[faces]
    area=torch.linalg.vector_norm(torch.cross(
        tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)*.5
    if not bool(torch.isfinite(area).all()) or bool((area<0).any()):
        raise RuntimeError("PIETA_GPU_SOURCE_SURFACE_AREA_INVALID")
    result=torch.zeros((len(xyz),),device=xyz.device,dtype=xyz.dtype)
    for k in range(3):
        result.index_add_(0,faces[:,k],area/3.)
    if float(result.sum())<=0:
        raise RuntimeError("PIETA_GPU_SOURCE_SURFACE_ZERO_MASS")
    return result[None]


def _gradients(model):
    names=("iris.scene.","tessa_seeded_head.","axis.","mira.codec.",
           "surface_mechanics_context.")
    row={}
    for prefix in names:
        grads=[p.grad for name,p in model.named_parameters()
               if name.startswith(prefix) and p.requires_grad and p.grad is not None]
        finite=bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        positive=sum(float(g.float().norm().item()) for g in grads)
        row[prefix]={"connected_params":len(grads),"finite":finite,
                     "norm_sum":positive,"nonzero":positive>0}
    return row


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("PIETA_GPU_SMOKE_REQUIRES_ACTUAL_CUDA")
    gpu=torch.device("cuda:0")
    total_gib=torch.cuda.get_device_properties(gpu).total_memory/1024**3
    if total_gib<MIN_GPU_TOTAL_GIB:
        raise RuntimeError("PIETA_GPU_SMOKE_REQUIRES_38_GIB_OR_MORE_FOR_FULL_495_CAUSAL_AXIS")
    torch.manual_seed(20261122)
    source=load_pieta_v4_sparse_source(args.teacher_npz,args.manifest,args.capacity_receipt)
    xyz,faces,idx,w,v0,v1=_source_teacher_arrays(source,ONE_COMPONENT,args.teacher_npz)
    _verify_source_truth_crosswalk(source,args.truth_zip,ONE_COMPONENT,xyz,faces,idx,w)
    observed,camera_features=_inputs(args.inference_zip,gpu)
    # The IRIS field query volume is [-1,1]. Normalize native indexed M0
    # using ONE fixed whole-source affine transform, not a component-specific
    # fitted alignment or a predicted-student nearest search.
    scene_center=(source.rest.min(axis=0)+source.rest.max(axis=0))*.5
    scene_scale=float(np.ptp(source.rest,axis=0).max())
    if not np.isfinite(scene_scale) or scene_scale<=1.e-7:
        raise RuntimeError("PIETA_GPU_NATIVE_GLOBAL_SCALE_INVALID")
    xyz=((xyz-scene_center)/scene_scale).astype(np.float32)
    camera_features[...,:3]=(camera_features[...,:3]-torch.from_numpy(scene_center.copy()).to(gpu))/scene_scale
    camera_features[...,-1]/=scene_scale
    cfg=RSSvNextConfig()
    cfg.validate()
    vision=RSSvNextFrozenDINOv2(str(args.dino_local_path))
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=vision).to(gpu)
    model.train()
    model.vision.eval()
    seq=_source_joint_program(source,args.v3_joint_npz,args.truth_zip,cfg.axis_config(),gpu)
    source_xyz=torch.from_numpy(xyz)[None].to(gpu)
    source_faces=torch.from_numpy(faces).to(gpu)
    component_ids=torch.zeros(len(xyz),device=gpu,dtype=torch.long)
    src_idx=torch.from_numpy(idx)[None].to(gpu)
    src_weights=torch.from_numpy(w)[None].to(gpu)
    mass=_mass(source_xyz[0],source_faces)
    seed=build_tessa_seeded_surface_v1(
        iris_surface_xyz=source_xyz,
        iris_surface_faces=source_faces,
        component_ids_by_vertex=component_ids,
        scene_sha256=sha256(b"PIETA_PRETRAIN_REAL_GPU_SOURCE_ONLY_DIAGNOSTIC").hexdigest(),
        original_surface_sha256=sha256(source.rest.tobytes()+source.faces.tobytes()).hexdigest(),
    )
    # Geometry is teacher-forced ONLY for this GPU computation test. It cannot
    # prove source->PREDICTED M* correspondence or teacher-free performance.
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1.e-5)
    optimizer.zero_grad(set_to_none=True)
    state,_,_=model.encode_observations(observed,camera_features)
    candidate=model.build_seeded_mechanics_candidate_v1(state,seed,adaptive_refinement=False)
    mesh=candidate["mesh_candidate"]
    memory=model._structural_memory(state,None)
    controls=model.axis(model._control_memory(state,memory,mesh),seq)
    joint_pos=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    if len(joint_pos)!=495 or int(joint_pos.min())<=0:
        raise RuntimeError("PIETA_GPU_CAUSAL_JOINT_EVENT_ADDRESS_DRIFT")
    joint_h=controls["hidden"][:,joint_pos-1]
    vertex_features=torch.cat((mesh.mechanics_local_features,
                               mesh.rest_vertices_iris),dim=-1)
    ids,codes,commit=sparse_source_ste_fsq_tokens_v1(
        model.mira.codec,src_idx,src_weights,vertex_features,joint_h,
        surface_vertex_mass=mass,rank_window=32,
    )
    logits=model.mira.codec.decode_code_logits_v1(codes,vertex_features,joint_h)
    if logits.shape!=(1,len(xyz),495) or ids.shape!=(1,495,4):
        raise RuntimeError("PIETA_GPU_NATIVE_CODEC_ADDRESS_OR_TOKEN_SHAPE")
    skin_loss=-(src_weights*F.log_softmax(logits.float(),dim=-1)
                .gather(2,src_idx)).sum(-1).mean()
    geo_loss=F.smooth_l1_loss(mesh.rest_vertices_iris,source_xyz)
    mask=(seq.kind_ids[0,1:]==int(RigTokenKindV6.JOINT)) | (
          seq.kind_ids[0,1:]==int(RigTokenKindV6.FRAME))
    axis_loss=F.cross_entropy(controls["kind_logits"][0,:-1][mask].float(),
                              seq.kind_ids[0,1:][mask])
    total=skin_loss+.05*commit+.1*geo_loss+.01*axis_loss
    if not bool(torch.isfinite(total)):
        raise RuntimeError("PIETA_GPU_SOURCE_NATIVE_OBJECTIVE_NONFINITE")
    total.backward()
    norms=_gradients(model)
    required=("iris.scene.","tessa_seeded_head.","axis.","mira.codec.",
              "surface_mechanics_context.")
    if any(not norms[k]["finite"] or not norms[k]["nonzero"] for k in required):
        raise RuntimeError("PIETA_GPU_UNIFIED_GRAPH_GRADIENT_DISCONNECTED:"+json.dumps(norms))
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.,error_if_nonfinite=True)
    optimizer.step()
    # Bounded checkpoint *serialization* probe of real updated parameters.
    # This does NOT claim a whole-model/optimizer production resume gate.
    with tempfile.TemporaryDirectory(prefix="pieta-v6-smoke-") as tmpdir:
        path=Path(tmpdir)/"probe.pt"
        probe={
            "completed_optimizer_steps":1,
            "source_v4_teacher_sha256":_sha_file(args.teacher_npz),
            "axis_kind_head_weight":model.axis.kind_head.weight.detach().cpu(),
            "mira_fsq_latent_head_weight":model.mira.codec.latent_head.weight.detach().cpu(),
        }
        torch.save(probe,path)
        restored=torch.load(path,map_location="cpu",weights_only=True)
        checkpoint_probe_verified=(
            restored["completed_optimizer_steps"]==1
            and restored["source_v4_teacher_sha256"]==probe["source_v4_teacher_sha256"]
            and torch.equal(restored["axis_kind_head_weight"],probe["axis_kind_head_weight"])
            and torch.equal(restored["mira_fsq_latent_head_weight"],probe["mira_fsq_latent_head_weight"])
        )
    if not checkpoint_probe_verified:
        raise RuntimeError("PIETA_GPU_CHECKPOINT_PARAMETER_SERIALIZATION_DRIFT")
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    output={
        "schema":SCHEMA,"source_id":SOURCE_ID,
        "kind":"REAL_SOURCE_TEACHER_FORCED_SINGLE_STEP_GPU_SMOKE_NOT_OVERFIT",
        "gpu":torch.cuda.get_device_name(gpu),"gpu_total_gib":round(total_gib,2),
        "gpu_minimum_gib_trial_guard":MIN_GPU_TOTAL_GIB,
        "gpu_40gb_support_known_prior_to_this_run":False,
        "source_full_495_joint_axis_40gb_trial_without_architecture_downscale":True,
        "gpu_peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,2),
        "gpu_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/2**20,2),
        "wall_seconds":round(elapsed,3),"optimizer_steps":1,"fit_epochs":0,
        "source_full_vertex_count":len(source.rest),
        "source_full_joint_count":len(source.joint_node_ids),
        "teacher_forced_component":ONE_COMPONENT,
        "teacher_forced_component_vertices":len(xyz),
        "teacher_forced_component_faces":len(faces),
        "causal_axis_event_count":int(seq.kind_ids.shape[1]),
        "mira_joint_code_shape":list(ids.shape),
        "loss_native_skin_ce":float(skin_loss.detach()),
        "loss_geometry_teacher_forced":float(geo_loss.detach()),
        "loss_axis_joint_frame_kind_ce":float(axis_loss.detach()),
        "loss_fsq_commitment":float(commit.detach()),
        "gradient_court":norms,
        "two_observed_RGBA_only_in_IRIS_encoder":True,
        "native_source_geometry_teacher_forced_into_seed":True,
        "source_native_joint_frame_teacher_forced_into_AXIS":True,
        "no_generated_six_view_teacher_promoted":True,
        "camera_calibration_product_qualified":False,
        "source_to_student_predicted_Mstar_qualified":False,
        "authored_DOF_IK_XPBD_qualified":False,
        "reciprocal_geodesic_smoke_qualified":False,
        "full_product_training_admitted":False,
        "teacher_free_inference_qualified":False,
        "unseen_generalization_qualified":False,
        "dino_model_path":str(args.dino_local_path),
        "source_numeric_teacher_sha256":_sha_file(args.teacher_npz),
        "native_truth_source_crosswalk_exact":True,
        "native_seven_pose_joint_translation_matrix_parity_exact":True,
        "partial_updated_parameter_checkpoint_roundtrip":checkpoint_probe_verified,
        "full_optimizer_checkpoint_resume_qualified":False,
        "native_global_scene_scale":scene_scale,
        "native_global_center_xyz":scene_center.tolist(),
        "source_component_local_to_global_affine_applied":True,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"status":"PIETA_UNIFIED_GPU_SMOKE_PASS","report":str(args.output),
                      "memory_MiB":output["gpu_peak_allocated_mib"],
                      "wall_seconds":output["wall_seconds"]}))
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher-npz",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--capacity-receipt",required=True,type=Path)
    p.add_argument("--inference-zip",required=True,type=Path)
    p.add_argument("--truth-zip",required=True,type=Path)
    p.add_argument("--v3-joint-npz",required=True,type=Path)
    p.add_argument("--dino-local-path",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    run(p.parse_args())


if __name__=="__main__":
    main()