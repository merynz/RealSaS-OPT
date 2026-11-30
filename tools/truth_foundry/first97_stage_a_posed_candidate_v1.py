"""Stage A source pair from existing native clip samples; opaque subset only.

Reuse the existing first-hit rasterizer and reviewed native material sampler.
No renderer feature development, no teacher overwrite, no admission issuance.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .first97_stage_b_render_candidate_v1 import digest,need,pin
    from .first97_direct_surface_color_candidate_v1 import NativeMaterialSampler
else:
    from first97_stage_b_render_candidate_v1 import digest,need,pin
    from first97_direct_surface_color_candidate_v1 import NativeMaterialSampler
from compiler.realsas_compiler_core.single_m_caa_v1 import rasterize

def projected(verts,camera):
    d=verts-camera[:3]
    extent=camera[12]
    return np.stack(((d@camera[3:6]/extent+1)*512,
                     (1-d@camera[6:9]/extent)*512,d@camera[9:12]),axis=1)

def fits(points,camera):
    p=projected(points,camera)
    return bool(np.isfinite(p).all() and (p[:,2]>0).all()
                and (p[:,:2]>=0).all() and (p[:,:2]<=1024).all())

def fit_source_camera_pair(points,cameras):
    """Preserve native front/back axes; fit a shared orthographic source frame.

    Original inputs have no camera conditioning. Canonical target cameras are
    unchanged. Fit only selected source geometry, not excluded native vertices.
    """
    points=np.asarray(points,np.float64); cameras=np.asarray(cameras,np.float64)
    need(points.ndim==2 and points.shape[1]==3 and len(points)>0
         and np.isfinite(points).all() and cameras.shape==(2,13)
         and np.isfinite(cameras).all() and (cameras[:,12]>0).all(),"POSE_CAMERA_DOMAIN")
    for cam in cameras:
        axes=cam[3:12].reshape(3,3)
        need(np.allclose(axes@axes.T,np.eye(3),atol=1e-8,rtol=0),"POSE_CAMERA_AXES")
    if all(fits(points,cam) for cam in cameras):
        return cameras.copy(),"NATIVE_SOURCE_CAMERA"
    center=(points.min(0)+points.max(0))*.5
    delta=points-center
    extent=max(float(np.max(np.abs(delta@cam[3:9].reshape(2,3).T))) for cam in cameras)
    extent=max(extent/0.90,float(cameras[:,12].max()))
    depth=max(float(np.max(np.abs(delta@cam[9:12]))) for cam in cameras)
    distance=depth+max(extent,1e-6)
    out=cameras.copy()
    for cam in out:
        cam[:3]=center-cam[9:12]*distance
        cam[12]=extent
        need(fits(points,cam),"POSE_CAMERA_REFIT")
    return out,"SHARED_ORTHOGRAPHIC_SOURCE_REFIT"

def render(verts,faces,selected,camera,sampler):
    d=verts-camera[:3]
    extent=camera[12]
    p=np.stack(((d@camera[3:6]/extent+1)*512,
                (1-d@camera[6:9]/extent)*512,d@camera[9:12]),axis=1)
    used=np.unique(faces[selected])
    need(np.isfinite(p).all() and (p[used,2]>0).all() and (p[used,:2]>=0).all()
         and (p[used,:2]<=1024).all(),"POSE_OUTSIDE_SOURCE_CAMERA")
    owner,depth,bary=rasterize(p,faces[selected],1024)
    fg=owner>=0
    native=np.full(owner.shape,-1,np.int32);native[fg]=selected[owner[fg]]
    need(fg.any(),"POSE_EMPTY")
    sampled,_=sampler.sample(native[fg],bary[fg])
    need(sampled["valid"].all(),"POSE_UNSUPPORTED_COLOR")
    rgb=sampled["rgb_linear"].astype(np.float64)
    srgb=np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
    rgba=np.zeros((1024,1024,4),np.uint8)
    rgba[fg,:3]=np.floor(np.clip(srgb,0,1)*255+.5).astype(np.uint8)
    rgba[fg,3]=255
    return rgba,native

def build(manifest,native_root,scope,stage_b_dir,stage_b_report_sha256,clip,chunk,row):
    manifest,native_root,stage_b_dir=map(Path,(manifest,native_root,stage_b_dir))
    need(type(clip) is int and 0<=clip<10000 and type(chunk) is int and 0<=chunk<1000000
         and type(row) is int and 0<=row<8,"POSE_SAMPLE_ADDRESS")
    rows=[x for x in json.loads(manifest.read_text())["rows"] if x["scope"]==scope]
    need(len(rows)==1 and Path(scope).name==scope and scope not in (".",".."),"POSE_SCOPE")
    root=native_root/"actors"/scope
    receipt=json.loads(pin(root,"RECEIPT.json",{"RECEIPT.json":rows[0]["native_receipt_sha256"]}).read_text())
    hashes=receipt["files"]
    report=json.loads(pin(stage_b_dir,"REPORT.json",{"REPORT.json":stage_b_report_sha256}).read_text())
    need(report["schema"]=="BUSTED.First97StageBUnlitRenderCandidate.v1" and report["scope"]==scope
         and report["manifest_sha256"]==digest(manifest)
         and report["native_receipt_sha256"]==rows[0]["native_receipt_sha256"]
         and report["source_asset_sha256"]==receipt["source_sha256"]
         and report["appearance_target_domain"]=="FLAT_UNLIT"
         and report["teacher_admission"] is False,"POSE_CANONICAL_PARENT")
    with np.load(pin(stage_b_dir,"STAGE_B_RENDER_CANDIDATE.npz",{"STAGE_B_RENDER_CANDIDATE.npz":report["artifact_sha256"]}),allow_pickle=False) as z:
        canonical=z["canonical_rgba_u8"]; mask=z["numeric_candidate_mask"][:,[2,5]]
        need(not z["trainer_mask"].any(),"POSE_PARENT_TRAINER_MASK")
    need(canonical.shape==(1,2,4,1024,1024) and canonical.dtype==np.uint8 and mask.shape==(1,2,1,1024,1024) and mask.dtype==np.bool_,"POSE_TARGET_DOMAIN")
    with np.load(pin(root,"NATIVE_GEOMETRY.npz",hashes),allow_pickle=False) as z:g={k:z[k] for k in z.files}
    v=g["vertices_reference_yup"];faces=g["triangles"];selected=g["selected_face_ids"]
    need(np.array_equal(g["native_face_ids"],np.arange(len(faces))) and selected.size>0 and np.unique(selected).size==selected.size
        and np.all((selected>=0)&(selected<len(faces))) and np.all((faces>=0)&(faces<len(v))),"POSE_FACE_ADDRESS")
    sampler=NativeMaterialSampler(root,receipt,g)
    for index in np.unique(sampler.owner[selected]):
        need(index>=0,"POSE_UNKNOWN_MATERIAL")
        mat=sampler.scene["materials"][sampler.addresses[index]["material"]]
        # The reused first-hit kernel cannot correctly compose BLEND/MASK,
        # nor does it implement single-sided backface culling.
        need(mat.get("alphaMode","OPAQUE")=="OPAQUE" and mat.get("doubleSided") is True,"POSE_OPAQUE_DOUBLE_SIDED_ONLY")
    name=f"clips/{clip:04d}/{chunk:06d}.npz"; times_name=f"clips/{clip:04d}/TIMES.npz"
    with np.load(pin(root,name,hashes),allow_pickle=False) as z:
        posed=z["posed_vertices_reference"];times=z["times_seconds"]
    with np.load(pin(root,times_name,hashes),allow_pickle=False) as z:all_times=z["times_seconds"]
    need(posed.ndim==3 and posed.shape[1:]==v.shape and posed.dtype==np.float32 and row<len(posed)
         and times.shape==(len(posed),) and chunk+row<len(all_times) and times[row]==all_times[chunk+row]
         and np.isfinite(posed[row]).all(),"POSE_CLIP_ARRAY")
    used=np.unique(faces[selected])
    displacement=float(np.max(np.linalg.norm(posed[row,used]-v[used],axis=-1)))
    need(displacement>1e-4,"POSE_IS_REFERENCE")
    cameras=np.asarray(json.loads(pin(root,"CAMERAS.json",hashes).read_text())["camera_13"],np.float64)
    source_cameras,camera_policy=fit_source_camera_pair(posed[row,used],cameras[[0,4]])
    images=[];checks=[]
    for i,angle in enumerate((0,180)):
        cam=cameras[angle//45]
        rest,owner=render(v,faces,selected,cam,sampler)
        target=canonical[0,i].transpose(1,2,0)
        pre=f"views/AZ{angle:03d}/ALL_PIXELS.npz"
        with np.load(pin(root,pre,hashes),allow_pickle=False) as z:expected_owner=z["native_face_owner"]
        err=int(np.max(np.abs(rest.astype(np.int16)-target.astype(np.int16))))
        need(np.array_equal(owner,expected_owner) and err<=1,"POSE_REFERENCE_RENDER_PARITY")
        image,powner=render(posed[row],faces,selected,source_cameras[i],sampler)
        images.append(image.transpose(2,0,1));checks.append(dict(angle=angle,reference_owner_exact=True,
            reference_rgba_max_u8_error=err,posed_foreground_pixels=int((powner>=0).sum()),
            source_camera_13=source_cameras[i].tolist(),reference_camera_13=cam.tolist()))
    source=np.stack(images)[None]
    need(not np.array_equal(source,canonical),"POSE_IMAGE_UNCHANGED")
    arrays=dict(original_rgba_u8=source,target_canonical_rgba_u8=canonical,
        target_numeric_candidate_mask=mask,trainer_mask=np.zeros_like(mask))
    out=dict(schema="BUSTED.First97StageAPosedRenderCandidate.v1",scope=scope,source_asset_sha256=receipt["source_sha256"],
        manifest_sha256=digest(manifest),native_receipt_sha256=rows[0]["native_receipt_sha256"],
        stage_b_report_sha256=stage_b_report_sha256,canonical_frame_sha256=report["canonical_frame_sha256"],
        clip=clip,chunk=chunk,row=row,time_seconds=float(times[row]),clip_sha256=hashes[name],clip_times_sha256=hashes[times_name],
        max_pose_displacement=displacement,views=checks,appearance_input_domain="FLAT_UNLIT",appearance_target_domain="FLAT_UNLIT",
        original_camera_conditioned=False,original_pose_conditioned=False,source_numeric_candidate=True,
        source_camera_policy=camera_policy,
        teacher_admission=False,model_batch_bound=False,training_started=False)
    return arrays,out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","native-root","stage-b-dir","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scope",required=True);p.add_argument("--stage-b-report-sha256",required=True)
    p.add_argument("--clip",type=int,required=True);p.add_argument("--chunk",type=int,required=True);p.add_argument("--row",type=int,default=0)
    a=p.parse_args();arrays,r=build(a.manifest,a.native_root,a.scope,a.stage_b_dir,a.stage_b_report_sha256,a.clip,a.chunk,a.row)
    need(not a.output.resolve().is_relative_to(a.native_root.resolve()) and not a.output.resolve().is_relative_to(a.stage_b_dir.resolve()),"POSE_OUTPUT_OVERLAP")
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/"STAGE_A_POSED_CANDIDATE.npz";np.savez_compressed(path,**arrays)
    r["artifact_sha256"]=digest(path);(a.output/"REPORT.json").write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(r,sort_keys=True),flush=True)

if __name__=="__main__":main()
