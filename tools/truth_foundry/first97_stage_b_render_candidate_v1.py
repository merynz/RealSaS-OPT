"""Existing First97 unlit renders -> exact Stage B image candidate, no new rendering.

Numeric candidate only. Never issue rights, pose, frame or optimizer admission.
The native reference pose still requires independent canonical qualification.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import math
import numpy as np
from PIL import Image

SCHEMA="BUSTED.First97StageBUnlitRenderCandidate.v1"
ANGLES=(270,315,0,45,90,180)
CANONICAL=(2,5)

def need(ok,reason):
    if not ok: raise ValueError("STAGE_B_NATIVE_"+reason)

def digest(path):
    with Path(path).open("rb") as f:return __import__("hashlib").file_digest(f,"sha256").hexdigest()

def pin(root,name,hashes):
    p=root/name
    need(p.is_file() and digest(p)==hashes.get(name),"FILE_DRIFT:"+name)
    return p

def expected_cameras():
    result=[]
    for angle in ANGLES:
        a=math.radians(angle)
        s,c=math.sin(a),math.cos(a)
        result.append([2*s,0,2*c,-c,0,s,0,1,0,-s,0,-c,1])
    return np.asarray(result,np.float32)

def build(manifest_path,native_root,scope,frame_path,frame_sha256):
    manifest_path,native_root,frame_path=map(Path,(manifest_path,native_root,frame_path))
    m=json.loads(manifest_path.read_text())
    rows=[x for x in m["rows"] if x["scope"]==scope]
    need(len(rows)==1 and Path(scope).name==scope and scope not in (".",".."),"SCOPE")
    row=rows[0];root=native_root/"actors"/scope
    rp=pin(root,"RECEIPT.json",{"RECEIPT.json":row["native_receipt_sha256"]})
    receipt=json.loads(rp.read_text());h=receipt["files"]
    need(receipt["record_id"] in (scope,row["source_id"]) and receipt["schema"]=="BUSTED.First97NativeFoundryReceipt.v2","RECEIPT")
    cp=pin(root,"CAMERAS.json",h);camera=json.loads(cp.read_text())
    need(camera["material"]=="SOURCE_UNLIT_POINT_SAMPLED_NOT_DCC_PARITY" and camera["view_angles"]==list(range(0,360,45)),"CAMERA_DOMAIN")
    need(digest(frame_path)==frame_sha256,"FRAME_REPORT_HASH")
    fr=json.loads(frame_path.read_text());f=fr["frame"]
    need(fr["schema"]=="BUSTED.NativeFrameNumericReview.v1" and fr["source_asset_sha256"]==receipt["source_sha256"] and fr["native_receipt_sha256"]==row["native_receipt_sha256"],"FRAME_IDENTITY")
    transform=np.asarray(f["canonical_from_reference_yup"],np.float64)
    need(transform.shape==(4,4) and np.isfinite(transform).all(),"FRAME_MATRIX")
    scale=transform[0,0]
    need(scale>0 and np.allclose(transform[:3,:3],np.eye(3)*scale,atol=1e-12,rtol=0) and np.array_equal(transform[3],[0,0,0,1]),"FRAME_NOT_POSITIVE_SIMILARITY")
    need(sha256(json.dumps(transform.tolist(),separators=(",",":"),allow_nan=False).encode()).hexdigest()==fr["canonical_frame_sha256"],"FRAME_DIGEST")
    source_cam=np.asarray(camera["camera_13"],np.float64)
    need(source_cam.shape==(8,13) and np.isfinite(source_cam).all(),"CAMERA_ARRAY")
    mapped=source_cam.copy();mapped[:,:3]=mapped[:,:3]*scale+transform[:3,3];mapped[:,12]*=scale
    need(np.allclose(mapped,np.asarray(f["transformed_camera_13"]),atol=1e-8,rtol=0),"FRAME_CAMERA_TRANSPORT")
    cams=mapped[np.asarray(ANGLES)//45].astype(np.float32)
    need(np.allclose(cams,expected_cameras(),atol=1e-6,rtol=0),"TARGET_CAMERA_BANK")
    gp=pin(root,"NATIVE_GEOMETRY.npz",h)
    with np.load(gp,allow_pickle=False) as z:
        verts=z["vertices_reference_yup"];faces=z["triangles"];ids=z["native_face_ids"];selected=z["selected_face_ids"]
    need(verts.ndim==2 and verts.shape[1]==3 and np.isfinite(verts).all() and faces.shape==(receipt["faces"],3) and np.array_equal(ids,np.arange(len(faces))) and np.all((faces>=0)&(faces<len(verts))) and np.all((selected>=0)&(selected<len(faces))),"GEOMETRY_DOMAIN")
    tri=verts[faces];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    length=np.linalg.norm(norm,axis=-1);norm/=np.maximum(length[:,None],1e-30)
    sel=np.zeros(len(faces),bool);sel[selected]=True
    rgba_views=[];normal_views=[];valid_views=[];records=[]
    for angle in ANGLES:
        pre=f"views/AZ{angle:03d}/"
        ap=pin(root,pre+"ALL_PIXELS.npz",h);ip=pin(root,pre+"ALL_RGBA.png",h)
        with Image.open(ip) as im:
            need(im.mode=="RGBA" and im.size==(1024,1024),"RGBA_LAYOUT")
            rgba=np.array(im)
        with np.load(ap,allow_pickle=False) as z:
            lin=z["linear_rgba_premultiplied"];owner=z["native_face_owner"];n=z["normal_yup"]
            composite=z["composite_numeric_valid"];hold=z["equal_depth_hold"];trainer=z["trainer_mask"]
        hw=(1024,1024)
        need(lin.shape==(*hw,4) and lin.dtype==np.float32 and np.isfinite(lin).all() and np.all((lin>=0)&(lin<=1)) and owner.shape==hw and owner.dtype==np.int32 and np.all((owner>=-1)&(owner<len(faces))) and n.shape==(*hw,3) and n.dtype==np.float32 and np.isfinite(n).all(),"PIXEL_DOMAIN")
        need(all(x.shape==hw and x.dtype==np.bool_ for x in (composite,hold,trainer)) and not trainer.any(),"PIXEL_MASK_DOMAIN")
        a=lin[...,3]; straight=np.divide(lin[...,:3],a[...,None],out=np.zeros_like(lin[...,:3]),where=a[...,None]>0)
        need(np.all((straight>=-1e-6)&(straight<=1+1e-6)),"PREMULTIPLICATION_DOMAIN")
        srgb=np.where(straight<=.0031308,12.92*straight,1.055*np.maximum(straight,0)**(1/2.4)-.055)
        quant=np.floor(np.clip(np.concatenate((srgb,a[...,None]),axis=-1),0,1)*255+.5).astype(np.uint8)
        err=np.max(np.abs(quant.astype(np.int16)-rgba.astype(np.int16)),axis=-1)
        need(np.array_equal(quant[...,3],rgba[...,3]) and int(err.max())<=1,"PNG_LINEAR_REPLAY")
        # Shared B RGB/normal/alpha mask: keep only measured background or
        # opaque selected first-hit surface with independently checked normal.
        # Partial transparency is preserved in RGBA but held from this mask.
        fg=(owner>=0)&(a==1);bg=(owner==-1)&(a==0)
        idx=owner[fg];normal_ok=np.zeros(hw,bool)
        errors=np.max(np.abs(norm[idx]-n[fg]),axis=-1)
        normal_ok[fg]=(errors<=1e-5)&(length[idx]>1e-20)&sel[idx]
        valid=composite&~hold&(bg|normal_ok)
        need(bool((valid&fg).any()),"NO_QUALIFIABLE_FOREGROUND")
        encoded=np.ones((*hw,3),np.float32)
        encoded[fg]=np.clip((n[fg]+1)*.5,0,1)
        rgba_views.append(rgba.transpose(2,0,1));normal_views.append(encoded.transpose(2,0,1));valid_views.append(valid[None])
        records.append(dict(angle=angle,rgba_sha256=h[pre+"ALL_RGBA.png"],pixels_sha256=h[pre+"ALL_PIXELS.npz"],valid_pixels=int(valid.sum()),valid_foreground=int((valid&fg).sum()),held_pixels=int((~valid).sum()),png_max_u8_error=int(err.max()),max_opaque_normal_abs=float(errors.max()) if errors.size else None))
    rgba=np.stack(rgba_views)[None]
    arrays=dict(canonical_rgba_u8=rgba[:,CANONICAL],six_rgba_u8=rgba,normal_encoded_rgb=np.stack(normal_views)[None],numeric_candidate_mask=np.stack(valid_views)[None],target_cameras=cams[None],trainer_mask=np.zeros((1,6,1,1024,1024),bool))
    report=dict(schema=SCHEMA,scope=scope,source_asset_sha256=receipt["source_sha256"],native_receipt_sha256=row["native_receipt_sha256"],manifest_sha256=digest(manifest_path),frame_report_sha256=frame_sha256,canonical_frame_sha256=fr["canonical_frame_sha256"],reference_pose=receipt["reference_pose"],appearance_input_domain="FLAT_UNLIT",appearance_target_domain="FLAT_UNLIT",normal_encoding="GEOMETRIC_WORLD_YUP_SIGNED_TO_UNIT_WHITE_BACKGROUND",angles=list(ANGLES),canonical_indices=list(CANONICAL),views=records,teacher_admission=False,model_batch_bound=False,training_started=False,stage_a_original_pose_pair_verified=False)
    return arrays,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","native-root","frame-report","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scope",required=True);p.add_argument("--frame-sha256",required=True);a=p.parse_args()
    arrays,report=build(a.manifest,a.native_root,a.scope,a.frame_report,a.frame_sha256)
    a.output.mkdir(parents=True,exist_ok=False)
    target=a.output/"STAGE_B_RENDER_CANDIDATE.npz";np.savez_compressed(target,**arrays)
    report["artifact_sha256"]=digest(target)
    (a.output/"REPORT.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(report,sort_keys=True),flush=True)

if __name__=="__main__":main()
