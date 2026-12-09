"""Native neutral reference diagnostics; no pose edits or admission authority."""
import numpy as np

SCHEMA = "BUSTED.NativeNeutralPoseMeasurement.v8"
BENDS = {"elbow_l": (6,7,8), "elbow_r": (10,11,12),
         "knee_l": (13,14,15), "knee_r": (16,17,18)}
CHORDS = {"torso": (0,2), "head": (0,4), "upper_arm_l": (6,7),
          "upper_arm_r": (10,11), "forearm_l": (7,8), "forearm_r": (11,12),
          "thigh_l": (13,14), "thigh_r": (16,17), "shin_l": (14,15), "shin_r": (17,18)}


def measure_native_neutral_pose_v8(landmarks, support, source_up):
    """A19 positional diagnostics. Source up is independent of the A19 frame.

    Chord bend is zero for a straight chain, not a native joint rotation.
    Missing/degenerate landmarks are unknown, never inferred from zero fill.
    No foot orientation, occlusion or authored joint limit claim is made.
    """
    x=np.asarray(landmarks,dtype=np.float64); m=np.asarray(support)
    up=np.asarray(source_up,dtype=np.float64)
    if (x.shape!=(19,3) or m.shape!=(19,) or m.dtype!=np.bool_
            or not np.isfinite(x[m]).all() or up.shape!=(3,)
            or not np.isfinite(up).all() or abs(np.linalg.norm(up)-1)>1e-7):
        raise ValueError("FACTORY_NEUTRAL_POSE_DOMAIN")
    def direction(a,b):
        if not (m[a] and m[b]):return None
        v=x[b]-x[a]; n=np.linalg.norm(v)
        return v/n if np.isfinite(n) and n>1e-12 else None
    def angle(a,b):
        return None if a is None or b is None else float(np.degrees(np.arccos(np.clip(a@b,-1.,1.))))
    return dict(schema=SCHEMA,role_support=m.tolist(),source_up=up.tolist(),
        chord_angle_to_source_up_deg={k:angle(direction(a,b),up) for k,(a,b) in CHORDS.items()},
        chord_bend_deg={k:angle(direction(a,b),direction(b,c)) for k,(a,b,c) in BENDS.items()},
        foot_orientation_measured=False,visibility_measured=False,collision_checked=False,
        authored_dof_qualified=False,teacher_admission=False)


def measure_neutral_ray_region_support_v8(bank, pixel_owner, region_face_mask):
    """Reuse F06 geometry stacks and conservative opaque centre candidates.

    A region's opportunity is a pixel ray hitting ANY region face. Numerator
    counts independently supplied opaque centre owner candidates in that region.
    Unknown/tied/translucent pixels remain in denominator, not known occlusion.
    This is pixel-centre support, not physical surface visibility or alpha truth.
    """
    owner=np.asarray(pixel_owner); mask=np.asarray(region_face_mask)
    ip=np.asarray(bank['indptr']); ids=np.asarray(bank['face_ids']); h,w=bank['height'],bank['width']
    if (owner.shape!=(h,w) or owner.dtype.kind!='i' or mask.ndim!=1 or mask.dtype!=np.bool_
            or ip.shape!=(h*w+1,) or ip.dtype.kind not in 'iu' or ip[0]!=0 or ip[-1]!=len(ids)
            or np.any(np.diff(ip.astype(np.int64))<0) or ids.ndim!=1 or ids.dtype.kind not in 'iu'
            or np.any(ids<0) or np.any(ids>=len(mask)) or np.any(owner< -1) or np.any(owner>=len(mask))):
        raise ValueError("FACTORY_NEUTRAL_RAY_DOMAIN")
    rows=np.repeat(np.arange(h*w),np.diff(ip.astype(np.int64)))
    flat=owner.reshape(-1); known=np.flatnonzero(flat>=0)
    if np.any(ip[known+1]==ip[known]) or not np.array_equal(ids[ip[known]],flat[known]):
        raise ValueError("FACTORY_NEUTRAL_RAY_OWNER_DRIFT")
    # Every known owner must be the first hit; the original F06 owner court
    # remains responsible for opacity/alpha/tie eligibility.
    opportunity=np.zeros(h*w,dtype=bool);opportunity[rows[mask[ids]]]=True
    visible=np.zeros(h*w,dtype=bool);visible[known]=mask[flat[known]]
    n=int(opportunity.sum()); k=int(visible.sum())
    other=int((opportunity & (flat>=0) & ~visible).sum())
    return dict(opportunity_pixels=n,opaque_region_owner_pixels=k,
        opaque_other_owner_pixels=other,unknown_opportunity_pixels=n-k-other,
        conservative_opaque_support_fraction=k/n if n else None,
        transmittance_measured=False,teacher_admission=False)


def measure_neutral_surface_hit_support_v8(vertices, faces, selected_faces, pixel_owners, region_masks):
    """Union of conservative owner face addresses; not physical area visibility.

    Every hit credits the entire face's posed area, once across views.
    Denominator includes all selected region faces, including subpixel and
    occluded faces. No hits does not establish that a surface is invisible.
    Empty/degenerate regions return unknown. Region masks are supplied by
    the caller; this helper neither labels anatomy nor issues qualification.
    """
    v=np.asarray(vertices,dtype=np.float64); f=np.asarray(faces)
    ids=np.asarray(selected_faces); owners=np.asarray(pixel_owners)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu"
            or np.any(f<0) or np.any(f>=len(v))
            or ids.ndim!=1 or ids.dtype.kind not in "iu" or not len(ids)
            or np.any(ids<0) or np.any(ids>=len(f)) or np.any(ids[1:]<=ids[:-1])
            or owners.ndim!=3 or min(owners.shape)<1 or owners.dtype.kind!="i"
            or np.any(owners< -1) or np.any(owners>=len(f))
            or not isinstance(region_masks,dict)):
        raise ValueError("FACTORY_NEUTRAL_SURFACE_SUPPORT_DOMAIN")
    selected=np.zeros(len(f),bool);selected[ids]=True
    if np.any(~selected[owners[owners>=0]]):
        raise ValueError("FACTORY_NEUTRAL_SURFACE_OWNER_DRIFT")
    t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
    if not np.isfinite(area).all() or not np.isfinite(area[selected].sum()) or area[selected].sum()<=0:
        raise ValueError("FACTORY_NEUTRAL_SURFACE_AREA_HOLD")
    masks={"full_selected":selected}
    for name,mask in region_masks.items():
        mask=np.asarray(mask)
        if (type(name) is not str or not name or name in masks
                or mask.shape!=selected.shape or mask.dtype!=np.bool_):
            raise ValueError("FACTORY_NEUTRAL_SURFACE_REGION_DOMAIN")
        masks[name]=selected & mask
    hit=np.zeros(len(f),bool);front=np.zeros(len(f),bool)
    front[owners[0][owners[0]>=0]]=True
    hit[owners[owners>=0]]=True
    result={}
    for name,m in masks.items():
        total=float(area[m].sum()); first=float(area[m&front].sum());union=float(area[m&hit].sum())
        result[name]=dict(selected_faces=int(m.sum()),selected_area=total,
            front_hit_faces=int((m&front).sum()),bank_hit_faces=int((m&hit).sum()),
            front_face_area_hit_fraction=first/total if total>0 else None,
            bank_face_area_hit_fraction=union/total if total>0 else None)
    return dict(schema="BUSTED.NeutralSurfaceHitSupport.v8",view_count=len(owners),
        regions=result,physical_surface_visibility_measured=False,
        transmittance_measured=False,teacher_admission=False)

def evaluate_native_neutral_posture_v8(measurement, limits):
    """Numeric posture screen, never the image eligibility/admission authority.

    A shared explicit policy must supply these limits in degrees. No per-actor
    adaptation or built-in threshold. Known violation wins over unknown;
    a pass only covers these measured chords, not limb opening/feet, actual
    rendered visibility, mechanics, source rights or legal constraints.
    """
    keys = {"torso_max_deg", "elbow_max_deg", "knee_max_deg"}
    if (not isinstance(measurement,dict) or measurement.get("schema")!=SCHEMA
            or not isinstance(limits,dict) or set(limits)!=keys
            or any(type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=180
                   for v in limits.values())):
        raise ValueError("FACTORY_NEUTRAL_POSTURE_POLICY_DOMAIN")
    chord=measurement.get("chord_angle_to_source_up_deg")
    bend=measurement.get("chord_bend_deg")
    if not isinstance(chord,dict) or not isinstance(bend,dict):
        raise ValueError("FACTORY_NEUTRAL_POSTURE_MEASUREMENT_DOMAIN")
    checks=[("torso",chord.get("torso"),limits["torso_max_deg"])]
    checks += [(k,bend.get(k),limits["elbow_max_deg"]) for k in ("elbow_l","elbow_r")]
    checks += [(k,bend.get(k),limits["knee_max_deg"]) for k in ("knee_l","knee_r")]
    rows={}
    for name,value,limit in checks:
        if value is not None and (type(value) not in (int,float) or not np.isfinite(value) or not 0<=value<=180):
            raise ValueError("FACTORY_NEUTRAL_POSTURE_MEASUREMENT_DOMAIN")
        rows[name]=dict(measured_deg=value,max_deg=limit,
                        status="UNKNOWN" if value is None else ("PASS" if value<=limit else "HOLD"))
    status=("POSTURE_HOLD" if any(x["status"]=="HOLD" for x in rows.values()) else
            "POSTURE_UNKNOWN" if any(x["status"]=="UNKNOWN" for x in rows.values()) else
            "POSTURE_CANDIDATE_PASS")
    return dict(status=status,checks=rows,full_neutral_eligibility=False,teacher_admission=False)

def measure_neutral_alpha_region_support_v8(bank, *, standalone_alpha, hit_alpha_known,
        pixel_valid, region_masks):
    """Conditional alpha contribution on F06's ordered, original native hit rows.

    Input alpha must be effective standalone centre-ray opacity, including
    culling/MASK policy. Source texture alpha alone is not renderer authority.
    Only complete valid rays enter the measured ratio. Ambiguous/unknown rays
    are retained in conservative opportunity bounds, never treated as occluded.
    Overlapping regions are permitted and are NOT summed across regions.
    """
    h,w=bank['height'],bank['width'];ip=np.asarray(bank['indptr']);ids=np.asarray(bank['face_ids'])
    z=np.asarray(bank['depth']);tie=np.asarray(bank['depth_tie']);parallel=np.asarray(bank['parallel_uncertain'])
    a=np.asarray(standalone_alpha,dtype=np.float64);known=np.asarray(hit_alpha_known);valid=np.asarray(pixel_valid)
    if (type(h) is not int or type(w) is not int or min(h,w)<1 or h*w>2048**2
            or ip.shape!=(h*w+1,) or ip.dtype.kind not in 'iu' or ip[0]!=0 or ip[-1]!=len(ids)
            or np.any(ip[1:]<ip[:-1]) or ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0)
            or z.shape!=ids.shape or not np.isfinite(z).all() or a.shape!=ids.shape
            or known.shape!=ids.shape or known.dtype!=np.bool_
            or not np.isfinite(a[known]).all() or np.any((a[known]<0)|(a[known]>1))
            or any(x.shape!=(h,w) or x.dtype!=np.bool_ for x in (tie,parallel,valid))
            or not isinstance(region_masks,dict) or not region_masks):
        raise ValueError('FACTORY_NEUTRAL_ALPHA_DOMAIN')
    counts=np.diff(ip.astype(np.int64));rows=np.repeat(np.arange(h*w),counts)
    if np.any((rows[1:]==rows[:-1])&(z[1:]<z[:-1])):
        raise ValueError('FACTORY_NEUTRAL_ALPHA_DEPTH_ORDER')
    # Exact ties cannot be made valid by a caller clearing a flag. Near ties
    # are the responsibility of the pinned F06 tie epsilon and replay court.
    exact_tie=np.zeros(h*w,bool)
    exact_tie[rows[1:][(rows[1:]==rows[:-1])&(z[1:]==z[:-1])]]=True
    bad=np.bincount(rows,weights=~known,minlength=h*w)>0
    clear=valid.ravel()&~tie.ravel()&~parallel.ravel()&~exact_tie&~bad
    t=np.ones(h*w);contribution=np.zeros(len(ids));active=np.flatnonzero(clear&(counts>0));k=0
    while len(active):
        j=ip[active].astype(np.int64)+k
        contribution[j]=t[active]*a[j];t[active]*=1-a[j]
        k+=1;active=active[counts[active]>k]
    result={};face_count=None
    for name,mask in region_masks.items():
        mask=np.asarray(mask)
        if (type(name) is not str or not name or mask.ndim!=1 or mask.dtype!=np.bool_
                or np.any(ids>=len(mask)) or (face_count is not None and len(mask)!=face_count)):
            raise ValueError('FACTORY_NEUTRAL_ALPHA_REGION_DOMAIN')
        face_count=len(mask);member=mask[ids];member_rows=rows[member]
        opportunity_pixels=np.zeros(h*w,bool);opportunity_pixels[member_rows]=True
        good=member&clear[rows];isolated=np.ones(h*w)
        np.multiply.at(isolated,rows[good],1-a[good])
        opportunity=float(np.sum(1-isolated));visible=float(np.sum(contribution[good]))
        unknown=int(np.count_nonzero(~clear&(opportunity_pixels|(parallel.ravel()&bool(mask.any())))))
        denom=opportunity+unknown
        ratio=visible/opportunity if opportunity>0 else None
        bounds=None if denom==0 else [visible/denom,(visible+unknown)/denom]
        result[name]=dict(known_opportunity_alpha=opportunity,known_visible_alpha=visible,
            conditional_visible_fraction=ratio,unknown_possible_pixels=unknown,
            conservative_visible_fraction_bounds=bounds,region_face_count=int(mask.sum()))
    return dict(schema='BUSTED.NeutralAlphaRegionSupport.v8',regions=result,
        complete_ray_pixels=int(np.count_nonzero(clear)),total_pixels=h*w,
        source_transmittance_qualified=False,physical_surface_visibility_measured=False,
        full_neutral_eligibility=False,teacher_admission=False)


def measure_neutral_slr_visibility_v8(*,plan,arrays,view_index,bank,standalone_alpha,
        hit_alpha_known,pixel_valid,region_masks):
    """Same-pose, same-camera candidate interventions from F04/F05 membership.

    Replay full native ray addresses and only use valid selected-face jobs.
    Compare the SAME retained target region on common valid rays, not a
    differently sized full-role denominator. Carry original ray uncertainty
    across removal, including unknown alpha and exact ties. This is a
    fixed-opacity centre-ray counterfactual, not an independently rendered
    removal, material parity, anatomical existence or qualification claim.
    """
    from .native_reference_render_plan_v1 import verify_reference_render_plan_v1,array_digest_v1
    from .native_reference_ray_bank_v8 import replay_ray_bank_v8
    verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"];jobs=plan["jobs"];faces=np.asarray(arrays["faces"]);n=len(faces)
    if (type(view_index) is not int or not 0<=view_index<len(base["cameras"])
            or (bank["height"],bank["width"])!=(base["height"],base["width"])
            or jobs[0]["status"]!="RENDER_CANDIDATE"
            or jobs[0]["selected_faces"]!=list(range(n))
            or not isinstance(region_masks,dict) or not region_masks
            or any(np.asarray(m).shape!=(n,) or np.asarray(m).dtype!=np.bool_ for m in region_masks.values())):
        raise ValueError("FACTORY_NEUTRAL_SLR_DOMAIN")
    h,w=bank["height"],bank["width"]
    args=dict(standalone_alpha=standalone_alpha,hit_alpha_known=hit_alpha_known,pixel_valid=pixel_valid)
    full=measure_neutral_alpha_region_support_v8(bank,region_masks=region_masks,**args)
    replay_error=replay_ray_bank_v8(bank,arrays["reference_vertices_source_world"],faces,base["cameras"][view_index])
    ip=np.asarray(bank["indptr"]);ids=np.asarray(bank["face_ids"]);z=np.asarray(bank["depth"])
    rows=np.repeat(np.arange(h*w),np.diff(ip.astype(np.int64)))
    known=np.asarray(hit_alpha_known);alpha=np.asarray(standalone_alpha)
    bad=np.bincount(rows,weights=~known,minlength=h*w)>0
    bad[rows[1:][(rows[1:]==rows[:-1])&(z[1:]==z[:-1])]]=True
    common_valid=np.asarray(pixel_valid)&~bad.reshape(h,w)
    comparisons=[]
    for job in jobs[1:]:
        if job["status"]!="RENDER_CANDIDATE":
            comparisons.append(dict(level=job["level"],status="WITHHELD_NATIVE_FACE_LEVEL"))
            continue
        keep=np.zeros(n,bool);keep[job["selected_faces"]]=True
        m=keep[ids];target={k:np.asarray(v)&keep for k,v in region_masks.items()}
        reduced=dict(bank,indptr=np.r_[0,np.cumsum(np.bincount(rows[m],minlength=h*w))],
                     face_ids=ids[m],depth=z[m],barycentric=np.asarray(bank["barycentric"])[m])
        before=measure_neutral_alpha_region_support_v8(bank,standalone_alpha=alpha,
            hit_alpha_known=known,pixel_valid=common_valid,region_masks=target)
        after=measure_neutral_alpha_region_support_v8(reduced,standalone_alpha=alpha[m],
            hit_alpha_known=known[m],pixel_valid=common_valid,region_masks=target)
        for k in target:
            a,b=before["regions"][k],after["regions"][k]
            if (not np.isclose(a["known_opportunity_alpha"],b["known_opportunity_alpha"],atol=1e-8,rtol=1e-10)
                    or b["known_visible_alpha"]+1e-8<a["known_visible_alpha"]):
                raise ValueError("FACTORY_NEUTRAL_SLR_COUNTERFACTUAL_DRIFT")
        comparisons.append(dict(level=job["level"],status="COUNTERFACTUAL_CANDIDATE",
            selected_faces_sha256=job["selected_faces_sha256"],full_same_target=before,retained=after))
    return dict(schema="BUSTED.NeutralSLRVisibility.v8",render_plan_sha256=plan["base_sha256"],
        view_index=view_index,view=base["cameras"][view_index]["view"],full=full,comparisons=comparisons,
        ray_arrays_sha256={k:array_digest_v1(bank[k]) for k in
            ("indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain")},
        standalone_alpha_sha256=array_digest_v1(alpha),hit_alpha_known_sha256=array_digest_v1(known),
        pixel_valid_sha256=array_digest_v1(pixel_valid),
        region_masks_sha256={k:array_digest_v1(v) for k,v in region_masks.items()},
        max_ray_replay_abs=replay_error,independent_removal_render_measured=False,
        source_transmittance_qualified=False,full_neutral_eligibility=False,teacher_admission=False)
