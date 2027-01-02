"""Opt-in, source-free chart packet to frozen V181 expert call boundary.

The image Flow or other producer supplies the chart packet and predicted physical
fields addressed against the *actual* realized chart geometry. Nothing in this
module looks up native sources, family, ground truth, source correspondence,
or external residual packets. It is an explicit typed interface, not a trainer.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
import torch
from .mars_chart_z_v1 import MarsChartPacketV1,decode_mars_chart_components_v1
from .mars_generated_physical_v1 import GeneratedPhysicalLimitsV1
from .mars_generated_v181_base_v1 import build_generated_v181_base_v1,replay_generated_v181_v1
from .material_record_structure_packet_v181 import MAX_VERTICES170,MAX_FACES170

PREDICTED_FIELDS={"parents","bind_parameters","translation","rotation6d","logscale","output_origin_offset",
                  "support_count","support_raw","support_weight","row_kind","row_valid"}

def _need(ok,why):
    if not ok:raise ValueError("MARS_CHART_EXPERT_PIPELINE_"+why)

def _freeze(a):return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)

def _digest(x,f,c):
    h=sha256(b"MARS_GENERATED_CHART_GEOMETRY_V1\0")
    for a in (x,f,c):
        h.update(json.dumps([a.dtype.str,list(a.shape)],separators=(",",":")).encode("ascii"));h.update(b"\0")
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class GeneratedChartGeometryV1:
    reference_xyz:np.ndarray
    faces:np.ndarray
    vertex_component_ids:np.ndarray
    geometry_sha256:str

def realize_chart_geometry_v1(packet:MarsChartPacketV1,decode_component,*,max_vertices:int,max_faces:int):
    """Decode source-free chart occurrences at exact V181 geometry capacity."""
    _need(type(packet) is MarsChartPacketV1 and type(max_vertices) is int and 0<max_vertices<=MAX_VERTICES170
        and type(max_faces) is int and 0<max_faces<=MAX_FACES170,"LIMITS")
    q=decode_mars_chart_components_v1(packet,decode_component,max_vertices=max_vertices,max_faces=max_faces)
    x,f,c=q["vertices"],q["faces"],q["vertex_component"]
    _need(np.array_equal(np.unique(c),np.unique(packet.labels)) and len(np.unique(f))==len(x)
        and np.all(c[f]==c[f[:,0],None]),"INCIDENCE")
    return GeneratedChartGeometryV1(*map(_freeze,(x,f,c)),_digest(x,f,c))

@torch.no_grad()
def build_chart_generated_expert_input_v1(model,geometry:GeneratedChartGeometryV1,*,predicted_fields,
        expected_geometry_sha256:str,physical_limits:GeneratedPhysicalLimitsV1,codec_limits):
    """Bind predicted physical rows to exact realized generated geometry.

    The producer must explicitly attach the digest of the geometry it addressed.
    A stale geometry or missing/morph/unknown lane cannot be silently filled.
    """
    _need(type(geometry) is GeneratedChartGeometryV1 and
          _digest(geometry.reference_xyz,geometry.faces,geometry.vertex_component_ids)==expected_geometry_sha256==geometry.geometry_sha256,
          "GEOMETRY_PIN")
    _need(type(predicted_fields) is dict and set(predicted_fields)==PREDICTED_FIELDS,"PREDICTED_FIELDS")
    param=next(model.parameters());dev=param.device
    d=dict(predicted_fields)
    # All geometry rows originate from validated generated chart decoder.
    d.update(reference_xyz=torch.tensor(geometry.reference_xyz,dtype=torch.float32,device=dev),
             faces=torch.tensor(geometry.faces,dtype=torch.long,device=dev),
             vertex_component_ids=torch.tensor(geometry.vertex_component_ids,dtype=torch.long,device=dev),
             allow_forest=model.axis.config.allow_deform_forest,limits=physical_limits)
    out=build_generated_v181_base_v1(model,physical=d,limits=codec_limits)
    out["generated_geometry_sha256"]=geometry.geometry_sha256
    return out

@torch.no_grad()
def replay_chart_generated_experts_v1(model,codec,encoded,*,expected_pins,codec_limits):
    """Standalone decoder consumes only composed V181 packet; no original rows."""
    _need(type(encoded) is dict and isinstance(encoded.get("generated_geometry_sha256"),str)
        and len(encoded["generated_geometry_sha256"])==64,"GENERATED_GEOMETRY_BINDING")
    out=replay_generated_v181_v1(model,codec,encoded,expected_pins=expected_pins,limits=codec_limits)
    out["generated_geometry_sha256"]=encoded["generated_geometry_sha256"]
    out["source_oracle_used_by_replay"]=False
    return out
