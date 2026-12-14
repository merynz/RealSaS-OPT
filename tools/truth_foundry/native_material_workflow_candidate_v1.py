"""Typed glTF material parameter candidate. No PBR conversion or admission."""
import math

SPEC_GLOSS = "KHR_materials_pbrSpecularGlossiness"

def _require(ok, msg):
    if not ok:
        raise ValueError("FACTORY_MATERIAL_WORKFLOW_" + msg)

def _factor(value, length):
    _require(isinstance(value, (list, tuple)) and len(value)==length
             and all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in value), "FACTOR_HOLD")
    return list(value)

def _texture(doc, info):
    if info is None:
        return None
    _require(isinstance(info,dict) and set(info)<={"index","texCoord"}
             and type(info.get("index")) is int and 0<=info["index"]<len(doc.get("textures",[]))
             and type(info.get("texCoord",0)) is int and info.get("texCoord",0)>=0,"TEXTURE_INFO_HOLD")
    t=doc["textures"][info["index"]]
    _require(not t.get("extensions") and type(t.get("source")) is int
             and 0<=t["source"]<len(doc.get("images",[])),"TEXTURE_SOURCE_HOLD")
    return dict(info)

def material_parameter_spec_v1(doc, material):
    ext=material.get("extensions",{})
    alpha_mode=material.get("alphaMode","OPAQUE")
    cutoff=material.get("alphaCutoff",.5)
    _require(alpha_mode in ("OPAQUE","MASK","BLEND") and type(cutoff) in (int,float)
             and math.isfinite(cutoff) and 0<=cutoff<=1,"ALPHA_HOLD")
    if SPEC_GLOSS in ext:
        p=ext[SPEC_GLOSS]
        _require(isinstance(p,dict) and set(p)<={"diffuseFactor","diffuseTexture","specularFactor",
                 "glossinessFactor","specularGlossinessTexture"},"SPEC_GLOSS_FIELDS_HOLD")
        gloss=p.get("glossinessFactor",1.)
        _require(type(gloss) in (int,float) and math.isfinite(gloss) and 0<=gloss<=1,"GLOSSINESS_HOLD")
        return dict(workflow="SPECULAR_GLOSSINESS",parameter="DIFFUSE_RGBA",
                    factor=_factor(p.get("diffuseFactor",[1.,1.,1.,1.]),4),
                    texture=_texture(doc,p.get("diffuseTexture")),
                    specular_factor=_factor(p.get("specularFactor",[1.,1.,1.]),3),
                    glossiness_factor=gloss,
                    specular_glossiness_texture=_texture(doc,p.get("specularGlossinessTexture")),
                    alpha_mode=alpha_mode,alpha_cutoff=cutoff,full_shader_qualified=False)
    p=material.get("pbrMetallicRoughness",{})
    return dict(workflow="METALLIC_ROUGHNESS",parameter="BASE_COLOR_RGBA",
                factor=_factor(p.get("baseColorFactor",[1.,1.,1.,1.]),4),
                texture=_texture(doc,p.get("baseColorTexture")),
                alpha_mode=alpha_mode,alpha_cutoff=cutoff,full_shader_qualified=False)

def validate_required_material_candidate_v1(doc):
    """Permit only material-local SG for explicit raw-geometry diagnostics."""
    _require(doc.get("extensionsRequired")==[SPEC_GLOSS]
             and SPEC_GLOSS in doc.get("extensionsUsed",[]),"REQUIRED_EXTENSION_HOLD")
    def walk(obj,path=()):
        if isinstance(obj,dict):
            if SPEC_GLOSS in obj.get("extensions",{}):
                _require(len(path)==2 and path[0]=="materials" and type(path[1]) is int,
                         "NON_MATERIAL_EXTENSION_HOLD")
            for k,v in obj.items():walk(v,path+(k,))
        elif isinstance(obj,list):
            for k,v in enumerate(obj):walk(v,path+(k,))
    walk(doc)
    specs=[material_parameter_spec_v1(doc,m) for m in doc.get("materials",[])]
    _require(any(x["workflow"]=="SPECULAR_GLOSSINESS" for x in specs),"MISSING_SPEC_GLOSS_HOLD")
    return dict(policy="MATERIAL_ONLY_REQUIRED_SPEC_GLOSS_RAW_CANDIDATE_V1",
                material_parameters=specs,full_shader_qualified=False,teacher_admission=False)
