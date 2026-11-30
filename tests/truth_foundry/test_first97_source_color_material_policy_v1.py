import pytest
from tools.truth_foundry.first97_base_color_replay_v1 import source_color_terms

def test_specular_does_not_modify_base_color():
    f=[.1,.2,.3,.4]; t={'index':7}
    assert source_color_terms({'alphaMode':'BLEND','extensions':{'KHR_materials_specular':{'specularFactor':.2}},'pbrMetallicRoughness':{'baseColorFactor':f,'baseColorTexture':t}})==(f,t,'METALLIC_ROUGHNESS_SOURCE_BASE_COLOR')

def test_specular_glossiness_uses_diffuse():
    f=[.2,.3,.4,1]; t={'index':4}
    assert source_color_terms({'extensions':{'KHR_materials_pbrSpecularGlossiness':{'diffuseFactor':f,'diffuseTexture':t}},'pbrMetallicRoughness':{'baseColorTexture':{'index':99}}})==(f,t,'SPECULAR_GLOSSINESS_SOURCE_DIFFUSE')

@pytest.mark.parametrize('mat',[{'alphaMode':'INVALID'},{'extensions':{'KHR_materials_transmission':{}}},{'extensions':{'KHR_materials_specular':None}},{'extensions':{'KHR_materials_specular':{},'KHR_materials_pbrSpecularGlossiness':{}}}])
def test_unsupported_policy_holds(mat):
    with pytest.raises(ValueError): source_color_terms(mat)

def test_unlit_mask_keeps_straight_color_not_coverage():
    f=[.2,.3,.4,.7]
    mat={'alphaMode':'MASK','alphaCutoff':.8,'extensions':{'KHR_materials_unlit':{},'KHR_materials_emissive_strength':{'emissiveStrength':2.0}},'pbrMetallicRoughness':{'baseColorFactor':f}}
    assert source_color_terms(mat)==(f,None,'KHR_MATERIALS_UNLIT_SOURCE_BASE_COLOR')

def test_clearcoat_preserves_base_color():
    f=[.2,.3,.4,1.]
    assert source_color_terms({'extensions':{'KHR_materials_clearcoat':{'clearcoatFactor':1}},'pbrMetallicRoughness':{'baseColorFactor':f}})==(f,None,'METALLIC_ROUGHNESS_SOURCE_BASE_COLOR')

def test_integer_repeat_translation_and_normalized_vertex_color():
    import numpy as np
    from tools.truth_foundry.first97_base_color_replay_v1 import source_texcoord,source_vertex_color
    scene={'accessors':[{},dict(type='VEC3',count=3,componentType=5121,normalized=True)]}
    raw={'a0':np.array([[0.,0.],[1.,0.],[0.,1.]],np.float32),'a1':np.array([[255,0,0],[0,255,0],[0,0,255]],np.uint8)}
    prim={'attributes':{'TEXCOORD_0':0,'COLOR_0':1}}
    corners=np.array([[0,1,2]]); bary=np.array([[.25,.25,.5]])
    tex={'extensions':{'KHR_texture_transform':{'offset':[0,-1]}}}
    uv,offset=source_texcoord(scene,raw,prim,tex,corners,bary)
    np.testing.assert_allclose(uv,[[.25,.5]])
    np.testing.assert_array_equal(offset,[0,-1])
    np.testing.assert_allclose(source_vertex_color(scene,raw,prim,corners,bary),[[.25,.25,.5,1.]])
    with pytest.raises(ValueError):source_texcoord(scene,raw,prim,{'extensions':{'KHR_texture_transform':{'offset':[.25,0]}}},corners,bary)
