import pytest
from tools.truth_foundry.first97_base_color_replay_v1 import source_color_terms

def test_specular_does_not_modify_base_color():
    f=[.1,.2,.3,.4]; t={'index':7}
    assert source_color_terms({'alphaMode':'BLEND','extensions':{'KHR_materials_specular':{'specularFactor':.2}},'pbrMetallicRoughness':{'baseColorFactor':f,'baseColorTexture':t}})==(f,t,'METALLIC_ROUGHNESS_SOURCE_BASE_COLOR')

def test_specular_glossiness_uses_diffuse():
    f=[.2,.3,.4,1]; t={'index':4}
    assert source_color_terms({'extensions':{'KHR_materials_pbrSpecularGlossiness':{'diffuseFactor':f,'diffuseTexture':t}},'pbrMetallicRoughness':{'baseColorTexture':{'index':99}}})==(f,t,'SPECULAR_GLOSSINESS_SOURCE_DIFFUSE')

@pytest.mark.parametrize('mat',[{'alphaMode':'MASK'},{'extensions':{'KHR_materials_transmission':{}}},{'extensions':{'KHR_materials_specular':None}},{'extensions':{'KHR_materials_specular':{},'KHR_materials_pbrSpecularGlossiness':{}}}])
def test_unsupported_policy_holds(mat):
    with pytest.raises(ValueError): source_color_terms(mat)
