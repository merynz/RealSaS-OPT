import pytest
from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import NativeStageACurriculumV1
from models.rss_vnext.realsas_single_reference_stage_a_v1 import curriculum_lr_v1

def fixture():
    return NativeStageACurriculumV1((2,3,1),.1,(.9,.999),.01,1e-8,42,"FP32","a"*64)

def test_curriculum_boundaries_and_lr():
    p=fixture()
    assert p.total_steps==6
    assert [p.resolution_at(i) for i in range(6)]==[512,512,768,768,768,1024]
    assert [curriculum_lr_v1(p.resolution_at(i)) for i in range(6)]==[5e-5]*2+[1e-5]*4
    with pytest.raises(ValueError):p.resolution_at(6)

def test_recipe_is_bound_and_invalid_values_rejected():
    from dataclasses import replace
    p=fixture()
    assert replace(p,image_dropout_probability=.2).digest!=p.digest
    assert replace(p,steps_at_resolution=(3,2,1)).digest!=p.digest
    with pytest.raises(ValueError):replace(p,steps_at_resolution=(2,0,1)).validate()
    with pytest.raises(ValueError):replace(p,training_recipe_review_sha256="").validate()
