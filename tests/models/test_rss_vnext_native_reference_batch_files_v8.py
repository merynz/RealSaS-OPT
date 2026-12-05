import io
from hashlib import sha256
import numpy as np
import pytest
from PIL import Image
from tools.truth_foundry.native_reference_batch_files_v8 import _rgba,_passes


def test_exact_rgba_bytes_are_required(tmp_path):
    p=tmp_path/"view.png";Image.new("RGBA",(16,16),(20,40,60,128)).save(p)
    pin=sha256(p.read_bytes()).hexdigest()
    x=_rgba(p,pin,(16,16))
    assert tuple(x.shape)==(1,4,16,16)
    assert abs(float(x[0,3,0,0])-128/255)<1e-7
    with pytest.raises(ValueError,match="FILE_DRIFT"):_rgba(p,"0"*64)
    Image.new("RGB",(16,16),(20,40,60)).save(p)
    with pytest.raises(ValueError,match="RGBA_DOMAIN"):_rgba(p,sha256(p.read_bytes()).hexdigest())


def test_absent_pass_is_not_replaced_by_opaque_or_valid_default(tmp_path):
    p=tmp_path/"passes.npz";np.savez_compressed(p,normal_encoded_rgb=np.zeros((1,6,3,8,8),np.float32))
    with pytest.raises(ValueError,match="PASS_ARCHIVE_DOMAIN"):
        _passes(p,sha256(p.read_bytes()).hexdigest(),(8,8))
