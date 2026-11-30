"""Cross-language exact byte roundtrip and fail-closed native page decoder."""
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from compiler.rss_vnext.workers.rss_vnext_base_color_native_transport_v1 import pack_page,DIGEST_KEYS


def test_native_roundtrip(tmp_path):
    repo=Path(__file__).resolve().parents[2]
    src=repo/'runtime/realsas_cpp/tests/rss_vnext_base_color_native_roundtrip_v1.cpp'
    exe=tmp_path/'probe'
    subprocess.run(['g++','-std=c++17','-O2',str(src),'-o',str(exe)],check=True)
    rng=np.random.default_rng(42)
    mask=rng.integers(0,2,(8,16),dtype=np.uint8)
    rgb=rng.integers(0,65536,(8,16,3),dtype=np.uint16); rgb[mask==0]=0
    r=dict(atlas_size=[16,8],face_count=2,first_global_face_id=5,color_encoding='LINEAR_RGB_UNORM16',
           texel_count=int(mask.sum()),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
           mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),**dict(zip(DIGEST_KEYS,[x*64 for x in 'abcd'])),
           source_rgb_authority=False,opacity_authority=False,trained_quality_qualified=False,runtime_parity_qualified=False)
    b=pack_page(rgb,mask,r); source=tmp_path/'page.bin'; target=tmp_path/'out.bin'
    def run(data):
        source.write_bytes(data)
        return subprocess.run([str(exe),str(source),str(target)],capture_output=True)
    assert run(b).returncode==0 and target.read_bytes()==rgb.tobytes()+mask.tobytes()
    for i,v in [(0,0),(8,2),(12,0),(24,6),(28,102),(92,102),(156,102),(220,102),(len(b)-1,2)]:
        m=bytearray(b);m[i]=v;assert run(m).returncode==2
    for m in [b[:-1],b+b'0']: assert run(m).returncode==2
    z=int(np.flatnonzero(mask.ravel()==0)[0]);m=bytearray(b);m[284+6*z]=1
    assert run(m).returncode==2
