import json,struct,pytest
from tools.truth_foundry.native_reference_observation_v8 import embedded_glb_observation_images_v1 as fn

def glb(doc,data):
    js=json.dumps(doc).encode();js+=b' '*((-len(js))%4);data+=b'\0'*((-len(data))%4)
    return struct.pack('<III',0x46546c67,2,28+len(js)+len(data))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(data),0x004e4942)+data

def fixture():
    img=b'\x89PNG\r\n\x1a\nabc';data=b'abcd'+img
    d=dict(asset={'version':'2.0'},buffers=[{'byteLength':len(data)}],bufferViews=[{'buffer':0,'byteOffset':4,'byteLength':len(img)}],images=[{'bufferView':0,'mimeType':'image/png'}],textures=[{'source':0}])
    return d,data,img

def test_exact_bytes_and_original_json():
    d,data,img=fixture();out,images=fn(glb(d,data));assert images=={'busted_embedded_image_0000.png':img};out['images'][0].pop('uri');out['images'][0]['bufferView']=0;assert out==d

def test_range_and_external_hold():
    d,data,_=fixture();d['bufferViews'][0]['byteLength']+=1
    with pytest.raises(ValueError,match='IMAGE_RANGE'):fn(glb(d,data))
    d,data,_=fixture();d['images'][0]['uri']='external.png'
    with pytest.raises(ValueError,match='IMAGE_ADDRESS'):fn(glb(d,data))

def test_header_signature_and_padding_hold():
    d,data,_=fixture();raw=glb(d,data)
    with pytest.raises(ValueError,match='HEADER'):fn(raw[:-1])
    with pytest.raises(ValueError,match='IMAGE_SIGNATURE'):fn(glb(d,b'abcd'+b'x'*11))
    with pytest.raises(ValueError,match='BIN_LENGTH'):fn(raw[:-1]+b'x')
