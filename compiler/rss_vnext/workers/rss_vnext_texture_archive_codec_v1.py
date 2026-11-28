from __future__ import annotations

"""Deterministic bounded lossless envelope for native UV binary bytes.

No change to source/semantic/uncertainty bytes. Per 64 KiB chunk choose
raw, byte-run encoding, or four-lane byte shuffle + byte-run encoding.
No external codec dependency and no recursive envelope.
"""
import re
import struct
import tempfile
from hashlib import sha256

MAGIC=b"RSUVR001"
POLICY="NATIVE_UV_LOSSLESS_BLOCK_TRANSPORT_V1"
BLOCK=65536
MAX_RAW=128*1024*1024  # legacy raw and stored entry budget
MAX_PAGED_DECODED=512*1024*1024  # compressed paged transport only
RAW_MAGICS=(b"RSUVT001",b"RSUVT002",b"RSUVT003",b"RSUVP001")
_RUN=re.compile(rb"(.)\1{3,}",re.DOTALL)
KEYS=("texture_storage_policy","texture_decoded_bytes","texture_decoded_sha256")


def _rle(data):
    out=bytearray()
    def literal(lo,hi):
        for start in range(lo,hi,128):
            chunk=data[start:min(start+128,hi)]
            out.append(len(chunk)-1);out.extend(chunk)
    cursor=0
    for m in _RUN.finditer(data):
        literal(cursor,m.start())
        for start in range(m.start(),m.end(),128):
            out.extend((128+min(128,m.end()-start)-1,data[start]))
        cursor=m.end()
    literal(cursor,len(data))
    return bytes(out)


def _unrle(data,expected):
    out=bytearray();pos=0
    while pos<len(data):
        tag=data[pos];pos+=1;n=(tag&127)+1
        if n>expected-len(out):
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_EXPANSION")
        count=1 if tag&128 else n
        if count>len(data)-pos:
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_TRUNCATED")
        if tag&128:out.extend(bytes((data[pos],))*n)
        else:out.extend(data[pos:pos+n])
        pos+=count
    if len(out)!=expected:
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_LENGTH")
    return out


def _encode_block(chunk: bytes):
    # Tie order is shared by the historical and streaming encoders.
    mode,payload=0,chunk
    rle=_rle(chunk)
    if len(rle)<len(payload):mode,payload=1,rle
    shuffled=b"".join(chunk[i::4] for i in range(4))
    rle=_rle(shuffled)
    if len(rle)<len(payload):mode,payload=2,rle
    return mode,payload


def encode_texture_archive_stream_v1(chunks):
    """Encode a one-pass byte stream with the existing deterministic ABI.

    Keep at most the stored envelope and a block in memory, apart from the
    caller's current chunk. Raw fallback uses a temporary file bounded by
    MAX_RAW; above that limit the spool is discarded. No full decoded paged
    texture is assembled. Receipts bind the entire original byte sequence.
    """
    size=0
    digest=sha256()
    pending=bytearray()
    prefix=bytearray()
    out=bytearray(MAGIC+b"\0"*12)
    count=0
    with tempfile.TemporaryFile(mode="w+b") as fallback:
        def emit(chunk):
            nonlocal out,count
            count+=1
            if out is None:return
            mode,payload=_encode_block(chunk)
            if len(out)+5+len(payload)>MAX_RAW:
                out=None
                return
            out.extend(struct.pack("<BI",mode,len(payload)))
            out.extend(payload)
        for chunk in chunks:
            if type(chunk) is not bytes:
                raise RuntimeError("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN")
            if not chunk:continue
            old_size=size
            size+=len(chunk)
            if len(prefix)<8:
                prefix.extend(chunk[:8-len(prefix)])
            if size>MAX_PAGED_DECODED or (len(prefix)==8 and
                (bytes(prefix) not in RAW_MAGICS or
                 (size>MAX_RAW and bytes(prefix)!=b"RSUVP001"))):
                raise RuntimeError("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN")
            digest.update(chunk)
            if size<=MAX_RAW:
                fallback.write(chunk)
            elif old_size<=MAX_RAW:
                fallback.seek(0);fallback.truncate(0)
            view=memoryview(chunk)
            pos=0
            while pos<len(view):
                take=min(BLOCK-len(pending),len(view)-pos)
                pending.extend(view[pos:pos+take]);pos+=take
                if len(pending)==BLOCK:
                    emit(bytes(pending));pending.clear()
            if out is None and size>MAX_RAW:
                raise RuntimeError("RSS_UV_ARCHIVE_CODEC_STORED_BUDGET")
            # Release the borrowed page before requesting the next one.
            del view, chunk
        if size<28 or bytes(prefix) not in RAW_MAGICS:
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN")
        if pending:emit(bytes(pending))
        if out is None or len(out)>=size:
            if size>MAX_RAW:
                raise RuntimeError("RSS_UV_ARCHIVE_CODEC_STORED_BUDGET")
            fallback.seek(0)
            raw=fallback.read()
            if len(raw)!=size:raise RuntimeError("RSS_UV_ARCHIVE_CODEC_FALLBACK_LENGTH")
            return raw,{}
        struct.pack_into("<III",out,8,1,size,count)
        return bytes(out),dict(texture_storage_policy=POLICY,
            texture_decoded_bytes=str(size),texture_decoded_sha256=digest.hexdigest())


def encode_texture_archive_v1(raw:bytes)->bytes:
    if (type(raw) is not bytes or len(raw)<28 or raw[:8] not in RAW_MAGICS
        or len(raw)>(MAX_PAGED_DECODED if raw[:8]==b"RSUVP001" else MAX_RAW)):
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN")
    def raw_fallback():
        if len(raw)>MAX_RAW:
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_STORED_BUDGET")
        return raw
    out=bytearray(MAGIC+struct.pack("<III",1,len(raw),(len(raw)+BLOCK-1)//BLOCK))
    for start in range(0,len(raw),BLOCK):
        chunk=raw[start:start+BLOCK]
        mode,payload=_encode_block(chunk)
        if len(out)+5+len(payload)>=len(raw) or len(out)+5+len(payload)>MAX_RAW:
            # Future blocks cannot make the current output smaller.
            return raw_fallback()
        out.extend(struct.pack("<BI",mode,len(payload)));out.extend(payload)
    return bytes(out)


def decode_texture_archive_v1(blob:bytes)->bytes:
    if type(blob) is not bytes or not 28<=len(blob)<=MAX_RAW:
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_DOMAIN")
    if blob[:8] in RAW_MAGICS:return blob
    if blob[:8]!=MAGIC or len(blob)<20:
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_MAGIC")
    version,size,count=struct.unpack_from("<III",blob,8)
    if (version!=1 or not 28<=size<=MAX_PAGED_DECODED or len(blob)>=size
        or count!=(size+BLOCK-1)//BLOCK):
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_HEADER")
    out=bytearray();pos=20
    for _ in range(count):
        if pos+5>len(blob):raise RuntimeError("RSS_UV_ARCHIVE_CODEC_TRUNCATED")
        mode,n=struct.unpack_from("<BI",blob,pos);pos+=5
        expected=min(BLOCK,size-len(out))
        if (mode not in (0,1,2) or not 1<=n<=expected or pos+n>len(blob)
            or (mode==0 and n!=expected) or (mode!=0 and n>=expected)):
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_BLOCK")
        data=blob[pos:pos+n];pos+=n
        if mode: data=_unrle(data,expected)
        if mode==2:
            restored=bytearray(expected);cursor=0
            for lane in range(4):
                k=len(restored[lane::4])
                restored[lane::4]=data[cursor:cursor+k];cursor+=k
            data=restored
        out.extend(data)
        if len(out)>=8 and size>MAX_RAW and out[:8]!=b"RSUVP001":
            raise RuntimeError("RSS_UV_ARCHIVE_CODEC_RAW_DOMAIN")
    if pos!=len(blob) or len(out)!=size or out[:8] not in RAW_MAGICS:
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_TRAILING_OR_INNER_MAGIC")
    return bytes(out)


def texture_archive_manifest_v1(raw,stored):
    if stored[:8]!=MAGIC:return {}
    return dict(texture_storage_policy=POLICY,texture_decoded_bytes=str(len(raw)),
                texture_decoded_sha256=sha256(raw).hexdigest())


def reopen_texture_archive_v1(blob,manifest):
    raw=decode_texture_archive_v1(blob)
    expected=texture_archive_manifest_v1(raw,blob)
    if any(manifest.get(k)!=expected.get(k) or (k in manifest)!=(k in expected) for k in KEYS):
        raise RuntimeError("RSS_UV_ARCHIVE_CODEC_MANIFEST_DRIFT")
    return raw
