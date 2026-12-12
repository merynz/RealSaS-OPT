"""Explicit shared glTF accessor domains; never weld vertices by position."""


def claim_shared_source_rows_v1(registry, *, node, mesh, skin, primitive, count, next_row):
    """Claim a native row interval for one exact source vertex domain.

    Within one source mesh node, repeated POSITION is only shareable when
    ALL attribute and morph accessor addresses agree. Different source
    nodes never share rows. Conflicting domains HOLD rather than guessing
    seam equivalence or inventing additional native vertex identity.
    """
    a = primitive.get('attributes')
    t = primitive.get('targets', [])
    if (type(registry) is not dict or type(node) is not int or node < 0
            or type(mesh) is not int or mesh < 0
            or (skin is not None and (type(skin) is not int or skin < 0))
            or type(count) is not int or count < 1 or type(next_row) is not int or next_row < 0
            or type(a) is not dict or 'POSITION' not in a
            or any(type(k) is not str or type(v) is not int or v < 0 for k,v in a.items())
            or type(t) is not list or any(type(q) is not dict or not q or
                any(type(k) is not str or type(v) is not int or v < 0 for k,v in q.items()) for q in t)):
        raise ValueError('NATIVE_SHARED_SOURCE_ROW_DOMAIN')
    key = (node, a['POSITION'])
    signature = (mesh, skin, tuple(sorted(a.items())), tuple(tuple(sorted(q.items())) for q in t))
    if key in registry:
        prior, start, n = registry[key]
        if prior != signature or n != count or not 0 <= start < start + n <= next_row:
            raise ValueError('NATIVE_SHARED_SOURCE_ROW_CONFLICT_HOLD')
        return start, False
    registry[key] = (signature, next_row, count)
    return next_row, True


EMBEDDED_BUFFER_URI = 'busted_embedded_buffer_v1.bin'


def externalize_embedded_glb_buffer_v1(doc, chunks):
    """Diagnostic GLB -> glTF dependency, without changing any accessor address.

    Only the single standard embedded BIN is accepted. All source JSON fields
    except the buffer URI are identical; legal zero padding is not data.
    """
    from copy import deepcopy
    buffers = doc.get('buffers')
    if (type(buffers) is not list or len(buffers) != 1 or type(buffers[0]) is not dict
            or buffers[0].get('uri') is not None or type(chunks) is not list
            or len(chunks) != 1 or chunks[0][0] != 0x004e4942 or type(chunks[0][1]) is not bytes):
        raise ValueError('NATIVE_SHARED_GLB_BUFFER_DOMAIN')
    n = buffers[0].get('byteLength'); blob = chunks[0][1]
    if (type(n) is not int or n <= 0 or len(blob) % 4 or not 0 <= len(blob)-n <= 3
            or any(blob[n:])):
        raise ValueError('NATIVE_SHARED_GLB_BUFFER_LENGTH')
    for v in doc.get('bufferViews', []):
        start = v.get('byteOffset', 0); size = v.get('byteLength')
        if (type(v.get('buffer')) is not int or v['buffer'] != 0 or type(start) is not int
                or type(size) is not int or start < 0 or size < 1 or start+size > n):
            raise ValueError('NATIVE_SHARED_GLB_VIEW_BOUNDS')
    if any(i.get('uri') == EMBEDDED_BUFFER_URI for i in doc.get('images', [])):
        raise ValueError('NATIVE_SHARED_GLB_URI_COLLISION')
    out = deepcopy(doc); out['buffers'][0]['uri'] = EMBEDDED_BUFFER_URI
    return out, blob[:n]
