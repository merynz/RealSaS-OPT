"""Synthetic unit checks for the read-only V182 audit."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit import bits, packet, role_retrieval, spectrum

class NativePacketAuditTests(unittest.TestCase):
    def test_bits_roundtrip_and_padding(self):
        symbols=np.array([1,4,7])
        raw=np.packbits(((symbols[:,None]>>np.arange(3))&1).astype(np.uint8).flatten(),bitorder='little')
        np.testing.assert_array_equal(bits(raw,3,3),symbols)
        raw[-1]|=128
        with self.assertRaises(ValueError):bits(raw,3,3)

    def test_rank_one(self):
        x=np.arange(10.)[:,None] * np.array([1.,2.,3.])[None,:]
        r=spectrum(x)
        self.assertAlmostEqual(r['effective_rank'],1.)
        self.assertEqual(r['rank95'],1)

    def test_role_retrieval_leave_actor_and_ties(self):
        names=['a','a','b','b','c','c'];labels=['L','R']*3
        x=np.array([[-1,0,0],[1,0,0]]*3)
        r=role_retrieval(x,x,x,labels,names)
        self.assertEqual(r['pivot']['raw']['top1'],6)
        r=role_retrieval(x*0,x*0,x*0,labels,names)
        self.assertEqual(r['pivot']['raw']['top1'],0)

    def test_packet_hash_and_structure_pin(self):
        raw=bytes([1,2,3])
        lane={'sha256':hashlib.sha256(raw).hexdigest()}
        header=json.dumps({'structure_record_count':{'dtype':'U8','shape':[3],'data_offsets':[0,3]},
                           '__metadata__':{'packet':json.dumps({'schema':'BUSTED.NativeAddressedCodecCandidate.v1','structure':{'record_count':lane}})}}).encode()
        data=struct.pack('<Q',len(header))+header+raw
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.safetensors';p.write_bytes(data)
            with self.assertRaises(ValueError):packet(p,'0'*64)
            t,_=packet(p,hashlib.sha256(data).hexdigest())
            np.testing.assert_array_equal(t['structure_record_count'],[1,2,3])

if __name__=='__main__':unittest.main()
