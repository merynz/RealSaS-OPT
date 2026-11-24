from __future__ import annotations

"""Safe primitive RNG state and deterministic TRAIN order for managed E.

No split reassignment. No materialization of all batches. The external
loader must implement deterministic source loading given asset and seed;
this module does not certify its internal RNG or worker processes.
"""
import hashlib
import math
import random
import numpy as np

SCHEMA="RSSvNext.ManagedEProgress.v1"

def capture_host_rng_v1():
    name,keys,pos,has_gauss,cached=np.random.get_state()
    return {"python":random.getstate(),
            "numpy":{"name":name,"keys":keys.tolist(),"pos":int(pos),
                     "has_gauss":int(has_gauss),"cached":float(cached)}}

def validate_host_rng_v1(state):
    if type(state) is not dict or set(state)!={"python","numpy"}:
        raise ValueError("RSS_VNEXT_HOST_RNG_STATE")
    r=random.Random()
    try:
        r.setstate(state["python"])
        n=state["numpy"]
        if (type(n) is not dict or set(n)!={"name","keys","pos","has_gauss","cached"}
            or n["name"]!="MT19937" or type(n["keys"]) is not list or len(n["keys"])!=624
            or any(type(x) is not int or not 0<=x<2**32 for x in n["keys"])
            or type(n["pos"]) is not int or not 0<=n["pos"]<=624
            or type(n["has_gauss"]) is not int or n["has_gauss"] not in (0,1)
            or type(n["cached"]) not in (int,float) or not math.isfinite(n["cached"])):
            raise ValueError("RSS_VNEXT_HOST_RNG_NUMPY_DOMAIN")
        ns=(n["name"],np.array(n["keys"],dtype=np.uint32),n["pos"],n["has_gauss"],n["cached"])
        np.random.RandomState().set_state(ns)
    except (TypeError,ValueError,KeyError,OverflowError) as exc:
        raise ValueError("RSS_VNEXT_HOST_RNG_STATE") from exc
    return r.getstate(),ns

def restore_host_rng_v1(state):
    py,ns=validate_host_rng_v1(state)
    random.setstate(py)
    np.random.set_state(ns)

def train_epoch_order_v1(source_index,*,seed,epoch):
    if (type(seed) is not int or not 0<=seed<2**63
        or type(epoch) is not int or epoch<0):
        raise ValueError("RSS_VNEXT_MANAGED_E_SAMPLER_DOMAIN")
    ids=[k for k,v in source_index.items() if v.split=="TRAIN"]
    if not ids:
        raise ValueError("RSS_VNEXT_MANAGED_E_EMPTY_TRAIN")
    return tuple(sorted(ids,key=lambda x:(
        hashlib.sha256(f"rss-e-v1:{seed}:{epoch}:{x}".encode()).digest(),x)))

def loader_seed_v1(seed,cursor,source_id):
    return int.from_bytes(hashlib.sha256(
        f"rss-e-loader-v1:{seed}:{cursor}:{source_id}".encode()).digest()[:8],"big")%(2**63)

def validate_managed_progress_v1(progress,*,seed,step,k,cursor):
    if (type(progress) is not dict or set(progress)!={"schema","seed","rows"}
        or progress["schema"]!=SCHEMA or progress["seed"]!=seed
        or type(progress["rows"]) is not list or cursor!=step*k
        or len(progress["rows"])!=cursor):
        raise ValueError("RSS_VNEXT_MANAGED_E_PROGRESS_DRIFT")
    for i,row in enumerate(progress["rows"]):
        if (type(row) is not dict or row.get("step")!=i//k+1
            or row.get("microbatch_index",1)!=i%k+1
            or row.get("accumulation_steps",1)!=k
            or row.get("sampler_cursor")!=i
            or type(row.get("source_id")) is not str
            or row.get("loader_seed")!=loader_seed_v1(seed,i,row["source_id"])
            or type(row.get("total_loss")) not in (float,int)
            or not math.isfinite(row["total_loss"])):
            raise ValueError("RSS_VNEXT_MANAGED_E_TRACE_DRIFT")

def verify_managed_source_prefix_v1(rows,source_index,*,seed):
    order=()
    for i,row in enumerate(rows):
        if not order or i%len(order)==0:
            epoch=0 if not order else i//len(order)
            order=train_epoch_order_v1(source_index,seed=seed,epoch=epoch)
        expected=source_index[order[i%len(order)]]
        if row.get("source_id")!=expected.source_id or row.get("source_asset_sha256")!=expected.source_asset_sha256:
            raise ValueError("RSS_VNEXT_MANAGED_E_SOURCE_ORDER_DRIFT")
