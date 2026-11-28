"""V419-compatible registry replay/write, repository-owned, private workspace.
No source bytes, private locators, or evidence payloads belong in public Git.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

FIELDS = tuple(f"F{i:02d}" for i in range(17))
STATES = {"DIAGNOSTIC","HOLD","MANUAL_DECISION","COMPUTE_PENDING","NOT_APPLICABLE_CANDIDATE"}
ZERO = "0"*64

def require(condition, message):
    if not condition:
        raise ValueError(message)

def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def file_sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def hash_ok(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def pair(r):
    return r["source_sha256"],r["scene_sha256"]

def key(r):
    return r["actor_id"],*pair(r)

def atomic(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
        n=f.name
    os.replace(n,p)

class Registry:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.state=self.root/"state"
        self.log=self.state/"events.jsonl"

    def base(self):
        a=self.root/"authority"
        source=rows(a/"NEXT_ACTOR_QUEUE_744.csv")
        base={key(r):r for r in source}
        require(len(base)==len(source)==744,"FACTORY_BASE_ACTOR_COUNT")
        for r in rows(a/"V419_QUEUE_DELTA_6.csv"):
            require(key(r) in base,"FACTORY_BASE_DELTA_UNKNOWN")
            base[key(r)].update(r)
        roster=json.loads((a/"FIRST97_ROSTER.json").read_text())
        frozen={pair(r) for r in roster["records"]}
        old=frozen|{pair(r) for r in roster["excluded"]}
        old|={pair(r) for r in rows(a/"SCENE_CROSSWALK_688.csv") if r["first101_record_id"]}
        require(len(frozen)==97 and len(old)==101 and not (old&{pair(r) for r in source}),"FACTORY_FROZEN_BASE_DRIFT")
        for r in base.values():
            r["factory_stage"]="REVIEW_IN_PROGRESS" if r.get("v417_native_review") not in ("","NOT_STARTED",None) or r.get("v419_manual_state") else "QUEUED"
            r["factory_fields"]={f:"UNREVIEWED" for f in FIELDS}
            r["factory_evidence"]=[]
        return base,old

    def verify_evidence(self,e):
        p=(self.root/e["path"]).resolve()
        require(p.is_relative_to((self.state/"objects").resolve()) and p.is_file() and file_sha(p)==e["sha256"],"FACTORY_EVIDENCE_DRIFT")

    def store(self,path):
        path=Path(path).resolve()
        h=file_sha(path)
        p=self.state/"objects"/h/path.name
        if not p.exists():
            atomic(p,path.read_bytes())
        e={"sha256":h,"path":str(p.relative_to(self.root))}
        self.verify_evidence(e)
        return e

    def apply(self,base,old,kind,p):
        if kind=="INTAKE":
            r=p["record"]
            require(key(r) not in base and pair(r) not in old,"FACTORY_DUPLICATE_OR_FROZEN")
            require(all(hash_ok(h) for h in pair(r)) and r["owner"] and r["actor_id"],"FACTORY_IDENTITY")
            require(not any(pair(x)==pair(r) and x["owner"]==r["owner"] for x in base.values()),"FACTORY_DUPLICATE_OWNER")
            require(r["manual_complete"]==r["teacher_admission"]=="False","FACTORY_PROMOTION_FORBIDDEN")
            if r.get("noai_observation")=="DECLARED":
                require(r["factory_stage"]=="RIGHTS_EXCLUDED_RETAIN_METADATA","FACTORY_NOAI_EXCLUSION")
            base[key(r)]=r
        elif kind in ("EVIDENCE","RECIPE_SUBMITTED"):
            k=tuple(p["key"])
            require(k in base,"FACTORY_UNKNOWN_ACTOR")
            r=base[k]
            self.verify_evidence(p["evidence"])
            if kind=="EVIDENCE":
                field=p["field"]
                require(field in FIELDS[:-1] and p["state"] in STATES and p["reason"].strip(),"FACTORY_FIELD_DECISION")
                r["factory_fields"][field]=p["state"]
                if r["factory_stage"]!="RIGHTS_EXCLUDED_RETAIN_METADATA":
                    r["factory_stage"]="REVIEW_IN_PROGRESS"
            else:
                require(r["factory_stage"]!="RIGHTS_EXCLUDED_RETAIN_METADATA" and all(r["factory_fields"][f]!="UNREVIEWED" for f in FIELDS[:-1]),"FACTORY_RECIPE_NOT_READY")
                r["factory_stage"]="INDEPENDENT_RECIPE_REVIEW_REQUIRED"
            r["factory_evidence"].append(p)
        else:
            raise ValueError("FACTORY_UNKNOWN_EVENT")

    def replay(self):
        base,old=self.base()
        prev=ZERO
        seq=0
        if self.log.exists():
            for line in self.log.read_bytes().splitlines():
                e=json.loads(line)
                h=e.pop("event_hash")
                seq+=1
                require(e["seq"]==seq and e["previous"]==prev and digest(encode(e))==h,"FACTORY_EVENT_CHAIN_DRIFT")
                self.apply(base,old,e["kind"],e["payload"])
                prev=h
        return base,old,seq,prev

    def append(self,kind,payload):
        self.state.mkdir(exist_ok=True)
        with (self.state/"lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            base,old,seq,prev=self.replay()
            self.apply(base,old,kind,payload)
            e={"seq":seq+1,"previous":prev,"kind":kind,"payload":payload,"utc":datetime.now(timezone.utc).isoformat()}
            e["event_hash"]=digest(encode(e))
            atomic(self.log,(self.log.read_bytes() if self.log.exists() else b"")+encode(e)+b"\n")
        return e["event_hash"]

    @staticmethod
    def select(base,actor):
        matches=[k for k in base if k[0]==actor]
        require(len(matches)==1,"FACTORY_ACTOR_UNKNOWN_OR_AMBIGUOUS")
        return matches[0]
