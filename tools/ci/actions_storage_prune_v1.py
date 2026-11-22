#!/usr/bin/env python3
"""Delete duplicate CAA outputs and only seven explicitly archive-attested source transports.

No wildcard source deletion. Protect all unlisted data/source/corpus/teacher/model/
checkpoint/release outputs. One-shot guarded housekeeping branch only.
"""
from __future__ import annotations
import collections
import datetime as dt
import json
import os
import urllib.error
import urllib.request

REPO = "merynz/RealSaS-OPT"
PRUNE_BRANCH = "ops/actions-storage-housekeeping-20261122"
ALLOWED_NAMES = frozenset({"single-m-caa-main-evidence"})
KEEP_NEWEST_PER_NAME = 5
MIN_AGE_DAYS = 1.0
MAX_DELETIONS_PER_RUN = 400
# Operator-verified archive receipts (2026-11-22).
# 1) Corpus370 original archive exists in Drive, named by SHA-256
#    (Drive file 1FIT0exXqrVA3jImURFmS0YLGW1Nwfd2Q, size 1,639,176,870).
# 2) Three Sci-Fi Essentials artifacts contain identical 521-member SHA-256
#    fingerprint 2530411f635654830eed5e5ec67d8d9afaefe08b75f4a88a9de1c5177f245b6c.
#    GitHub artifact 13051242197 is backed up in four verified Drive chunks.
# 3) Three Universal Base Characters artifacts contain identical 251-member
#    fingerprint 4646f5d0c48aba06e70ba2b30e144a29d0bfd62f05d9e326fdcdca93ec9a9a36.
#    GitHub artifact 13052066052 is backed up in four verified Drive chunks.
#    Archive folder ID: 1jqSKmJo6izlCncxZ8Si-pM6oQW-M85NS.
# Additional 5 CAA bundles: all full ZIPs independently SHA-256 readback verified
# in Drive; CAA_ACTIONS_ARCHIVE_HASHES_20261122.json records exact hashes.
# Additional 22 artifacts: the two Corpus370 raw-output ZIPs are SHA-256
# round-trip verified in Drive as four chunks each, and all 20 KayKit ZIPs
# were separately uploaded to Drive and independently SHA-256 readback verified.
# Full receipts in Drive folder, KAYKIT_ACTIONS_ARCHIVE_HASHES_20261122.json.
# 2026-11-22 additional four historical proof artifacts (>19 days old):
# all transferred individually to Drive archive folder, independently downloaded
# and byte-for-byte SHA-256 readback verified.
# 12154260641 933e92d056451f4632d8969b79cdba825df4c2bf4056ca519dcc56dfaf632f58
# 13105614487 29dfa67d257c71a56aea042fb8c7500ae10f70d58070cfe14839bccefcc57137
# 13227071646 24fc86aef43ee3754219b092c2c005ace37fbcf1eb6d789292b29af17cf5eabf
# 13226387715 11b07cbe7df115d3e0b61e6cbdc7bbd738a54775ffb1360eb7604b2a446809e7
# This exact allowlist is not a prefix, pattern, or automatic source deletion.
VERIFIED_ARCHIVED_ARTIFACTS = {
    13141124436: ("corpus370-platform-family-input-v2-41437904708", 1639177896),
    13051242197: ("post139-recovered-source-quaternius-sci-fi-essentials-a56d3b48831b79574e246afefabbfe1215e210b5", 334607952),
    13047439261: ("post139-recovered-source-quaternius-sci-fi-essentials-24e977da7b3bfe23e6af890d5951d5fb473748ac", 334607952),
    13046933610: ("post139-recovered-source-quaternius-sci-fi-essentials-8413c64c270460cd008aad702615c6c9eb450ecb", 334607952),
    13052066052: ("post139-recovered-source-quaternius-universal-base-characters-a56d3b48831b79574e246afefabbfe1215e210b5", 258214924),
    13047244741: ("post139-recovered-source-quaternius-universal-base-characters-24e977da7b3bfe23e6af890d5951d5fb473748ac", 258214924),
    13047224159: ("post139-recovered-source-quaternius-universal-base-characters-8413c64c270460cd008aad702615c6c9eb450ecb", 258214924),
    12154260641: ("iris-vnext-relation-teacher-evidence-39173687686", 61870602),
    13105614487: ("corpus370-gltf2-rig-skin-v2-41363585966", 15298445),
    13227071646: ("corpus370-thin-transport-41628057826", 7437448),
    13226387715: ("corpus370-thin-transport-41627179582", 7437400),
    14713111831: ("single-m-caa-main-evidence", 20652023),
    14659999841: ("single-m-caa-main-evidence", 20650307),
    14652920170: ("single-m-caa-main-evidence", 20650199),
    14652514958: ("single-m-caa-main-evidence", 20650196),
    14624916562: ("single-m-caa-main-evidence", 20649244),
    13105573199: ("corpus370-gltf2-source-rig-animation-v1-41361264319", 315600067),
    13150010487: ("corpus370-truth-observation-41455683161", 256477924),
    13056970064: ("kaykit-free-kaykit-resource-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 17197902),
    13056895189: ("kaykit-free-kaykit-character-animations-986fa4cfda73e869b8f8fdeabaac870917a504e9", 29768169),
    13056870558: ("kaykit-free-kaykit-block-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 11165827),
    13056800782: ("kaykit-free-kaykit-city-builder-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 9778056),
    13056600971: ("kaykit-free-kaykit-skeletons-986fa4cfda73e869b8f8fdeabaac870917a504e9", 16364665),
    13056556285: ("kaykit-free-kaykit-board-game-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 73543323),
    13056521725: ("kaykit-free-kaykit-rpg-tools-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 7707601),
    13056478494: ("kaykit-free-kaykit-space-base-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 11001251),
    13056473466: ("kaykit-free-kaykit-holiday-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 26629224),
    13056283025: ("kaykit-free-kaykit-forest-nature-986fa4cfda73e869b8f8fdeabaac870917a504e9", 12846807),
    13056168195: ("kaykit-free-kaykit-medieval-hexagon-986fa4cfda73e869b8f8fdeabaac870917a504e9", 70797244),
    13056128519: ("kaykit-free-kaykit-furniture-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 7548676),
    13056094966: ("kaykit-free-kaykit-dungeon-986fa4cfda73e869b8f8fdeabaac870917a504e9", 65841024),
    13055928674: ("kaykit-free-kaykit-platformer-986fa4cfda73e869b8f8fdeabaac870917a504e9", 47390152),
    13055703881: ("kaykit-free-kaykit-prototype-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 9968307),
    13055678971: ("kaykit-free-catalog-census-986fa4cfda73e869b8f8fdeabaac870917a504e9", 875),
    13055658758: ("kaykit-free-kaykit-fantasy-weapons-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 6731577),
    13055589066: ("kaykit-free-kaykit-halloween-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 11285744),
    13055583924: ("kaykit-free-kaykit-adventurers-986fa4cfda73e869b8f8fdeabaac870917a504e9", 26060947),
    13055329445: ("kaykit-free-kaykit-restaurant-bits-986fa4cfda73e869b8f8fdeabaac870917a504e9", 22669540),
}


def api(method: str, path: str, token: str, data=None):
    request = urllib.request.Request(
        "https://api.github.com/repos/" + REPO + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BUSTED-Artifact-Selective-Prune-v1"
        }, method=method,
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response) if response.status != 204 else {}

def main():
    if (os.environ.get("GITHUB_REPOSITORY") != REPO
        or os.environ.get("GITHUB_EVENT_NAME") != "push"
        or os.environ.get("GITHUB_REF") != "refs/heads/" + PRUNE_BRANCH
        or os.environ.get("BUSTED_PRUNE_APPLY") != "YES"):
        raise RuntimeError("STORAGE_PRUNE_SCOPE_GUARD")
    token=os.environ["GH_TOKEN"]
    artifacts=[]
    for page in range(1,101):
        record=api("GET",f"/actions/artifacts?per_page=100&page={page}",token)
        part=record.get("artifacts",[])
        artifacts.extend(part)
        if len(part)<100: break
    # Inventory only: these names are NOT a delete allowlist.
    source_candidates=[
        {"id":a["id"],"name":a["name"],"size":a.get("size_in_bytes",0),"created_at":a.get("created_at")}
        for a in artifacts if
            a.get("name","").startswith("kaykit-free-") or
            a.get("name","").startswith("corpus370-gltf2-source-rig-animation-") or
            a.get("name","").startswith("corpus370-truth-observation-") or
            a.get("name","").startswith("busted-pieta-v6-private-source-bundle")
    ]
    print("SOURCE_ARCHIVE_CANDIDATE_INDEX",json.dumps(source_candidates,sort_keys=True))
    # Read-only accounting across all pages; never infer deletion authority from a name prefix.
    totals=collections.defaultdict(lambda: [0,0])
    prefix_totals=collections.defaultdict(lambda: [0,0])
    for a in artifacts:
        sz=a.get("size_in_bytes",0)
        name=a.get("name","")
        totals[name][0]+=1
        totals[name][1]+=sz
        prefix="-".join(name.split("-")[:3])
        prefix_totals[prefix][0]+=1
        prefix_totals[prefix][1]+=sz
    print("ARTIFACT_INVENTORY_V2",json.dumps({
        "count":len(artifacts),
        "total_mib":round(sum(x.get("size_in_bytes",0) for x in artifacts)/1048576,2),
        "top_exact_names":[[n,q,round(b/1048576,2)] for n,(q,b) in sorted(totals.items(),key=lambda t:t[1][1],reverse=True)[:35]],
        "top_three_part_prefixes":[[n,q,round(b/1048576,2)] for n,(q,b) in sorted(prefix_totals.items(),key=lambda t:t[1][1],reverse=True)[:50]]
    },sort_keys=True))
    try:
        caches=api("GET","/actions/caches?per_page=100",token)
        entries=caches.get("actions_caches",[])
        print("CACHE_INVENTORY_V2",json.dumps({
            "count":caches.get("total_count"),
            "returned":len(entries),
            "returned_total_mib":round(sum(x.get("size_in_bytes",0) for x in entries)/1048576,2),
            "top_cache_prefixes":collections.Counter(x.get("key","").split("-")[0] for x in entries).most_common(10)
        },sort_keys=True))
    except urllib.error.HTTPError as err:
        print("CACHE_INVENTORY_UNAVAILABLE_HTTP",err.code)
    by_name=collections.defaultdict(list)
    for a in artifacts:
        if a.get("name") in ALLOWED_NAMES:
            by_name[a["name"]].append(a)
    now=dt.datetime.now(dt.timezone.utc)
    candidates=[]
    for name, group in by_name.items():
        group.sort(key=lambda a:a["created_at"], reverse=True)
        for a in group[KEEP_NEWEST_PER_NAME:]:
            age=(now-dt.datetime.fromisoformat(a["created_at"].replace("Z","+00:00"))).total_seconds()/86400
            if not a.get("expired",False) and age>=MIN_AGE_DAYS:
                candidates.append(a)
    for a in artifacts:
        expected = VERIFIED_ARCHIVED_ARTIFACTS.get(a.get("id"))
        if expected is None:
            continue
        if a.get("name") != expected[0] or a.get("size_in_bytes") != expected[1]:
            raise RuntimeError("STORAGE_ARCHIVE_ATTESTATION_MISMATCH:" + str(a.get("id")))
        age=(now-dt.datetime.fromisoformat(a["created_at"].replace("Z","+00:00"))).total_seconds()/86400
        if not a.get("expired",False) and age >= (1 if a.get("name") == "single-m-caa-main-evidence" else 7):
            candidates.append(a)
    print("VERIFIED_ARCHIVED_SOURCE_IDS",len(VERIFIED_ARCHIVED_ARTIFACTS))
    candidates.sort(key=lambda a:a["created_at"])
    print("BUSTED_STORAGE_PRUNE_ELIGIBLE",len(candidates))
    print("PRESERVED_ARTIFACTS",len(artifacts)-len(candidates))
    print("ELIGIBLE_MiB",round(sum(x["size_in_bytes"] for x in candidates)/1048576,2))
    removed=0
    freed=0
    errors=[]
    for a in candidates[:MAX_DELETIONS_PER_RUN]:
        try:
            api("DELETE",f"/actions/artifacts/{a['id']}",token)
            removed+=1
            freed+=a.get("size_in_bytes",0)
            print("DELETED_DISPOSABLE_ARTIFACT",a["id"],a["name"],a["size_in_bytes"])
        except urllib.error.HTTPError as err:
            errors.append((a["id"],err.code))
            print("DELETE_FAILED",a["id"],err.code)
            if err.code in (401,403,429): break
    print("BUSTED_STORAGE_PRUNE_RESULTS",json.dumps({
        "examined_artifacts":len(artifacts),
        "only_allowed_artifact_names":sorted(ALLOWED_NAMES),
        "eligible":len(candidates),
        "removed":removed,
        "freed_mebibytes":round(freed/1048576,2),
        "remaining_candidates":len(candidates)-removed,
        "errors":errors[:10],
        "protected_newest_per_name":KEEP_NEWEST_PER_NAME
    },sort_keys=True))
    if errors:
        raise RuntimeError("STORAGE_PRUNE_PARTIAL_ERROR")

if __name__=="__main__":
    main()
