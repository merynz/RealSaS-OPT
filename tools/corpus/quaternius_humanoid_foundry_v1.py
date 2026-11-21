#!/usr/bin/env python3
"""Quaternius Humanoid v1 source inventory / structural audit operator.

Read-only with respect to source Drive. No teacher qualification, training
admission, rig correctness, physical behavior, or license clearance is minted.
Use "inventory" first; use "audit" only where Blender is available.

Example:
  python tools/corpus/quaternius_humanoid_foundry_v1.py inventory \
      --out /content/drive/MyDrive/BUSTED_QUATERNIUS_HUMANOID_FOUNDRY_v1
  python tools/corpus/quaternius_humanoid_foundry_v1.py audit \
      --out /content/drive/MyDrive/BUSTED_QUATERNIUS_HUMANOID_FOUNDRY_v1 \
      --max-assets 30
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

SCHEMA = "BUSTED.QuaterniusHumanoidSourceCandidate.v1"
SOURCE_ROOT = "https://docs.google.com/document/d/1TRkRD_Tt0g3jEN_NSVJk4Mvx0seSTva6rtXK2xOhirw/edit"
# Explicit Drive folder IDs from the private inventory, not guessed paths.
PACKS = {
    "ultimate_animated_character": "1ZER9aJjcJNuzSGbLLjxD1QV3-wzupf80",
    "easy_enemy": "1EB-QLB8_Xf0PXxMlB8Ci2Szpgmefk4gp",
    "animated_dinosaurs": "1AialiADyCt3254CUVNxQEtHjbA9fgv0N",
    "animated_knight": "12_n2cb4EBuY-ReFkGBoH0vAtBw6lpfyU",
    "animated_monster": "1zkrZ3o2gi80mofRN7hMFi9UmDf2XdFlV",
    "farm_animal": "1lVMYALa783SR-UjRZZBqq8qD_9eYjS_h",
    "animated_fish": "1SZ_ztVdqI3jPMiX2pV28XNitcZknhk5O",
    "cube_world_kit": "1WQ7dZOfjwVol7gjGsJetKMK6IxnBLUUO",
    "cute_fish": "150SjI7Ku3_OGz21WaNn4BijCKOe9jlx7",
    "cute_animated_monsters": "1FEZAhuL8Myal9SzqbvGp-dxf9ps3syHh",
    "ultimate_animated_animals": "1kDni5LM36IgD6vYoOqZgkJIq_Lc9vt8p",
    "toon_shooter": "1fz7ZDOE5vKv3Rn5znKOzUDpM3QjwwMd3",
    "animated_mech": "1lEtyZJo1n0IAPZnjuTHFjQBL4t3kWCv6",
    "rpg_characters": "1n0x8uy-5UljMWxWXjhcNNKrj6QcE2yFS",
    "modular_outfits_fantasy": "1O5FWYAvmYYJsOqi60oAuaQJx2cgXEtFk",
    "bestiary": "1fIoatjmDLVsYyGSTTKcMyUqzpjo7nNNH",
    # Existing Quaternius sources outside the 16-pack root inventory.
    "ultimate_modular_men": "1gmpvIH0fUPkeEQuPk3YLFxo4HJI_AaAQ",
    "ultimate_modular_women": "1BhC0li4h4AGvl3cEoss2Y4PSO0IMXaM5",
    "ultimate_space_kit": "12MwarkFN8hmVliV0evZ1jOOKcIqA9zrp",
    "ultimate_monsters": "1YrB5Jsv98WYGlFj5H2u7HkAJS5XuXSz6",
    "platformer_kit": "1XK9_vK5pBK_nmUhfb6LpJbSFvLLgQOep",
}
MESH_TYPES = {".blend", ".glb", ".gltf", ".fbx"}
FORMAT_PRIORITY = {".blend": 0, ".glb": 1, ".gltf": 2, ".fbx": 3}
AUX_TOKENS = {
    "wing": ("wing", "feather"),
    "cape_cloak": ("cape", "cloak", "mantle"),
    "skirt": ("skirt", "dress", "robe"),
    "hair": ("hair", "ponytail", "braid"),
    "tail": ("tail",),
    "spring": ("jiggle", "spring", "soft", "physics"),
    "armor": ("armor", "armour", "pauldron", "shoulderpad"),
    "equipment": ("sword", "katana", "bow", "axe", "helmet", "shield", "weapon", "club"),
}
NON_SUBJECT_WORDS = (
    "license", "readme", "how to", "instruction", "texture", "material",
    "preview", "icon", "documentation",
)
EQUIPMENT_STEMS = ("sword", "katana", "helmet", "club", "shield", "bow",
                   "shortsword", "shoulderpads", "hat", "hair", "axe")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_key(pack: str, relative_path: str) -> str:
    """Stable file identity; deliberately NOT a claim of unique characters."""
    return "QTFILE_" + hashlib.sha256(
        (pack + "\n" + relative_path.casefold()).encode("utf8")
    ).hexdigest()[:20].upper()


def provisional_role(pack: str, relative_path: str) -> str:
    name = PurePosixPath(relative_path).stem.casefold()
    bits = re.sub(r"[^a-z0-9]+", " ", name).strip()
    path_bits = re.sub(r"[^a-z0-9]+", " ", relative_path.casefold())
    if any(s in bits for s in NON_SUBJECT_WORDS):
        return "DOCUMENT_OR_DEPENDENCY"
    if pack in {"animated_dinosaurs", "farm_animal", "animated_fish",
                "cute_fish", "ultimate_animated_animals"}:
        return "OUT_OF_SCOPE_MAIN_MORPHOLOGY_REVIEW"
    if pack == "modular_outfits_fantasy":
        return "GARMENT_PART_CANDIDATE"
    if pack == "bestiary" or "monster" in pack or "enemy" in pack:
        return "MORPHOLOGY_REVIEW"
    if (name.startswith(EQUIPMENT_STEMS) or
            "weapon" in path_bits or "equipment" in path_bits):
        return "AUXILIARY_PART_CANDIDATE"
    return "HUMANOID_STRUCTURE_REVIEW"


def inferred_capabilities(label: str) -> list[str]:
    # Search hints only. Never used as bone/skin/physical teacher truth.
    x = label.casefold()
    return sorted(k for k, aliases in AUX_TOKENS.items()
                  if any(alias in x for alias in aliases))


def drive_client():
    try:
        import google.auth
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError(
            "Google Drive client missing: install google-api-python-client google-auth"
        ) from exc
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def list_folder(client, folder_id: str) -> list[dict]:
    result = []
    token = None
    while True:
        query = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken,files(id,name,mimeType,size,md5Checksum,parents,webViewLink)",
            "pageSize": 1000, "pageToken": token,
            "supportsAllDrives": True, "includeItemsFromAllDrives": True,
        }
        page = client.files().list(**query).execute()
        result.extend(page.get("files", []))
        token = page.get("nextPageToken")
        if not token:
            break
    return sorted(result, key=lambda x: (x.get("name", "").casefold(), x["id"]))


def inventory(client) -> list[dict]:
    files = []
    for pack, root_id in PACKS.items():
        stack = [(root_id, "")]
        visited = set()
        while stack:
            folder_id, prefix = stack.pop()
            if folder_id in visited:
                continue
            visited.add(folder_id)
            for f in list_folder(client, folder_id):
                name = f["name"]
                if name in {".", ".."} or "/" in name or "\\" in name:
                    raise ValueError("UNSAFE_DRIVE_FILENAME")
                rel = str(PurePosixPath(prefix) / name)
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    stack.append((f["id"], rel))
                else:
                    ext = Path(name).suffix.lower()
                    files.append({
                        "file_id": f["id"], "file_key": source_key(pack, rel),
                        "pack": pack, "relative_path": rel,
                        "mime_type": f["mimeType"], "bytes": int(f.get("size", 0)),
                        "provider_md5": f.get("md5Checksum"),
                        "file_url": f.get("webViewLink"),
                        "extension": ext,
                        "role_hint": provisional_role(pack, rel),
                        "auxiliary_name_hints": inferred_capabilities(rel),
                        "source_rights_qualified": False,
                        "training_admission": False,
                    })
    return sorted(files, key=lambda x: (x["pack"], x["relative_path"].casefold()))


def selections(files: list[dict]) -> list[dict]:
    """One preferred transport per proposed identity, no duplicate counting."""
    candidates = [f for f in files if f["extension"] in MESH_TYPES]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for f in candidates:
        relative = PurePosixPath(f["relative_path"])
        parent = relative.parent
        # Drop *format directories* only; keep character/categorization directories.
        dirs = [p for p in parent.parts
                if p.casefold() not in {"gltf", "glb", "fbx", "blend", "blender",
                                        "blend files", "gltf files", "fbx files"}]
        stem = relative.stem.casefold()
        if stem in {"scene", "model", "character"} and dirs:
            stem = dirs[-1].casefold()
        proposed_identity = "/".join(dirs + [stem])
        groups[(f["pack"], proposed_identity)].append(f)
    chosen = []
    for (pack, identity), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (FORMAT_PRIORITY[r["extension"]],
                                 r["relative_path"], r["file_id"]))
        winner = rows[0]
        chosen.append({
            "asset_key": "QTASSET_" + hashlib.sha256(
                (pack + "\n" + identity).encode("utf8")
            ).hexdigest()[:20].upper(),
            "pack": pack, "provisional_identity": identity,
            "preferred": winner["file_key"],
            "alternates": [r["file_key"] for r in rows[1:]],
            "preferred_path": winner["relative_path"],
            "role_hint": winner["role_hint"],
            "name_only_auxiliary_hints": winner["auxiliary_name_hints"],
            "subject_count_verified": False,
            "skeleton_qualified": False, "skin_qualified": False,
            "motion_qualified": False, "appearance_qualified": False,
            "mechanics_qualified": False, "training_admission": False,
        })
    return chosen


def cached_bytes_match(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    expected_md5 = entry.get("provider_md5")
    if not expected_md5:
        # Unknown provider digest must be downloaded again before reuse.
        return False
    digest = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_md5.lower()


def download(client, entry: dict, path: Path) -> None:
    from googleapiclient.http import MediaIoBaseDownload
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    request = client.files().get_media(fileId=entry["file_id"])
    with temp.open("wb") as fp:
        downloader = MediaIoBaseDownload(fp, request, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    expected = entry["bytes"]
    if (expected and temp.stat().st_size != expected) or (
        entry.get("provider_md5") and not cached_bytes_match(
            temp, entry
        )
    ):
        temp.unlink(missing_ok=True)
        raise ValueError("SOURCE_PROVIDER_BYTE_MISMATCH")
    temp.replace(path)


def prepare_gltf_dependencies(client, entry: dict, index: dict, path: Path) -> None:
    # Only relative, explicitly listed buffer/image URIs are eligible.
    if entry["extension"] != ".gltf":
        return
    document = json.loads(path.read_text("utf-8"))
    root = PurePosixPath(entry["relative_path"]).parent
    for row in document.get("buffers", []) + document.get("images", []):
        uri = row.get("uri", "")
        if not uri or uri.startswith("data:"):
            continue
        uri = uri.split("?", 1)[0]
        if "%" in uri:
            from urllib.parse import unquote
            uri = unquote(uri)
        rel = PurePosixPath(uri)
        if rel.is_absolute() or any(p in {"..", "."} for p in rel.parts):
            raise ValueError("UNSAFE_GLTF_DEPENDENCY")
        dependency = str(root / rel)
        match = index.get((entry["pack"], dependency))
        if match is None:
            raise ValueError("MISSING_GLTF_DEPENDENCY: " + dependency)
        dep_path = path.parent / Path(*rel.parts)
        if not cached_bytes_match(dep_path, match):
            download(client, match, dep_path)


def audit(client, out: Path, files: list[dict], assets: list[dict],
          blender: str, limit: int, retry_abstained: bool = False) -> dict:
    index = {(f["pack"], f["relative_path"]): f for f in files}
    file_by_key = {f["file_key"]: f for f in files}
    worker = Path(__file__).with_name("quaternius_blender_probe_v1.py").resolve()
    if not worker.is_file():
        raise FileNotFoundError("MISSING_BLENDER_PROBE: " + str(worker))
    command = shutil.which(blender) if not Path(blender).is_file() else blender
    if not command:
        raise RuntimeError("Blender executable not found; inventory is still usable")
    attempts = 0
    status = Counter()
    # Prioritize actual humanoid/garment work over animal/archive review.
    priority = {
        "HUMANOID_STRUCTURE_REVIEW": 0,
        "GARMENT_PART_CANDIDATE": 1,
        "AUXILIARY_PART_CANDIDATE": 2,
        "MORPHOLOGY_REVIEW": 3,
        "OUT_OF_SCOPE_MAIN_MORPHOLOGY_REVIEW": 4,
    }
    queue = sorted(assets, key=lambda a: (
        priority.get(a["role_hint"], 9), a["pack"],
        a["preferred_path"].casefold()))
    for asset in queue:
        if limit > 0 and attempts >= limit:
            break
        entry = file_by_key[asset["preferred"]]
        if entry["extension"] not in MESH_TYPES:
            continue
        audit_file = out / "source_audits" / (asset["asset_key"] + ".json")
        cache = out / "source_cache" / asset["asset_key"]
        source = cache / Path(entry["relative_path"]).name
        if audit_file.exists():
            previous = json.loads(audit_file.read_text())
            if (not retry_abstained and previous.get("status") == "ABSTAIN" and
                    previous.get("source_file_id") == entry["file_id"] and
                    previous.get("source_size") == entry["bytes"] and
                    previous.get("source_provider_md5") == entry.get("provider_md5")):
                status["PRIOR_ABSTAIN_SKIPPED"] += 1
                continue
            if (previous.get("source_file_id") == entry["file_id"] and
                    previous.get("source_size") == entry["bytes"] and
                    previous.get("source_provider_md5") == entry.get("provider_md5") and
                    cached_bytes_match(source, entry) and
                    previous.get("source_sha256") == sha256(source)):
                status["EXISTING"] += 1
                continue
        attempts += 1
        try:
            if not cached_bytes_match(source, entry):
                download(client, entry, source)
            prepare_gltf_dependencies(client, entry, index, source)
            digest = sha256(source)
            report = out / "work" / (asset["asset_key"] + ".json")
            report.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(
                [str(command), "-b", "--disable-autoexec",
                 "--python-exit-code", "12", "--python", str(worker), "--",
                 "--source", str(source), "--out", str(report)],
                capture_output=True, text=True, timeout=180,
                check=False,
            )
            if p.returncode or not report.is_file():
                raise RuntimeError(
                    "BLENDER_PROBE_FAILED: " +
                    (p.stderr or p.stdout)[-1200:]
                )
            result = json.loads(report.read_text())
            result.update({
                "source_asset_key": asset["asset_key"],
                "source_file_id": entry["file_id"],
                "source_size": entry["bytes"],
                "source_provider_md5": entry.get("provider_md5"),
                "source_sha256": digest,
                "source_path": entry["relative_path"], "pack": entry["pack"],
                "source_rights_qualified": False, "training_admission": False,
            })
            status[result.get("status", "UNCLASSIFIED")] += 1
        except Exception as exc:
            result = {
                "schema": "BUSTED.QuaterniusStructuralProbe.v1",
                "source_asset_key": asset["asset_key"],
                "source_file_id": entry["file_id"],
                "source_size": entry["bytes"],
                "source_provider_md5": entry.get("provider_md5"),
                "pack": entry["pack"], "source_path": entry["relative_path"],
                "status": "ABSTAIN", "reason": str(exc)[:1500],
                "training_admission": False,
            }
            status["ABSTAIN"] += 1
        write_json(audit_file, result)
    return {"attempts_this_run": attempts, "statuses": dict(sorted(status.items()))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inventory", "audit"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blender", default="blender")
    p.add_argument("--retry-abstained", action="store_true",
                   help="Retry previously ABSTAINed source imports")
    p.add_argument("--max-assets", type=int, default=25,
                   help="Max asset probes for this run; 0 audits all")
    args = p.parse_args()
    if args.max_assets < 0:
        p.error("--max-assets must be >= 0")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "inventory":
        client = drive_client()
        files = inventory(client)
        assets = selections(files)
        write_json(args.out / "source_index.json", {
            "schema": SCHEMA, "mode": "DRIVE_METADATA_ONLY",
            "inventory_reference": SOURCE_ROOT, "files": files,
            "source_bytes_verified": False, "training_admission": False,
        })
        write_json(args.out / "asset_candidates.json", {
            "schema": "BUSTED.QuaterniusProvisionalAssetCluster.v1",
            "assets": assets, "asset_identity_verified": False,
            "training_admission": False,
        })
        with (args.out / "candidate_roster.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=[
                "asset_key", "pack", "provisional_identity", "preferred_path",
                "role_hint", "name_only_auxiliary_hints",
                "subject_count_verified", "training_admission"])
            writer.writeheader()
            for a in assets:
                writer.writerow({k: (";".join(a[k]) if isinstance(a[k], list)
                                    else a[k]) for k in writer.fieldnames})
        summary = {
            "schema": "BUSTED.QuaterniusHumanoidInventorySummary.v1",
            "indexed_file_count": len(files),
            "provisional_asset_cluster_count": len(assets),
            "role_hints": dict(Counter(a["role_hint"] for a in assets)),
            "warnings": ["Filename/grouping are not source graph qualification",
                         "Known prior 103 count is a pretriage estimate, not an admission",
                         "ZIP archives require unpack and separate audit"],
            "training_admission": False,
        }
    else:
        index_path = args.out / "source_index.json"
        assets_path = args.out / "asset_candidates.json"
        source = json.loads(index_path.read_text())
        selected = json.loads(assets_path.read_text())
        if source["schema"] != SCHEMA:
            raise ValueError("SOURCE_INDEX_SCHEMA_MISMATCH")
        client = drive_client()
        summary = audit(client, args.out, source["files"], selected["assets"],
                        args.blender, args.max_assets, args.retry_abstained)
        summary.update(schema="BUSTED.QuaterniusStructuralAuditSummary.v1",
                       training_admission=False)
    write_json(args.out / ("inventory_summary.json" if args.mode == "inventory"
                           else "audit_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
