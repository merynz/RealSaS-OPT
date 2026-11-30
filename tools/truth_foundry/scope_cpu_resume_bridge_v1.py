"""Read-only import of the pinned CPU scope run into a separate CUDA root."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

LEGACY_COMMIT='a7bc2af34c1ec0ee281cea484c752481b3274563'
FILES=('FRAME_REVIEW.json','fields/REPORT.json','fields/SCOPED_FIELD_TARGETS.npz')


def legacy_operator_hash_v1(checkout, operators):
    """Derive trusted old provenance from Git objects, not mutable worktree."""
    root=Path(checkout).resolve()
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args])
    if git('rev-parse',LEGACY_COMMIT+'^{commit}').decode().strip()!=LEGACY_COMMIT:
        raise ValueError('LEGACY_COMMIT_DRIFT')
    paths={n:'tools/truth_foundry/'+n for n in operators}
    paths['compiler_intersection']='compiler/realsas_compiler_core/dynamic_geometry_integrity_v2.py'
    hashes={n:sha256(git('show',LEGACY_COMMIT+':'+p)).hexdigest() for n,p in paths.items()}
    return sha256(json.dumps(hashes,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _sha(path):
    with path.open('rb') as f:return sha256_file(f)


def sha256_file(f):
    from hashlib import file_digest
    return file_digest(f,'sha256').hexdigest()


def validate_candidate_v1(folder,key):
    folder=Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('SCOPE_IMPORT_DIRECTORY')
    root=folder.resolve()
    for name in ('FACTORY_RECEIPT.json',*FILES):
        p=folder/name
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError('SCOPE_IMPORT_FILE:'+name)
    r=json.loads((folder/'FACTORY_RECEIPT.json').read_text())
    if (any(r.get(k)!=v for k,v in key.items()) or r.get('teacher_admission') is not False
            or r.get('model_batch_bound') is not False):
        raise ValueError('SCOPE_IMPORT_IDENTITY')
    for name in FILES:
        if _sha(folder/name)!=r['files'].get(name):
            raise ValueError('SCOPE_IMPORT_HASH:'+name)
    for name in ('scope_count','pairs','signed_candidate_pairs'):
        if type(r.get(name)) is not int or r[name]<0:
            raise ValueError('SCOPE_IMPORT_COUNT:'+name)
    if r['scope_count']<1 or r['pairs']<1 or r['signed_candidate_pairs']>r['pairs']:
        raise ValueError('SCOPE_IMPORT_COVERAGE')
    frame=json.loads((folder/FILES[0]).read_text())
    report=json.loads((folder/FILES[1]).read_text())
    for obj in (frame,report):
        if (obj.get('native_receipt_sha256')!=key['native_receipt_sha256']
                or obj.get('teacher_admission') is not False
                or obj.get('model_batch_bound') is not False):
            raise ValueError('SCOPE_IMPORT_AUTHORITY')
    if (frame['review_candidate'].get('inventory_complete') is not False
            or report.get('review')!=frame['review_candidate']
            or report.get('targets_sha256')!=r['files'][FILES[2]]
            or report.get('scope_count')!=r['scope_count'] or report.get('pairs')!=r['pairs']
            or sum(x['signed_pairs'] for x in report['rows'])!=r['signed_candidate_pairs']):
        raise ValueError('SCOPE_IMPORT_REPORT_DRIFT')
    return r


def import_candidate_v1(source,target,key):
    source,target=Path(source),Path(target)
    if target.exists() or target.is_symlink():
        raise ValueError('SCOPE_IMPORT_TARGET_EXISTS')
    original=validate_candidate_v1(source,key)
    original_hash=_sha(source/'FACTORY_RECEIPT.json')
    with tempfile.TemporaryDirectory(prefix='.cpu-import-',dir=target.parent) as tmp:
        stage=Path(tmp)/'actor';stage.mkdir()
        for name in ('FACTORY_RECEIPT.json',*FILES):
            p=stage/name;p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,p)
        copied=validate_candidate_v1(stage,key)
        if original!=copied or _sha(stage/'FACTORY_RECEIPT.json')!=original_hash:
            raise ValueError('SCOPE_IMPORT_RECEIPT_DRIFT')
        stage.rename(target)
    return copied
