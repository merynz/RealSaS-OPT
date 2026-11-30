"""First97 restore-aware read-only native teacher family addressing.

The historical restore is accepted only with its pinned summary and worklist
and byte-identical baseline report, never by fabricating a receipt.
"""
from pathlib import Path
import functools, hashlib, json
RESTORE_SHA='f6c631a8c0f69997cc1b22d42af626c779ac67ceb43be2edfdd830f47a191e01'
WORKLIST_SHA='709c0a93192590792439998eb706cfbd5d25b0abffe80dcf8411afa45b0184a4'
BASE_SHA='9dd7c229ca5b0954118c1eafeef7b80a660f5b7b1b03e74e70d5b07bc6afd70c'
REC_SHA='71ef729f4e3726fa624649df783ae2ecabe3f5450e052cbb20a701150591cffa'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,msg):
    if not ok:raise ValueError('UNIFIED_FAMILY_'+msg)
def read(p):return json.loads(Path(p).read_text())
def restore_root(baseline):
    return Path(baseline).parent.parent/'BUSTED_FIRST97_MISSING_TEACHER_RESTORE_e882f72'

@functools.lru_cache(maxsize=4)
def tables(baseline,recovery):
    baseline,recovery=Path(baseline),Path(recovery)
    restore=restore_root(baseline)
    bp,rp,sp,wp=baseline/'SUMMARY.json',recovery/'SUMMARY.json',restore/'SUMMARY.json',restore/'REQUALIFIED_WORKLIST.json'
    for p,h in ((bp,BASE_SHA),(rp,REC_SHA),(sp,RESTORE_SHA),(wp,WORKLIST_SHA)):need(sha(p)==h,'SUMMARY_HASH:'+str(p))
    b,r,s,w=map(read,(bp,rp,sp,wp));need(w['restore_summary_sha256']==RESTORE_SHA,'WORKLIST_RESTORE_LINEAGE')
    need(r['baseline_summary_sha256']==BASE_SHA and r['baseline_untouched'] is True and all(x['teacher_admission'] is False for x in (b,r,s,w)),'SUMMARY_AUTHORITY')
    return restore,{x['scope']:x for x in b['rows']},{(x['scope'],x['family']):x for x in r['rows']},{(x['scope'],x['family']):x for x in s['rows']},{x['scope']:x for x in w['rows']}

def resolution_pins(baseline,recovery,*outputs):
    restore=restore_root(baseline)
    if not restore.is_dir():return dict(resolver_sha256=sha(__file__),restore_summary_sha256=None,restore_worklist_sha256=None)
    for p in outputs:
        p=Path(p).resolve();r=restore.resolve()
        need(not p.is_relative_to(r) and not r.is_relative_to(p),'OUTPUT_OVERLAP')
    tables(Path(baseline),Path(recovery))
    return dict(resolver_sha256=sha(__file__),restore_summary_sha256=RESTORE_SHA,restore_worklist_sha256=WORKLIST_SHA)

def resolve_family(baseline,recovery,scope,family):
    baseline,recovery=Path(baseline),Path(recovery)
    need(family in ('frame','surface') and Path(scope).name==scope and scope not in ('.','..'),'ADDRESS')
    # Non-restore installations retain the original baseline/recovery resolver;
    # the downstream binder remains the authority for their receipt checks.
    if not restore_root(baseline).is_dir():
        br={x['scope']:x for x in read(baseline/'SUMMARY.json')['rows']}
        meta=br[scope]['families'][family]
        if meta['state']=='NUMERIC_CANDIDATE':
            return baseline/family/scope,meta.get('report_sha256'),'baseline'
        rr=read(recovery/'SUMMARY.json')
        need(meta['state']=='HOLD','BASELINE_STATE')
        matches=[x for x in rr.get('rows',[]) if x['scope']==scope and x['family']==family]
        need(len(matches)==1 and matches[0]['state']=='NUMERIC_CANDIDATE' and matches[0]['baseline_reason']==meta['reason'],'RECOVERY_ROW')
        return recovery/family/scope,matches[0]['report_sha256'],'recovery'
    restore,br,rr,sr,wr=tables(baseline,recovery);meta=br[scope]['families'][family];w=wr[scope]
    if meta['state']=='NUMERIC_CANDIDATE':
        folder=baseline/family/scope;receipt_name='FACTORY_RECEIPT.json';origin='baseline'
        if not (folder/receipt_name).is_file() or not (folder/'REPORT.json').is_file():
            q=sr.get((scope,family),{});need(q.get('state')=='RESTORED_NUMERIC_CANDIDATE' and q.get('historical_report_byte_match') is True and q.get('original_report_sha256')==q.get('report_sha256')==meta['report_sha256'],'RESTORE_HISTORY:'+scope+':'+family)
            folder=restore/family/scope;origin='restore'
            need(sha(folder/receipt_name)==q['receipt_sha256']==w['families'][family]['receipt_sha256'],'RESTORE_RECEIPT_HASH')
    else:
        need(meta['state']=='HOLD','BASELINE_STATE');orig=meta;meta=rr[(scope,family)]
        need(meta['state']=='NUMERIC_CANDIDATE' and meta['baseline_reason']==orig['reason'],'RECOVERY_ROW')
        folder=recovery/family/scope;receipt_name='RECOVERY_RECEIPT.json';origin='recovery'
    rec=read(folder/receipt_name);ident=rec['identity'];rp=folder/'REPORT.json';rep=read(rp)
    need(rec['teacher_admission'] is False and ident['native_receipt_sha256']==w['native_receipt_sha256'] and rec['files']['REPORT.json']==meta['report_sha256']==sha(rp),'RECEIPT_REPORT_LINEAGE')
    if origin=='recovery':need(ident['scope']==scope and ident['family']==family and ident['baseline_summary_sha256']==BASE_SHA,'RECOVERY_IDENTITY')
    else:need(rec['schema']=='BUSTED.First97NativeTeacherFactory.v1' and rec['family']==family and rec['state']=='NUMERIC_CANDIDATE' and ident['source_asset_sha256']==w['source_asset_sha256'],'FACTORY_IDENTITY')
    need(rep['native_receipt_sha256']==w['native_receipt_sha256'] and rep['source_asset_sha256']==w['source_asset_sha256'] and rep['teacher_admission'] is False and rep['model_batch_bound'] is False,'REPORT_IDENTITY')
    if family=='surface':need((folder/'NATIVE_SURFACE_TARGETS.npz').is_file() and rec['files']['NATIVE_SURFACE_TARGETS.npz']==rep['targets_sha256'],'SURFACE_PAYLOAD_PIN')
    return folder,meta['report_sha256'],origin
