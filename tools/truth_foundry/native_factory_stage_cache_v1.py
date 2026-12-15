"""V78 stage-cache pattern adapted to current immutable owner candidates.

Separate retained delivery adoption from newly executed stages. Content and
operator/runtime identity are explicit; no candidate becomes a reviewed teacher.
"""
from hashlib import sha256
import errno
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


def _need(ok, why):
    if not ok:
        raise ValueError('FACTORY_STAGE_CACHE_' + why)


def _sha(p):
    with Path(p).open('rb') as f:
        h = sha256()
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _pin(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _file(root, name):
    p = PurePosixPath(name)
    _need(p.parts and not p.is_absolute() and p.as_posix() == name
          and '..' not in p.parts and '\\' not in name, 'FILE_ADDRESS')
    root = Path(root).resolve(strict=True)
    f = root.joinpath(*p.parts)
    _need(f.is_file() and f.resolve() == f, 'FILE_DOMAIN:' + name)
    return f


def _files(root):
    root = Path(root).resolve(strict=True)
    rows = {}
    for p in sorted(root.rglob('*')):
        _need(not p.is_symlink(), 'SYMLINK')
        if p.is_file():
            name = p.relative_to(root).as_posix()
            rows[name] = _sha(_file(root, name))
    return rows


def _authority(report):
    _need(type(report) is dict and report.get('teacher_admission') is False
          and report.get('training_admission') is False, 'CANDIDATE_AUTHORITY')


def _identity(stage, source_asset_sha256, inputs, operator_sha256, runtime_sha256, settings):
    _need(isinstance(stage, str) and stage and _pin(source_asset_sha256)
          and _pin(operator_sha256) and _pin(runtime_sha256)
          and type(inputs) is dict and inputs and all(_pin(v) for v in inputs.values())
          and type(settings) is dict, 'IDENTITY')
    return dict(schema='BUSTED.FactoryStageFingerprint.v1', stage=stage,
                source_asset_sha256=source_asset_sha256, input_sha256=inputs,
                operator_sha256=operator_sha256, runtime_sha256=runtime_sha256,
                settings=settings, teacher_admission=False, training_admission=False)


def _verified(root, identity):
    path = Path(root)
    receipt_path = _file(path, 'CACHE_RECEIPT.json')
    r = json.loads(receipt_path.read_text())
    _authority(r)
    _need(r['identity'] == identity and r['fingerprint'] == _digest(identity), 'FINGERPRINT')
    _need(_files(path / 'payload') == r['files'], 'OUTPUT_BYTES')
    _need(set(p.name for p in path.iterdir()) == {'payload', 'CACHE_RECEIPT.json'}, 'OUTPUT_DOMAIN')
    _authority(r['owner_report'])
    return dict(path=str(path), fingerprint=r['fingerprint'],
                receipt_sha256=_sha(receipt_path), report=r['owner_report'],
                teacher_admission=False, training_admission=False)


def _install(cache_root, identity, build):
    root = Path(cache_root); root.mkdir(parents=True, exist_ok=True)
    dst = root / _digest(identity)
    if dst.exists():
        # Corrupt evidence is held, not overwritten or silently recomputed.
        return dict(_verified(dst, identity), state='REUSED_VERIFIED')
    temp = Path(tempfile.mkdtemp(prefix='.stage_', dir=root))
    try:
        payload = temp / 'payload'; payload.mkdir()
        report = build(payload)
        _authority(report)
        files = _files(payload)
        _need(bool(files), 'EMPTY_OUTPUT')
        receipt = dict(schema='BUSTED.FactoryStageCacheReceipt.v1', identity=identity,
                       fingerprint=_digest(identity), files=files, owner_report=report,
                       visual_review_required=True, mathematical_review_required=True,
                       teacher_admission=False, training_admission=False)
        (temp / 'CACHE_RECEIPT.json').write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False))
        _verified(temp, identity)
        if dst.exists():
            return dict(_verified(dst, identity), state='REUSED_VERIFIED')
        try:
            os.rename(temp, dst)
        except OSError as e:
            if e.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return dict(_verified(dst, identity), state='REUSED_VERIFIED')
        return dict(_verified(dst, identity), state='BUILT_VERIFIED')
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def execute_cached_factory_stage_v1(*, cache_root, stage, source_asset_sha256,
        input_paths, expected_input_sha256, operator_sha256, runtime_sha256, settings, build):
    """Execute an existing owner only for a new exact dependency fingerprint.

    Build receives a private output directory and returns its candidate report.
    Caller supplies actual transitive operator and runtime pins; this helper
    does not claim cross-runtime equivalence or independent review.
    """
    _need(set(input_paths) == set(expected_input_sha256), 'INPUT_SET')
    for k, p in input_paths.items():
        _need(_sha(p) == expected_input_sha256[k], 'INPUT_BYTES:' + k)
    identity = _identity(stage, source_asset_sha256, expected_input_sha256,
                         operator_sha256, runtime_sha256, settings)
    def produce(p):
        result = build(p)
        for k, source in input_paths.items():
            _need(_sha(source) == expected_input_sha256[k], 'INPUT_CHANGED_DURING_BUILD:' + k)
        return result
    return _install(cache_root, identity, produce)


def adopt_retained_factory_stage_v1(*, cache_root, delivery_root, expected_delivery_sha256,
        stage, source_asset_sha256, selected_files, binding):
    """Index selected, externally pinned candidate bytes; never rerun an owner.

    Retained identity is the original delivery, not a new execution fingerprint.
    Binding is an explicit caller-provided source/plan/binder provenance record;
    it is not itself authority. Current owner review remains necessary.
    """
    receipt = _file(delivery_root, 'DELIVERY.json')
    _need(_pin(expected_delivery_sha256) and _sha(receipt) == expected_delivery_sha256, 'DELIVERY_PIN')
    d = json.loads(receipt.read_text()); _authority(d)
    _need(type(selected_files) is list and selected_files and len(set(selected_files)) == len(selected_files)
          and set(selected_files) <= set(d['files']) and type(binding) is dict
          and binding.get('source_asset_sha256') == source_asset_sha256, 'RETAINED_SELECTION')
    pins = {name: d['files'][name] for name in selected_files}
    for name, pin in pins.items():
        _need(_pin(pin) and _sha(_file(delivery_root, name)) == pin, 'RETAINED_BYTES:' + name)
    identity = _identity('RETAINED:' + stage, source_asset_sha256,
                         dict(pins, **{'DELIVERY.json': expected_delivery_sha256}),
                         _digest({'retained_repo_commit': d['repo_commit']}),
                         _digest({'runtime': 'RETAINED_EXACT_BYTES_NOT_REEXECUTED'}), binding)
    def produce(p):
        # Keep original immutable output at its existing location. No large
        # geometry, image or ray-array duplication in Drive.
        (p / 'RETAINED_REFERENCE.json').write_text(json.dumps(
            dict(delivery_sha256=expected_delivery_sha256, files=pins),
            sort_keys=True, indent=2))
        return dict(schema='BUSTED.FactoryRetainedStageCandidate.v1',
                    original_delivery_sha256=expected_delivery_sha256,
                    original_repo_commit=d['repo_commit'], binding=binding,
                    owner_reexecuted=False, teacher_admission=False, training_admission=False)
    return dict(_install(cache_root, identity, produce),
                retained_payload_root=str(Path(delivery_root).resolve()),
                retained_files=pins)
