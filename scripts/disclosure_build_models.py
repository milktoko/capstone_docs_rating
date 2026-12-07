"""One-time export of the accepted 공개 재분류 (disclosure) models from the research workspace into this web app.
Only for the server that has the research folder; anywhere else train from the 과거 기록 저장소: scripts/disclosure_train.py.

Reads the research workspace READ-ONLY and writes plain sklearn/numpy/json files, so the web app never imports
research code. Run once per server (needs read access to the research tree):

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/disclosure_build_models.py --research <연구 폴더>

Outputs
  models/disclosure/   model weights and coefficients (word lists come from past titles: never in git) -> back up
  var/disclosure/cases.sqlite  past records 2017~2024 with the specialists' final 공개구분 (titles: personal data)
                               -> back up, never copy to laptops. New years are added in the app (과거 기록 저장소).
Accepted system: decision v8.anchor_department seed 20261116, evidence v10 reason model + v11.2 topic rules.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'models/disclosure'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--research', required=True, help='연구 폴더(읽기만 함)')
    ap.add_argument('--skip-pool', action='store_true')
    ap.add_argument('--reseed', action='store_true', help='write the research years into cases.sqlite again')
    a = ap.parse_args()
    proj = Path(a.research) / 'projects/disclosure'
    E = proj / 'artifacts/experiments'
    sys.path.insert(0, str(proj))  # research classes are needed only to unpickle the frozen files here
    sys.dont_write_bytecode = True

    run = lambda m: E / f'research_v5_selective/runs/main/{m}/seed20261116'
    prov = json.loads((E / 'research_v10_evidence_20261113/baseline/provenance.json').read_text())['source_sha256']
    sources = {}

    def src(path, check=True):
        path = Path(path)
        digest = sha(path)
        if check and str(path) in prov and prov[str(path)] != digest:
            raise SystemExit(f'source changed: {path}')
        sources[str(path)] = digest
        return path

    (OUT / 'decision').mkdir(parents=True, exist_ok=True)
    (OUT / 'evidence').mkdir(parents=True, exist_ok=True)
    (OUT / 'explain').mkdir(parents=True, exist_ok=True)

    # ---- decision: base models, selector, department calibrator, policy
    lr = joblib.load(src(run('lr_C1_balanced') / 'model/state.joblib'))
    f = lr['features']
    joblib.dump({'char': f.char, 'word': f.word, 'category': f.category, 'classifier': lr['classifier']},
                OUT / 'decision/lexical.joblib', compress=3)
    bge = joblib.load(src(run('bge_linear_C1') / 'model/state.joblib'))
    assert bge['features'].scaled is False and bge['features'].encoder.representation == 'semantic_normalized'
    joblib.dump({'classifier': bge['classifier']}, OUT / 'decision/bge_head.joblib', compress=3)
    v7 = json.loads(src(E / 'research_v7_support_20261113/results/main/seed20261116/selector_selected/result.json', False).read_text())
    sel = v7['selection']
    assert sel['candidate']['id'] == 'selector_disagreement_C1'
    selector = joblib.load(src(sel['selection_model']))
    joblib.dump(selector, OUT / 'decision/selector.joblib', compress=3)
    dep = joblib.load(src(E / 'research_v8_review_reduction_20261113/calibrators/main/seed20261116/anchor_department.joblib'))
    joblib.dump({'scaler': dep.scaler, 'encoder': dep.encoder, 'model': dep.model}, OUT / 'decision/department.joblib', compress=3)
    v8 = json.loads(src(E / 'research_v8_review_reduction_20261113/results/main/seed20261116/anchor_department/result.json').read_text())
    alone = {}
    for key, m in (('lr', 'lr_C1_balanced'), ('bge', 'bge_linear_C1'), ('roberta', 'roberta_base_lr1e5')):
        r = json.loads(src(E / f'research_v7_support_20261113/results/main/seed20261116/baseline__{m}/result.json', False).read_text())
        alone[key] = {'slope': r['selection']['calibrator']['slope'], 'intercept': r['selection']['calibrator']['intercept'],
                      'threshold': r['policy']['threshold']}
    qdir = E / 'research_v7_support_20261113/queues/main/seed20261116/selector_selected'
    anchors = npz(src(qdir / 'cdf_anchors.npz', False))
    weights = json.loads(src(qdir / 'selection_receipt.json', False).read_text())['chosen']['weights']
    np.savez_compressed(OUT / 'explain/queue_anchors.npz', **{k: anchors[k] for k in ('roberta', 'lr', 'bge')})
    config = {
        'model_id': 'v8.anchor_department', 'seed': 20261116,
        'selector_calibrator': {'slope': sel['calibrator']['slope'], 'intercept': sel['calibrator']['intercept']},
        'threshold': v8['policy']['threshold'], 'v7_threshold': v7['policy']['threshold'],
        'departments': [str(x) for x in dep.encoder.categories_[0]],
        'alone': alone, 'queue_weights': weights,
        'bge': {'max_seq_length': 256, 'batch_size': 64, 'dtype_cuda': 'bfloat16', 'normalize': True},
        'roberta': {'max_length': 256, 'batch_size': 32, 'autocast_cuda': 'bfloat16'},
        'policy_metrics_2022': v8['policy']['metrics'],
    }
    (OUT / 'decision/config.json').write_text(json.dumps(config, ensure_ascii=False, indent=1))

    rdir = run('roberta_base_lr1e5') / 'model'
    (OUT / 'decision/roberta').mkdir(exist_ok=True)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        shutil.copy2(src(rdir / name), OUT / 'decision/roberta' / name)
    weights_path = rdir / 'model.safetensors'
    try:
        src(weights_path)
        shutil.copy2(weights_path, OUT / 'decision/roberta/model.safetensors')
        roberta_ok = True
    except PermissionError:
        roberta_ok = False
        print('WARNING: RoBERTa weights are not readable; disclosure judging stays disabled until they are copied:',
              weights_path, file=sys.stderr)

    # ---- evidence: reason (호) heads (the criteria inventory and topic rules are in git: data/disclosure/)
    reason = joblib.load(src(E / 'research_v10_evidence_20261113/supervision/main/bge/model.joblib', False))
    assert reason.features.representation == 'semantic_normalized'
    joblib.dump({int(c): m for c, m in reason.models.items()}, OUT / 'evidence/reason_heads.joblib', compress=3)
    thresholds = json.loads(src(E / 'research_v10_evidence_20261113/supervision/main/selection.json', False).read_text())['thresholds']
    (OUT / 'evidence/reason_thresholds.json').write_text(json.dumps(thresholds))

    # ---- self-check: the exported chain reproduces the frozen 2024 decisions from the stored base logits
    raw = {k: npz(run(m) / 'test_raw.npz') for k, m in (('lr', 'lr_C1_balanced'), ('bge', 'bge_linear_C1'), ('roberta', 'roberta_base_lr1e5'))}
    r, l, b = raw['roberta']['raw_logit'], raw['lr']['raw_logit'], raw['bge']['raw_logit']
    test = jsonl(E / 'research_v5_selective/data/main/test_inputs.jsonl')
    sys.path.insert(0, str(ROOT))
    from app.disclosure.decision import chain
    from scipy import sparse  # noqa: F401
    out = chain(r, l, b, [x['metadata'] for x in test], selector, config,
                {'scaler': dep.scaler, 'encoder': dep.encoder, 'model': dep.model})
    ref = npz(E / 'research_v8_review_reduction_20261113/results/main/seed20261116/anchor_department/test_predictions.npz')
    assert np.array_equal(out['action'], ref['actions']) and np.array_equal(out['risk'], ref['branch_risk_score'])
    counts = {int(k): int(v) for k, v in zip(*np.unique(out['action'], return_counts=True))}
    assert counts == {1: 11873, 2: 7606}, counts
    print('self-check: 2024 actions identical to the frozen result', counts)

    # ---- past records (personal data: var/, not models/): every research year with its final 공개구분
    pool_n = None
    if not a.skip_pool:
        from app.disclosure.cases import DisclosureCaseStore
        store = DisclosureCaseStore(ROOT / 'var/disclosure/cases.sqlite')
        cache = npz(src(E / 'research_v3_knn/embeddings/date_free_yearnorm.npz', False))
        pos = {rid: i for i, rid in enumerate(cache['record_ids'].tolist())}
        V6 = E / 'research_v6_temporal_fast_20261113/data'
        labels = ['공개', '부분공개', '비공개']
        rows, vecs = [], []
        for role in ('train', 'development', 'calibration', 'policy', 'test2022', 'test2024'):
            tin, tt = jsonl(V6 / f'{role}_inputs.jsonl'), jsonl(V6 / f'private/{role}_targets.jsonl')
            assert [x['record_id'] for x in tin] == [x['record_id'] for x in tt]
            for x, t_ in zip(tin, tt):
                m, s = x['metadata'], (t_.get('label_source') or {})
                rows.append({'key': x['record_id'], 'year': int(t_['project_year']), 'doc_no': '',
                             'folder_title': m.get('folder_title', ''), 'title': m.get('title', ''), 'department': m.get('department', ''),
                             'electronic_status': m.get('electronic_status', ''), 'production_date': m.get('production_date', ''),
                             'decision': labels[int(t_['decision'])], 'codes': ','.join(str(c) for c in t_.get('reason_codes') or []),
                             'limit_text': '', 'opinion': t_.get('specialist_description', '') or '',
                             'source': Path(s.get('file') or s.get('path') or s.get('source_file') or '').name or f"{t_['project_year']}년 연구 자료",  # the file name
                             'sheet': str(s.get('sheet', '')), 'row': int(s['row']) if str(s.get('row', '')).isdigit() else None})
                vecs.append(cache['embeddings'][pos[x['record_id']]])
        vecs = np.asarray(vecs, dtype=np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        if store.count() and not a.reseed:
            print('cases.sqlite already has records; keep them (use --reseed to write the research years again)')
        else:
            store.upsert(rows, vecs)
        pool_n = store.count()

    roberta_ok = (OUT / 'decision/roberta/model.safetensors').exists()  # also when copied in by hand
    files = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json'}
    (OUT / 'MANIFEST.json').write_text(json.dumps({'model_id': 'v8.anchor_department+v10+v11.2', 'roberta_weights': roberta_ok,
                                                    'pool_n': pool_n, 'files': files, 'sources': sources}, ensure_ascii=False, indent=1))
    print('wrote', OUT, 'roberta' if roberta_ok else 'NO ROBERTA', 'pool', pool_n)


if __name__ == '__main__':
    main()
