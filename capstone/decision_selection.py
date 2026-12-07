"""Model combination, class costs and nested/group robustness using train only."""
from __future__ import annotations
from itertools import product,combinations
import json
from pathlib import Path
import re

import numpy as np

from .common import GT_LABELS,write_json,write_csv,digest
from .decision_models import FeatureBuilder,fit_estimator,probabilities
from .experiments import metric


def adjusted(p,multipliers):
    q=np.maximum(p,1e-12)*np.asarray(multipliers)
    return q/q.sum(axis=1,keepdims=True)


def quick_metrics(y,p):
    pred=p.argmax(1);conf=np.bincount(y*4+pred,minlength=16).reshape(4,4)
    tp=np.diag(conf);den=conf.sum(0)+conf.sum(1)
    f=np.divide(2*tp,den,out=np.zeros(4),where=den!=0)
    return {'accuracy':float((pred==y).mean()),'macro_f1':float(f.mean()),
            'dangerous_disposal_count':int(((y!=0)&(pred==0)).sum()),'hold_f1':float(f[3])}


def select_from_oof(results,arrays,y):
    available=[n for n in results if results[n].get('status')=='completed']
    if not available:raise ValueError('No completed candidates')
    ordered=sorted(available,key=lambda n:(-results[n]['metrics']['macro_f1'],results[n]['metrics']['dangerous_disposal_count']))
    diverse=[];seen=set()
    for n in ordered:
        key=results[n]['config']['kind']
        if key not in seen:diverse.append(n);seen.add(key)
        if len(diverse)>=5:break
    combinations_to_try=[(n,) for n in available]
    combinations_to_try += list(combinations(diverse[:4],2))
    if len(diverse)>=3:combinations_to_try.append(tuple(diverse[:3]))
    if len(diverse)>=5:combinations_to_try.append(tuple(diverse[:5]))
    trials=[];best=None
    for names in combinations_to_try:
        mean=np.mean([arrays[n] for n in names],axis=0)
        for m10,m30,mhold in product((.75,1.,1.25),(.75,1.,1.25),(.5,1.,2.,4.)):
            mult=[1.,m10,m30,mhold];p=adjusted(mean,mult);m=quick_metrics(y,p)
            entry={'components':list(names),'multipliers':mult,**m}
            key=(m['macro_f1'],-m['dangerous_disposal_count'],m['accuracy'],-len(names),-sum(abs(np.log(mult))))
            if best is None or key>best[0]:best=(key,entry,p)
            trials.append(entry)
    return best[1],best[2],trials


def fit_components(research,configs,train_ids):
    components=[]
    for cfg in configs:
        if cfg['kind']=='transformer':
            from .decision_neural import NeuralDecision
            info=json.loads((research.root/'artifacts/experiments/research_v1/encoder.json').read_text())
            model=NeuralDecision(info,seed=research.seed,last_layers=cfg['last_trainable_layers'])
            model.fit([research.rows[i] for i in train_ids],research.y[train_ids],research.groups[train_ids],
                epochs=cfg['epochs'],class_power=cfg['class_power'])
            components.append({'config':cfg,'model':model,'builder':None})
        else:
            builder=FeatureBuilder(cfg['mode'])
            x=builder.fit_transform([research.rows[i] for i in train_ids],research.emb[train_ids])
            model=fit_estimator(cfg,x,research.y[train_ids],research.groups[train_ids],research.seed)
            components.append({'config':cfg,'model':model,'builder':builder})
    return components


def predict_components(components,rows,embeddings):
    p=[]
    for c in components:
        if c['config']['kind']=='transformer':p.append(c['model'].predict(rows))
        else:p.append(probabilities(c['model'],c['builder'].transform(rows,embeddings)))
    return np.mean(p,axis=0)


def load_search(research):
    results={};arrays={}
    for path in (research.out/'search').glob('*.json'):
        value=json.loads(path.read_text())
        if not isinstance(value,dict) or value.get('status')!='completed' or 'config' not in value:continue
        cfg=value['config']
        # Earlier BF16-parameter optimizer pilot is archived, not a reproducible final candidate.
        if cfg['kind']=='transformer' and cfg.get('trainable_dtype')!='float32':continue
        name=cfg['name'];arr=path.with_suffix('.npz')
        if not arr.exists():continue
        results[name]=value;arrays[name]=np.load(arr)['probabilities']
    return results,arrays


def full_selection(research):
    results,arrays=load_search(research)
    best,p,trials=select_from_oof(results,arrays,research.y)
    best['configs']=[results[n]['config'] for n in best['components']]
    best['interpretation']='Development selection on train OOF; selection-biased, not independent generalization accuracy'
    write_json(research.out/'models/selection.json',best)
    write_csv(research.out/'search/cost_and_ensemble_trials.csv',trials)
    np.save(research.out/'models/selected_oof_probabilities.npy',p)
    print('SELECTED',json.dumps(best,ensure_ascii=False),flush=True)
    return best


def nested_audit(research):
    """Repeat the entire original 33-candidate classical search inside each outer train.

    Neural trials are excluded from this explicitly named classical-procedure audit.
    Outer predictions cannot choose inner candidates or class multipliers.
    """
    full=np.zeros((len(research.rows),4));selection_log=[]
    for outer,(tr,va) in enumerate(research.splits(seed=20261019)):
        folder=research.out/'robustness'/f'nested_outer_{outer}'
        saved=folder/'outer_predictions.npz'
        if saved.exists():
            full[va]=np.load(saved)['probabilities']
            selection_log.append(json.loads((folder/'selection.json').read_text()));continue
        inner=research.splits(indices=tr,seed=20261101+outer,n_splits=2)
        results=research.evaluate_candidates(research.configs,inner,folder/'inner')
        arrays={n:np.load(folder/'inner'/(n+'.npz'))['probabilities'] for n in results}
        active=np.unique(np.concatenate([ids for _,ids in inner]))
        best,_,_=select_from_oof(results,arrays,research.y[active])
        cfgs=[results[n]['config'] for n in best['components']]
        components=fit_components(research,cfgs,tr)
        p=adjusted(predict_components(components,[research.rows[i] for i in va],research.emb[va]),best['multipliers'])
        full[va]=p
        np.savez_compressed(saved,probabilities=p,indices=va)
        best['outer_fold']=outer;best['outer_metrics']=research.score(p,va)
        write_json(folder/'selection.json',best);selection_log.append(best)
        print('NESTED OUTER',outer,'f1',best['outer_metrics']['macro_f1'],flush=True)
    np.save(research.out/'robustness/nested_oof_probabilities.npy',full)
    write_json(research.out/'robustness/nested_results.json',{'metrics':research.score(full),
        'outer_selections':selection_log,'candidate_scope':'Full 33-candidate original classical/frozen-embedding family; excludes supervised transformer trials',
        'interpretation':'Train-only nested group CV of selection procedure; not a new external test'})


def group_robustness(research,configs):
    from sklearn.model_selection import StratifiedGroupKFold
    # Union the existing groups with broader department/title keys. Never split an old group.
    parent={str(g):str(g) for g in research.groups}
    def find(g):
        while parent[g]!=g:parent[g]=parent[parent[g]];g=parent[g]
        return g
    keys={}
    for row,g in zip(research.rows,research.groups):
        m=row['metadata'];title=re.sub(r'[\d\W_]+','',m['title'].lower())
        key=m['department']+'/'+title
        if key in keys:parent[find(str(g))]=find(keys[key])
        else:keys[key]=str(g)
    groups=np.array([find(str(g)) for g in research.groups])
    sp=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261113)
    folds=list(sp.split(research.rows,research.y,groups))
    for tr,va in folds:
        if set(groups[tr])&set(groups[va]):raise ValueError('Broad-group overlap')
    result=research.evaluate_candidates(configs,folds,research.out/'robustness/broader_groups')
    write_json(research.out/'robustness/broader_groups_summary.json',{'original_group_count':len(set(research.groups)),
        'broader_group_count':len(set(groups)),'definition':'Union original families with same department and title after numeric/punctuation removal',
        'results':result,'use':'Sensitivity analysis; deliberately stricter, can merge semantically different numbered titles'})
