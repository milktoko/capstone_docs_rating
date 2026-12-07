"""Decision-first train-only search. External validation/test not opened during selection."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .common import GT_LABELS,sha256,write_json,write_jsonl,write_csv
from .decision_models import FeatureBuilder,candidate_configs,fit_estimator,probabilities
from .experiments import metric,read_rows
from .modeling import validate_input


class Research:
    def __init__(self,root,out):
        self.root=Path(root);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        for name in ('logs','search','models','robustness','predictions'): (self.out/name).mkdir(exist_ok=True)
        self.rows=read_rows(self.root/'artifacts/split_v2/train_inputs.jsonl')
        for r in self.rows:validate_input(r)
        self.targets={r['record_id']:r for r in read_rows(self.root/'artifacts/evidence_v5/train_targets.jsonl')}
        assert set(self.targets)=={r['record_id'] for r in self.rows}
        self.y=np.array([GT_LABELS.index(self.targets[r['record_id']]['decision_gt']) for r in self.rows])
        self.assignments={r['record_id']:r for r in read_rows(self.root/'artifacts/split_v2/assignments.jsonl')}
        self.groups=np.array([self.assignments[r['record_id']]['family_group_id'] for r in self.rows])
        self.emb=np.load(self.root/'artifacts/experiments/research_v1/model/train_vectors.npy')
        contract=json.loads((self.root/'artifacts/experiments/research_v1/model/embedding_contract.json').read_text())
        assert contract['row_order']['train']==[r['record_id'] for r in self.rows]
        self.configs=candidate_configs();self.seed=20261005

    def score(self,p,indices=None):
        y=self.y if indices is None else self.y[indices]
        return metric([GT_LABELS[i] for i in y],[GT_LABELS[i] for i in p.argmax(1)])

    def splits(self,indices=None,seed=None,n_splits=3):
        ids=np.arange(len(self.rows)) if indices is None else np.asarray(indices)
        sp=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=self.seed if seed is None else seed)
        result=[]
        for tr,va in sp.split(ids,self.y[ids],self.groups[ids]):
            tr,va=ids[tr],ids[va]
            if set(self.groups[tr])&set(self.groups[va]) or len(set(self.y[tr]))<4:raise ValueError('CV leakage or missing training class')
            result.append((tr,va))
        return result

    def evaluate_candidates(self,configs,folds,folder):
        folder.mkdir(parents=True,exist_ok=True)
        active=np.unique(np.concatenate([va for _,va in folds]));mapping={int(v):i for i,v in enumerate(active)}
        cache={};results={}
        for cfg in configs:
            name=cfg['name'];path=folder/(name+'.npz');meta=folder/(name+'.json')
            if path.exists() and meta.exists():
                results[name]=json.loads(meta.read_text());print('CACHED',name,flush=True);continue
            start=time.time();p=np.zeros((len(active),4));fold_metrics=[]
            try:
                for fold,(tr,va) in enumerate(folds):
                    key=(fold,cfg['mode'])
                    if key not in cache:
                        builder=FeatureBuilder(cfg['mode'])
                        a=builder.fit_transform([self.rows[i] for i in tr],self.emb[tr])
                        b=builder.transform([self.rows[i] for i in va],self.emb[va])
                        cache[key]=(a,b)
                    a,b=cache[key]
                    model=fit_estimator(cfg,a,self.y[tr],self.groups[tr],self.seed+fold)
                    pp=probabilities(model,b);p[[mapping[int(i)] for i in va]]=pp
                    fold_metrics.append(self.score(pp,va))
                    del model
                result={'config':cfg,'metrics':self.score(p,active),'fold_metrics':fold_metrics,'seconds':time.time()-start,
                    'status':'completed','selection_data':'train-only group OOF; model-selection estimates are optimistic'}
                np.savez_compressed(path,probabilities=p,indices=active)
                write_json(meta,result);results[name]=result
                m=result['metrics'];print(name,'acc',round(m['accuracy'],4),'f1',round(m['macro_f1'],4),'danger',m['dangerous_disposal_count'],'holdF1',round(m['per_class']['보류']['f1'],4),flush=True)
            except Exception:
                result={'config':cfg,'status':'failed','error':traceback.format_exc(),'seconds':time.time()-start}
                write_json(folder/(name+'.failed.json'),result);print(name,result['error'],flush=True)
            write_json(self.out/'status.json',{'stage':str(folder.relative_to(self.out)),'last_candidate':name,'updated':datetime.now(timezone.utc).isoformat(),'completed':len(results)})
        return results

    def search(self):
        write_json(self.out/'research_contract.json',{'created':datetime.now(timezone.utc).isoformat(),
            'objective':'Decision accuracy/macro-F1 first, asymmetric disposal safety, policy as auxiliary evidence',
            'input_fields':['department','production_year','retention_years','expiry_year','title','volumes'],
            'selection_data':'Fixed train 3003 only; validation used later for calibration; historical test retrospective only',
            'test_exposure':'Previously evaluated and discussed. No claim of new independent test performance.',
            'candidates':self.configs,'gpu':'0','seed':self.seed,
            'selection':'Macro-F1 primary, then fewer dangerous errors, then Accuracy. Always report all three plus coverage.',
            'training_inputs_sha256':sha256(self.root/'artifacts/split_v2/train_inputs.jsonl'),
            'training_targets_sha256':sha256(self.root/'artifacts/evidence_v5/train_targets.jsonl'),
            'code_sha256':{p.name:sha256(p) for p in (self.root/'capstone').glob('decision*.py')}})
        folds=self.splits()
        write_json(self.out/'search/folds.json',[{'train_ids':[self.rows[i]['record_id'] for i in tr],
            'validation_ids':[self.rows[i]['record_id'] for i in va],'train_counts':dict(Counter(map(int,self.y[tr]))),
            'validation_counts':dict(Counter(map(int,self.y[va])))} for tr,va in folds])
        result=self.evaluate_candidates(self.configs,folds,self.out/'search')
        ordered=sorted(result,key=lambda n:(-result[n]['metrics']['macro_f1'],result[n]['metrics']['dangerous_disposal_count'],-result[n]['metrics']['accuracy']))
        write_json(self.out/'search/ranking.json',[{'name':n,**result[n]} for n in ordered])
        write_csv(self.out/'search/comparison.csv',[{'name':n,**{k:result[n]['metrics'][k] for k in ('accuracy','macro_f1','dangerous_disposal_count','dangerous_disposal_rate')},'hold_f1':result[n]['metrics']['per_class']['보류']['f1']} for n in ordered])
        print('SEARCH COMPLETE',ordered[:5],flush=True)


def main():
    parser=argparse.ArgumentParser();root=Path(__file__).resolve().parent.parent
    parser.add_argument('--out',type=Path,default=root/'artifacts/experiments/decision_first_v2')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':parser.error('Use CUDA_VISIBLE_DEVICES=0')
    Research(root,args.out).search()


if __name__=='__main__':
    from capstone.decision_research import main as module_main
    module_main()
