"""Freeze a train-selected Decision model, calibrate, then evaluate historical test once."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss,log_loss

from .common import GT_LABELS,sha256,write_json,write_jsonl,write_csv
from .decision_research import Research
from .decision_selection import adjusted,fit_components,predict_components
from .decision_delivery import PolicySidecar,calibrate,temperature,review_mask,make_outputs,export_outputs
from .experiments import read_rows,metric,logits,crossfit_calibration,cluster_intervals
from .modeling import metadata_text


def metrics(y,pred):
    m=metric(y,pred)
    m['avoided_dangerous_disposal_rate']=m.pop('non_disposal_recall')
    n=sum(t!='폐기' for t in y)
    m['binary_non_disposal_recall']=sum(t!='폐기' and p is not None and p!='폐기' for t,p in zip(y,pred))/n if n else None
    return m


def raw_probabilities(bundle,rows,embeddings):
    return adjusted(predict_components(bundle['components'],rows,embeddings),bundle['multipliers'])


def risk_values(bundle,rows,p):
    clf=bundle['risk_baseline']
    baseline=clf.predict_proba([metadata_text(r) for r in rows])
    risk=np.maximum(1-p[:,0],1-baseline[:,list(clf.classes_).index('폐기')])
    if bundle.get('risk_calibrator') is not None:risk=bundle['risk_calibrator'].predict(logits(risk))
    return risk


def select_operating_point(validation_curve,train_curve,min_coverage=.90):
    """Use development OOF risk as well as validation; never consult test labels."""
    joined=[{**v,'train_oof':next(t for t in train_curve if t['threshold']==v['threshold'])}
            for v in validation_curve]
    eligible=[v for v in joined if min(v['coverage'],v['train_oof']['coverage'])>=min_coverage]
    if not eligible:raise ValueError('No operating point meets development coverage requirement')
    return min(eligible,key=lambda v:(v['train_oof']['dangerous_disposal_count'],
        v['dangerous_disposal_count'],-min(v['coverage'],v['train_oof']['coverage']),v['threshold']))


class Finalize:
    def __init__(self,root,out):
        self.r=Research(root,out);self.root=Path(root);self.out=Path(out)
        for n in ('validation','historical_test','predictions','source_snapshot','metrics'): (self.out/n).mkdir(exist_ok=True)
    def inputs(self,split):return read_rows(self.root/f'artifacts/split_v2/{split}_inputs.jsonl')
    def embeddings(self,split):return np.load(self.root/f'artifacts/experiments/research_v1/model/{split}_vectors.npy')
    def refs(self,split,rows):
        if split=='test' and not (self.out/'models/frozen.json').exists():raise ValueError('Freeze before accessing historical test labels')
        by={r['record_id']:r for r in read_rows(self.root/f'artifacts/split_v2/evaluation_private/{split}_decision_reference.jsonl')}
        if set(by)!={r['record_id'] for r in rows}:raise ValueError('Reference ID mismatch')
        return [by[r['record_id']] for r in rows]

    def fit_and_calibrate(self):
        if (self.out/'models/frozen.json').exists():
            self.check_frozen();return
        selection=json.loads((self.out/'models/selection.json').read_text())
        components=fit_components(self.r,selection['configs'],np.arange(len(self.r.rows)))
        reference=joblib.load(self.root/'artifacts/experiments/research_v1/model/bundle_portable.joblib')
        bundle={'version':'decision-first-v2','components':components,'multipliers':selection['multipliers'],
            'selection':selection,'risk_baseline':reference['direct_classifier'],'encoder':reference['encoder'],
            'sidecar':PolicySidecar(reference['policies'],reference['rules'],reference['adapter'],reference['policy_vectors']),
            'year':2026,'risk_calibrator':None}
        rows=self.inputs('validation');refs=self.refs('validation',rows)
        y=np.array([GT_LABELS.index(r['decision_gt']) for r in refs]);groups=np.array([self.r.assignments[r['record_id']]['family_group_id'] for r in rows])
        p=raw_probabilities(bundle,rows,self.embeddings('validation'))
        cal,cross=calibrate(p,y,groups);bundle['calibration']=cal
        # Risk input is untempered classifier output, matching inference implementation below.
        raw_risk=risk_values(bundle,rows,p)
        risk_model,oof_risk,folds=crossfit_calibration(logits(raw_risk),(y!=0).astype(int),np.array([GT_LABELS[i] for i in y]),groups,20261202)
        raw_brier=float(brier_score_loss(y!=0,raw_risk));new_brier=float(brier_score_loss(y!=0,oof_risk))
        improve=new_brier<raw_brier
        bundle['risk_calibrator']=risk_model if improve else None
        bundle['risk_calibration']={'crossfit_improved':improve,'raw_brier':raw_brier,'crossfit_brier':new_brier,'folds':folds,
            'combination':'max(selected classifier non-disposal score, frozen linear baseline non-disposal score)'}
        if not improve:oof_risk=raw_risk
        labels=[GT_LABELS[i] for i in p.argmax(1)];truth=[GT_LABELS[i] for i in y]
        curve=[]
        for threshold in (.001,.005,.01,.02,.03,.05,.075,.1,.15,.2,.3,.4,.5,1.):
            mask=review_mask(cross,threshold,oof_risk)
            m=metrics(truth,[None if review else label for label,review in zip(labels,mask)])
            curve.append({'threshold':threshold,**{k:m[k] for k in ('accuracy','macro_f1','coverage','dangerous_disposal_count','dangerous_disposal_rate','selective_accuracy')}})
        train_p=np.load(self.out/'models/selected_oof_probabilities.npy')
        old_p=np.load(self.root/'artifacts/experiments/research_v1/train_cv/direct_probabilities.npy')
        assert train_p.shape==old_p.shape==(len(self.r.rows),4)
        train_risk=np.maximum(1-train_p[:,0],1-old_p[:,0])
        if bundle['risk_calibrator'] is not None:train_risk=bundle['risk_calibrator'].predict(logits(train_risk))
        train_scores=temperature(train_p,cal['temperature']);train_curve=[]
        train_labels=[GT_LABELS[i] for i in train_p.argmax(1)]
        for v in curve:
            mask=review_mask(train_scores,v['threshold'],train_risk)
            m=metrics([GT_LABELS[i] for i in self.r.y],[None if review else label for label,review in zip(train_labels,mask)])
            train_curve.append({'threshold':v['threshold'],**{k:m[k] for k in ('accuracy','macro_f1','coverage','dangerous_disposal_count')}})
        best=select_operating_point(curve,train_curve)
        bundle['risk_threshold']=best['threshold']
        write_json(self.out/'validation/results.json',{'raw_decision':metrics(truth,labels),'calibration':cal,
            'risk_calibration':bundle['risk_calibration'],'operating_point':best,'risk_curve':curve,
            'train_oof_risk_curve':train_curve,
            'criterion':'Coverage >=90% on both train OOF and validation; minimize train OOF dangerous errors, then validation dangerous errors, then maximize minimum coverage. Development selection is optimistic.',
            'pretest_amendment':'Validation-only threshold 1.0 was superseded before historical test evaluation because train OOF still had dangerous errors. No classifier or Decision score changed.',
            'new_independent_test':False})
        write_csv(self.out/'validation/risk_coverage.csv',curve)
        joblib.dump(bundle,self.out/'models/bundle.joblib',compress=3)
        np.save(self.out/'validation/raw_probabilities.npy',p)
        sources={}
        for src in (self.root/'capstone').glob('*.py'):
            dst=self.out/'source_snapshot'/src.name;shutil.copy2(src,dst);sources[str(src.relative_to(self.root))]=sha256(src)
        write_json(self.out/'models/frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),
            'model_sha256':sha256(self.out/'models/bundle.joblib'),'source_sha256':sources,'selection':selection,
            'historical_test_role':'Retrospective comparison, previously exposed; not used in this search or calibration',
            'risk_threshold':best['threshold'],'input_sha256':{str(p.relative_to(self.root)):sha256(p) for p in
                [self.root/'artifacts/split_v2/train_inputs.jsonl',self.root/'artifacts/evidence_v5/train_targets.jsonl',self.root/'artifacts/split_v2/assignments.jsonl']}})
        print('MODEL FROZEN',selection['components'],'threshold',best['threshold'],flush=True)

    def check_frozen(self):
        f=json.loads((self.out/'models/frozen.json').read_text())
        if sha256(self.out/'models/bundle.joblib')!=f['model_sha256']:raise ValueError('Model changed after freeze')
        for name,h in {**f['source_sha256'],**f['input_sha256']}.items():
            if sha256(self.root/name)!=h:raise ValueError(f'Frozen source/input changed: {name}')

    def evaluate(self):
        self.check_frozen()
        if (self.out/'historical_test/results.json').exists():return
        bundle=joblib.load(self.out/'models/bundle.joblib');rows=self.inputs('test');emb=self.embeddings('test')
        raw=raw_probabilities(bundle,rows,emb);p=temperature(raw,bundle['calibration']['temperature'])
        risk=risk_values(bundle,rows,raw)
        labels=[GT_LABELS[i] for i in raw.argmax(1)]
        sidecars=bundle['sidecar'].batch(rows,labels,emb)
        outputs=make_outputs(rows,p,sidecars,bundle,risk)
        assert labels==[o['decision_label'] for o in outputs]
        export_outputs(self.out/'predictions/historical_test',outputs)
        refs=self.refs('test',rows);y=[r['decision_gt'] for r in refs]
        old=json.loads((self.root/'artifacts/experiments/research_v1/test/results.json').read_text())
        variants={'decision_first_raw':labels,
            'confidence_selected':[None if o['confidence_review_required'] else label for o,label in zip(outputs,labels)],
            'confidence_and_policy_selected':[None if o['review_required'] else label for o,label in zip(outputs,labels)]}
        common=[i for i,r in enumerate(refs) if all(r['human_reviews'][h]['decision'] is not None for h in ('department','specialist'))]
        all_metrics={k:metrics(y,pred) for k,pred in variants.items()}
        common_metrics={k:metrics([y[i] for i in common],[pred[i] for i in common]) for k,pred in variants.items()}
        for human in ('department','specialist'):
            common_metrics[human]=metrics([y[i] for i in common],[refs[i]['human_reviews'][human]['decision'] for i in common])
        common_metrics['previous_direct_baseline']=old['common_human_test']['direct_classifier_diagnostic']
        all_metrics['previous_direct_baseline']=old['all_test']['direct_classifier_diagnostic']
        all_metrics['specialist']=old['all_test']['specialist_available']
        model=common_metrics['decision_first_raw']
        intervals=cluster_intervals(y,labels,[r['family_group_id'] for r in refs],20261203,500)
        result={'evaluation_scope':'Historical test, retrospectively compared; NOT fresh independent validation',
            'all_test':all_metrics,'common_human_test':common_metrics,'common_n':len(common),
            'point_estimate_beats_both_accuracy_and_macro_f1':all(model['accuracy']>common_metrics[h]['accuracy'] and model['macro_f1']>common_metrics[h]['macro_f1'] for h in ('department','specialist')),
            'raw_dangerous_errors_fewer_than_both':all(model['dangerous_disposal_count']<common_metrics[h]['dangerous_disposal_count'] for h in ('department','specialist')),
            'class_counts':dict(Counter(y)),'evidence_status_counts':dict(Counter(o['evidence_status'] for o in outputs)),
            'calibration_log_loss':float(log_loss([GT_LABELS.index(v) for v in y],p,labels=np.arange(4))),
            'risk_brier':float(brier_score_loss(np.array(y)!='폐기',risk)),
            'intervals':intervals,'independent_policy_accuracy':None,'no_policy_gt_reason':'No independent expert labels'}
        write_json(self.out/'historical_test/results.json',result)
        write_csv(self.out/'historical_test/comparison.csv',[{'scope':scope,'name':name,
            **{k:m[k] for k in ('n','accuracy','macro_f1','dangerous_disposal_count','dangerous_disposal_rate','coverage')}}
            for scope,values in (('all',all_metrics),('common',common_metrics)) for name,m in values.items()])
        write_csv(self.out/'historical_test/errors.csv',[{'record_id':r['record_id'],**r['metadata'],'decision_gt':truth,
            'decision':pred,'review_required':o['review_required'],'review_reasons':o['review_reasons'],
            'policy_status':o['evidence_status'],'dangerous':truth!='폐기' and pred=='폐기'}
            for r,truth,pred,o in zip(rows,y,labels,outputs) if truth!=pred or o['review_required']])
        print('RETROSPECTIVE TEST',model['accuracy'],model['macro_f1'],'danger',model['dangerous_disposal_count'],flush=True)

    def deliver(self):
        self.check_frozen();bundle=joblib.load(self.out/'models/bundle.joblib')
        outputs=[]
        for split in ('train','validation','test'):
            rows=self.inputs(split);emb=self.embeddings(split)
            raw=raw_probabilities(bundle,rows,emb);p=temperature(raw,bundle['calibration']['temperature'])
            labels=[GT_LABELS[i] for i in raw.argmax(1)]
            items=make_outputs(rows,p,bundle['sidecar'].batch(rows,labels,emb),bundle,risk_values(bundle,rows,raw))
            for item in items:item['dataset_split']=split
            outputs.extend(items)
        outputs.sort(key=lambda r:r['record_id'])
        export_outputs(self.out/'predictions/all_2026',outputs)
        summary={'n':len(outputs),'decision_counts':dict(Counter(o['decision_label'] for o in outputs)),
            'confidence_review_count':sum(o['confidence_review_required'] for o in outputs),'all_review_count':sum(o['review_required'] for o in outputs),
            'evidence_status_counts':dict(Counter(o['evidence_status'] for o in outputs)),
            'interpretation':'All records include training examples; not independent model accuracy'}
        write_json(self.out/'predictions/summary.json',summary)
        write_json(self.out/'status_final.json',{'status':'completed','timestamp':datetime.now(timezone.utc).isoformat(),
            'trained':True,'selection':'train group OOF','calibration':'validation','test':'historical retrospective only',
            'outputs':len(outputs),'model':'models/bundle.joblib'})
        self.report()

    def report(self):
        result=json.loads((self.out/'historical_test/results.json').read_text());selection=json.loads((self.out/'models/selection.json').read_text())
        nested=json.loads((self.out/'robustness/nested_results.json').read_text())
        lines=['# Decision 우선 성능 개선 연구', '', '평가의 주의점: 아래 test는 이전 연구에서 이미 분석한 데이터의 회고 비교이며 새 독립 test가 아니다.', '',
            '## 선택 모델', '',f"구성: {selection['components']}; 클래스 점수 배율: {selection['multipliers']}.",
            f"선택에 사용한 train OOF Accuracy {selection['accuracy']:.4f}, Macro-F1 {selection['macro_f1']:.4f}. 선택 편향이 포함된다.",
            f"33개 기본 구성의 선택 과정까지 포함한 nested group CV: Accuracy {nested['metrics']['accuracy']:.4f}, Macro-F1 {nested['metrics']['macro_f1']:.4f}.",
            '중첩 검증은 기본 분류기 선택 절차를 평가하며 추가 transformer 후보는 포함하지 않는다. 분할별 희소 클래스 변동이 크다.', '',
            '## 같은 기록에서 사람과 비교', '', '| 방식 | n | Accuracy | Macro-F1 | 비폐기→폐기 | 처리율 |','|---|---:|---:|---:|---:|---:|']
        for name,m in result['common_human_test'].items():
            lines.append(f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['dangerous_disposal_count']} / {m['true_non_disposal_count']} | {m['coverage']:.4f} |")
        lines += ['', 'raw는 모든 행의 Decision이다. confidence_selected는 낮은 신뢰도 기록을 검토로 넘긴 결과이며, confidence_and_policy_selected는 참고 정책 충돌도 검토로 넘긴 결과다. 모든 기권은 전체 분모에 남긴다.',
            '', '## 출력 해석', '', '정책 근거 미확보 또는 충돌이 있어도 원래 예측 Decision은 유지한다. 참고 정책은 예측 후 검색한 것으로 모델의 실제 판단 원인이라고 주장하지 않는다.',
            '신뢰도는 validation에 기반한 잠정 값이다. 확률 보정이 개선되지 않으면 probability를 null로 두고 모델 점수만 표시한다. 비폐기 위험은 별도의 보수적 보조 추정치여서 1−표시된 폐기 class score와 다를 수 있다.',
            '원문 인용과 근거 상태는 검증된 정책 정답과 구분한다. 실제 보류 사유 등 6개 입력에서 관측할 수 없는 정보는 생성하지 않는다.',
            '', '## 결과 파일', '', '- `models/bundle.joblib`: 최종 Decision 모델과 참고 정책 검색기', '- `predictions/all_2026.xlsx`: 전체 4,294건 출력',
            '- `historical_test/results.json`: 클래스별 성능·불확실성·회고 비교', '- `validation/results.json`: 보정 및 처리율/위험 운영점',
            '- `search/`: 모델별 train OOF, 신경망 학습 로그, 조합·배율 비교', '- `robustness/`: nested CV, 다른 seed와 더 넓은 업무 그룹 검증',
            '', '추가 개선과 독립 성능 검증에는 새로운 기록/연도 및 희소 클래스 자료가 필요하다. 현재 회고 test에 맞춘 추가 튜닝은 하지 않았다.']
        (self.out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    root=Path(__file__).resolve().parent.parent;parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=root/'artifacts/experiments/decision_first_v2')
    parser.add_argument('--stage',choices=['fit','evaluate','deliver','all'],default='all')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':parser.error('CUDA_VISIBLE_DEVICES=0 required')
    run=Finalize(root,args.out)
    if args.stage in ('fit','all'):run.fit_and_calibrate()
    if args.stage in ('evaluate','all'):run.evaluate()
    if args.stage in ('deliver','all'):run.deliver()


if __name__=='__main__':
    from capstone.decision_finalize import main as module_main
    module_main()
