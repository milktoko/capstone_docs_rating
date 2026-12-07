"""Decision-first confidence, independent policy sidecar and batch output."""
from __future__ import annotations
from pathlib import Path
import json

import numpy as np
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .common import GT_LABELS,decision_parts,write_jsonl,write_csv
from .modeling import PolicyEngine,adapted_vectors,validate_input
from .matching import derive_decision


def temperature(p,t):return softmax(np.log(np.clip(p,1e-12,1))/t,axis=1)


def calibrate(p,y,groups):
    grid=(.25,.4,.6,.8,1.,1.25,1.5,2.,3.,4.,6.,8.)
    def fit(ids):return min(grid,key=lambda t:log_loss(y[ids],temperature(p[ids],t),labels=np.arange(4)))
    cross=np.zeros_like(p);folds=[]
    for tr,va in StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261201).split(p,y,groups):
        assert not set(groups[tr])&set(groups[va])
        t=fit(tr);cross[va]=temperature(p[va],t);folds.append({'fit_n':len(tr),'heldout_n':len(va),'temperature':t})
    raw_loss=float(log_loss(y,p,labels=np.arange(4)));cross_loss=float(log_loss(y,cross,labels=np.arange(4)))
    improved=cross_loss<raw_loss
    selected=fit(np.arange(len(y))) if improved else 1.
    return {'temperature':selected,'status':'provisional_temperature' if improved else 'not_calibrated',
        'validation_raw_log_loss':raw_loss,'validation_crossfit_log_loss':cross_loss,'crossfit_improved':improved,
        'folds':folds,'class_order':list(GT_LABELS)},cross if improved else p


def review_mask(p,threshold,risk=None):
    decision=p.argmax(1)
    risk=1-p[:,0] if risk is None else risk
    return np.where(decision==0,risk>threshold,p.max(1)<.5)


class PolicySidecar:
    def __init__(self,policies,rules,adapter,policy_vectors,year=2026):
        self.policies=policies;self.engine=PolicyEngine(policies,rules,year)
        self.adapter=adapter;self.policy_vectors=policy_vectors;self.year=year

    def explain(self,row,decision,scores):
        m=validate_input(row)['metadata'];contexts=self.engine.contexts(m)
        ranked=np.argsort(-scores,kind='stable')
        result={'evidence':[],'evidence_status':'not_found','policy_conflict':False,
            'policy_probability':None,'related_policy_candidates':[{'policy_id':self.policies[int(i)]['policy_id'],
                'task_name':self.policies[int(i)]['task_name'],'score':float(scores[i])} for i in ranked[:5]],
            'policy_note':'Decision 예측 후 검색한 참고 정책이며 모델의 실제 판단 원인이 아님'}
        if decision=='보류':
            result['evidence_status']='external_context_required'
            result['policy_note']='보류의 실제 사유는 보존기간 준칙만으로 확인되지 않음'
            return result
        rule='EXPIRED_DISPOSAL_CANDIDATE' if decision=='폐기' else 'RESET_TO_LONGER_POLICY_RETENTION'
        compatible=[int(i) for i in ranked if derive_decision(m,self.policies[int(i)],rule,self.year)==decision]
        context_ids={pid for r in contexts for pid in r['policy_ids']}
        context_compatible=[i for i in compatible if self.policies[i]['policy_id'] in context_ids]
        strong_direct=bool(contexts) and all(r['applicability']=='direct' for r in contexts)
        if strong_direct and not context_compatible:
            result['policy_conflict']=True;result['evidence_status']='conflict'
            result['policy_note']='예측 Decision과 메타데이터 직접 적용 규칙의 정책이 양립하지 않음. Decision은 그대로 표시함.'
            return result
        candidates=context_compatible if context_compatible else [i for i in compatible if i in ranked[:5] and scores[i]>=.4]
        if not candidates:return result
        index=candidates[0];p=self.policies[index]
        direct=strong_direct and bool(context_compatible) and not p['quality_flags'] and '원본' not in p['description']
        if any(x in m['department'] for x in ('사대부고','부설고','부설중','부설초')):direct=False
        if '단과대학' in p['task_name'] and not any(x in m['department'] for x in ('대학','학과','학부')):direct=False
        result['evidence_status']='unverified_supporting_candidate' if direct else 'conditional_or_related_only'
        result['evidence']=[{'policy_id':p['policy_id'],'task_name':p['task_name'],'source_quote':p['original_cells']['4'],
            'retention_quote':p['original_cells']['3'],'source':p['source'],'applicability_conditions':[r['condition'] for r in contexts],
            'decision_rule_id':rule,'expert_verified':False,'search_score':float(scores[index])}]
        return result

    def batch(self,rows,labels,embeddings):
        scores=adapted_vectors(embeddings,self.adapter)@self.policy_vectors.T
        return [self.explain(r,label,s) for r,label,s in zip(rows,labels,scores)]


def make_outputs(rows,p,sidecars,bundle,risk_scores=None):
    risk_scores=1-p[:,0] if risk_scores is None else risk_scores
    uncertain=review_mask(p,bundle['risk_threshold'],risk_scores);out=[]
    calibrated=bundle['calibration']['status']=='provisional_temperature'
    for r,probs,policy,risk_review,risk_score in zip(rows,p,sidecars,uncertain,risk_scores):
        label=GT_LABELS[int(probs.argmax())]
        reasons=[]
        if risk_review:reasons.append('classification_confidence_below_operating_point')
        # Evidence failure alone never erases the primary Decision.
        if policy['policy_conflict']:reasons.append('reference_policy_conflict')
        c={'decision_score':float(probs.max()),'decision_probability':float(probs.max()) if calibrated else None,
            'non_disposal_score':float(risk_score),'non_disposal_probability':float(risk_score) if bundle.get('risk_calibration',{}).get('crossfit_improved') else None,
            'risk_estimator':'Separate conservative combination of Decision and linear baseline; not necessarily 1 minus displayed disposal class score',
            'class_scores':{label:float(probs[i]) for i,label in enumerate(GT_LABELS)},
            'calibration_status':bundle['calibration']['status'],'evidence_probability':None,
            'reliability_label':'검토 필요' if reasons else '주의' if not calibrated or probs.max()<.9 else '높음'}
        out.append({'schema_version':'3.0','record_id':r['record_id'],'metadata':r['metadata'],
            **decision_parts(label),'decision_label':label,'raw_decision':label,'confidence':c,**policy,
            'review_required':bool(reasons),'review_reasons':reasons,'confidence_review_required':bool(risk_review),
            'rationale':f"6개 메타데이터로 예측한 결과는 {label}이다. 참고 정책 상태: {policy['evidence_status']}.",
            'model_version':bundle['version'],'policy_version':'university-common-2024',
            'limitations':['신뢰도는 2026년 소규모 validation에 근거한 잠정 추정','참고 정책은 전문가 미검수','검토 요청은 정답 클래스 보류와 별개']})
    return out


def export_outputs(prefix,rows):
    from openpyxl import Workbook
    prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    write_jsonl(prefix.with_suffix('.jsonl'),rows)
    flat=[]
    for r in rows:
        evidence=r['evidence'][0] if r['evidence'] else {}
        flat.append({'record_id':r['record_id'],**r['metadata'],'decision':r['decision'],'target_retention':r['target_retention'],
            'decision_score':r['confidence']['decision_score'],'decision_probability':r['confidence']['decision_probability'],
            'non_disposal_score':r['confidence']['non_disposal_score'],'calibration_status':r['confidence']['calibration_status'],
            'reliability_label':r['confidence']['reliability_label'],'review_required':r['review_required'],
            'review_reasons':r['review_reasons'],'evidence_status':r['evidence_status'],'policy_conflict':r['policy_conflict'],
            'policy_id':evidence.get('policy_id'),'policy_name':evidence.get('task_name'),'policy_quote':evidence.get('source_quote'),
            'retention_quote':evidence.get('retention_quote'),'policy_source':evidence.get('source'),'policy_note':r['policy_note']})
    write_csv(prefix.with_suffix('.csv'),flat)
    wb=Workbook();ws=wb.active;ws.title='Decision 우선 결과'
    if flat:
        fields=list(flat[0]);ws.append(fields)
        for r in flat:
            vals=[]
            for key in fields:
                v=r[key]
                if isinstance(v,(dict,list)):v=json.dumps(v,ensure_ascii=False)
                if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):v="'"+v
                vals.append(v)
            ws.append(vals)
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    notes=wb.create_sheet('해석')
    for text in ('Decision은 정책 근거 미확보와 관계없이 항상 표시합니다. 검토 필요 여부를 함께 확인하세요.',
        '정책은 예측 후 찾은 참고 정책입니다. 모델의 실제 판단 원인이나 전문가가 확정한 근거가 아닙니다.',
        'decision_score는 모델 점수입니다. 보정이 검증되지 않았으면 probability는 비워 둡니다.',
        '높음 등급도 잠정 모델 신뢰도이며 실제 업무상 정확성이나 폐기 승인을 보증하지 않습니다.',
        '전체 목록에는 학습 기록이 포함됩니다. 전체 목록 예측 결과를 독립 test 성능으로 해석하지 마세요.'):
        notes.append([text])
    wb.save(prefix.with_suffix('.xlsx'))
