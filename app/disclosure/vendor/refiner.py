# Vendored from projects/disclosure/disclosure_v11/pipeline.py (sha256 bbe294403b8d3d4470d57b5c56bcde9ce7b794ebc75fe2575390f2de244725d6) and
# projects/disclosure/disclosure_v11/phase2_pipeline.py (sha256 60fbf8b1d6046af3c05e6012cdc0ba1699d7c166531f1671a5507007d2e9137e).
# methods()/render() are verbatim; file-hash provenance and research I/O are removed.
from copy import deepcopy
import json
import numpy as np
from .evidence_contract import inference_view, make_candidate, CHECKS, NO_EVIDENCE_CHECKS
from .retrieval import CriteriaRetriever
from .guardrail import guarded_ranked
from .topic_rules import DEFAULT_INVENTORY, TopicRuleEngine
from .phase2_rules import Phase2TopicRuleEngine

PRIMARY = 'context_first'
CODE6 = [f'JBNU-9-1-6-{i}' for i in range(1, 6)]
STATUS_KO = {'detailed_topic_candidate':'업무맥락을 확인한 세부항목 후보',
             'context_check_required':'예외·업무맥락 추가 확인 필요',
             'coarse_candidate_only':'호수 후보만 있음·세부항목 미특정',
             'insufficient_evidence':'근거 특정 불가'}



def safe_inputs(queries):
    return [{'record_id':q['record_id'],'metadata':{**q['metadata'],'production_date':''}} for q in queries]



class EvidenceRefiner:
    def __init__(self):
        self.inventory=json.loads(DEFAULT_INVENTORY.read_text())
        self.criteria={c['criterion_id']:c for c in self.inventory['criteria']}
        self.topics=TopicRuleEngine(DEFAULT_INVENTORY)
        self.retriever=CriteriaRetriever(self.inventory)
        self.provenance={'version':'v11.1','method':PRIMARY,'new_model_training':False,
                         'evaluation_scope':'metadata_topic_proxy_not_legal_applicability'}

    def lexical_scores(self,queries):
        return self.retriever.scores(safe_inputs(queries))

    def methods(self,query,lexical,coarse_selected,old_ids=None):
        assessments=self.topics.evaluate(query['metadata'])
        assert {x['criterion_id'] for x in assessments}==set(CODE6)
        by_id={x['criterion_id']:x for x in assessments}
        if old_ids is None:
            code_scores=np.full(8,np.nan)
            code_scores[5]=1.
            old_rank=guarded_ranked(self.retriever,query,lexical,code_scores,{'6':.5}) if coarse_selected else []
            old_ids=[x['criterion_id'] for x in old_rank]
        # A fixed score from the v10 model gates this entire fine-evidence branch.
        allowed=[x['criterion_id'] for x in assessments if x['topic_supported'] and not x['blocked']] if coarse_selected else []
        allowed.sort(key=lambda cid:(-float(lexical[self.retriever.id_to_i[cid]]),cid))
        methods={'v10':list(old_ids),
                 'filter_only':[cid for cid in old_ids if cid in allowed],
                 'context_first':allowed[:3]}
        exception=bool(coarse_selected and any(x.get('exception_check_required',False) for x in assessments))
        blocked=bool(coarse_selected and any(x['blocked'] for x in assessments))
        predictions={m:{'record_id':query['record_id'],'method':m,'candidate_ids':v,
                        'exception_check':exception if m!='v10' else False,
                        'context_blocked':blocked if m!='v10' else False,
                        'coarse_code6_selected':bool(coarse_selected)} for m,v in methods.items()}
        return predictions,by_id

    def candidate(self,query,cid,lexical,assessment):
        assert assessment['topic_supported'] and not assessment['blocked']
        source=self.criteria[cid]['exact_quote']
        exact=[]
        for cue in assessment.get('positive_cues',[]):
            text=cue['text']
            if text in source:
                span={k:cue[k] for k in ('field','start','end','text')}
                if span not in exact: exact.append(span)
        candidate=make_candidate(cid,self.inventory,method='context_first',
                     score=float(lexical[self.retriever.id_to_i[cid]]),
                     score_meaning='업무맥락 규칙을 통과한 후보 사이의 원문 TF-IDF 유사도; 법적 적용 확률이 아님',
                     supervision_kind='hybrid_historical_and_retrieval',metadata_matches=exact)
        candidate['context_support']=deepcopy(assessment)
        return candidate

    def render(self,old,query,lexical,predictions,assessments):
        assert query['metadata']==old['metadata']
        selected=predictions[PRIMARY]['candidate_ids']
        candidates=[self.candidate(query,cid,lexical,assessments[cid]) for cid in selected]
        has_code=bool(old['reason_code_evidence'])
        flags=[]
        if has_code:
            for cid,a in assessments.items():
                if a['blocked'] or a.get('exception_check_required',False):
                    flags.append({'criterion_id':cid,'blocked':bool(a['blocked']),
                                  'exception_check_required':bool(a.get('exception_check_required',False)),
                                  'negative_cues':deepcopy(a.get('negative_cues',[])),
                                  'exception_cues':deepcopy(a.get('exception_cues',[])),
                                  'actual_exception_applies':'unknown',
                                  'notice':'메타데이터 표현이 절차·예외 확인의 단서이며, 실제 조건 충족이나 공개 결론을 확인한 것은 아님'})
        status=('detailed_topic_candidate' if candidates else 'context_check_required' if flags else
                'coarse_candidate_only' if has_code else 'insufficient_evidence')
        first={'비공개':'고정된 결정 모델은 비공개를 추천했습니다.',
               '검토 필요':'고정된 결정 모델은 전문가 검토 대상으로 분류했습니다.',
               '공개':'고정된 결정 모델의 공개 추천을 유지했습니다.'}[old['decision']]
        if candidates:
            reason=first+' 제목·철명의 업무유형과 대상·정보 단서를 함께 확인하여 세부기준 후보를 연결했습니다. 본문의 정보 존재, 피해 우려와 공개 예외 충족 여부는 전문가 확인이 필요합니다.'
        elif flags:
            reason=first+' 예외 또는 다른 업무맥락을 확인할 단서가 있어 세부항목 추천을 보류했습니다. 호수 후보는 확인 과제로 유지하며, 실제 예외 적용과 공개 여부를 확정하지 않습니다.'
        elif has_code:
            reason=first+' 기존 사유코드 후보는 유지하지만, 특정 세부항목을 뒷받침할 업무·대상·정보 단서가 충분하지 않습니다. 본문과 조건·예외를 확인해야 합니다.'
        else:
            reason=first+' 메타데이터만으로 근거 호수와 세부항목을 특정하지 못했습니다. 이는 비공개 사유가 없거나 공개 가능하다는 뜻이 아닙니다.'
        explanation=[]
        checks=list(CHECKS if has_code else NO_EVIDENCE_CHECKS)
        for cid in selected:
            a=assessments[cid];cue_text=[]
            for cue in a.get('positive_cues',[]):
                value=('제목' if cue['field']=='title' else '철명')+'의 «'+cue['text']+'»'
                if value not in cue_text: cue_text.append(value)
            explanation.append({'criterion_id':cid,'observed_metadata_cues':deepcopy(a.get('positive_cues',[])),
                'reason':', '.join(cue_text)+'을 업무맥락 단서로 확인하여 해당 세부기준을 검토 후보로 제시합니다. 이는 본문에 해당 정보가 존재하거나 비공개 요건이 충족된다는 판단이 아닙니다.',
                'unknown_conditions':deepcopy(a.get('unknown_conditions',[])),
                'source_rule_is_researcher_interpretation':True})
            for check in self.criteria[cid].get('researcher_checklist',[]):
                if check not in checks:checks.append(check)
        for clause in old['reason_code_evidence']:
            for check in clause.get('researcher_checklist',[]):
                if check not in checks:checks.append(check)
        if flags:
            checks.append('표시된 절차·동의·비식별 관련 표현의 실제 의미와 적용 대상을 확인하며, 수집·이용 동의와 공개 동의를 구분')
        result=deepcopy(old)
        result.update(schema_version='disclosure_evidence_v11.1',evidence_status=status,reason=reason,
                      criteria_evidence=candidates,case_explanations=explanation,expert_checks=checks,
                      context_check_flags=flags,context_provenance=self.provenance,
                      topic_gate_summary=[{'criterion_id':cid,'topic_supported':bool(a['topic_supported']),
                                           'blocked':bool(a['blocked']),'missing_roles':a.get('missing_roles',[])} for cid,a in assessments.items()],
                      comparison_to_v10={'old_candidate_ids':predictions['v10']['candidate_ids'],
                                         'retained_ids':[cid for cid in selected if cid in predictions['v10']['candidate_ids']],
                                         'removed_ids':[cid for cid in predictions['v10']['candidate_ids'] if cid not in selected],
                                         'added_ids':[cid for cid in selected if cid not in predictions['v10']['candidate_ids']]},
                      evidence_limitation='업무주제 관련성을 위한 연구자 작성 규칙이며, 실제 세부기준 적용의 법적 정확성·전문가 수용성은 검증되지 않음')
        return result



class Phase2Refiner(EvidenceRefiner):
    def __init__(self):
        super().__init__()
        self.strict_topics=self.topics
        self.topics=Phase2TopicRuleEngine(DEFAULT_INVENTORY)
        self.provenance={'version':'v11.2',
             'method':PRIMARY,'new_model_training':False,
             'evaluation_scope':'metadata_topic_proxy_not_legal_applicability',
             'phase1_cases_used_for_development':True,'phase2_references_used_for_tuning':False}

    def methods(self,query,lexical,coarse_selected,old_ids=None):
        pp,aa=super().methods(query,lexical,coarse_selected,old_ids)
        strict=self.strict_topics.evaluate(query['metadata'])
        ids=[a['criterion_id'] for a in strict if coarse_selected and a['topic_supported'] and not a['blocked']]
        ids.sort(key=lambda cid:(-float(lexical[self.retriever.id_to_i[cid]]),cid))
        p1={'record_id':query['record_id'],'method':'phase1_strict','candidate_ids':ids[:3],
            'exception_check':bool(coarse_selected and any(a['exception_check_required'] for a in strict)),
            'context_blocked':bool(coarse_selected and any(a['blocked'] for a in strict)),
            'coarse_code6_selected':bool(coarse_selected)}
        return {'v10':pp['v10'],'phase1_strict':p1,'context_first':pp['context_first']},aa

    def render(self,old,query,lexical,predictions,assessments):
        result=super().render(old,query,lexical,predictions,assessments)
        result['schema_version']='disclosure_evidence_v11.2'
        if result['criteria_evidence']:
            result['reason']=result['reason'].replace(
                '제목·철명의 업무유형과 대상·정보 단서를 함께 확인하여 세부기준 후보를 연결했습니다.',
                '제목·철명에서 세부기준과 관련된 업무문서 또는 대상·정보 관계 단서를 확인하여 검토 후보를 연결했습니다.')
        for flag in result['context_check_flags']:
            a=assessments[flag['criterion_id']]
            flag['condition_states']=deepcopy(a.get('condition_states',{}))
            flag['general_exception_review_needed']=bool(a.get('general_exception_review_needed',False))
            flag['notice']='동의·비식별 등의 언급 상태를 확인할 단서이며, 실제 예외 충족이나 공개 결론은 본문 확인 전까지 알 수 없음'
        result['evidence_limitation']='본문 정보와 법적 적용은 미확인이다. 업무주제 후보의 관련성은 agent가 작성한 메타데이터 proxy로 평가했으며 전문가 정답이 아니다.'
        return result


