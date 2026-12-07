"""AI 상세 분석 download (format=detail): one row per record with the AI result, evidence and the human review.
The AI never writes 공개·부분공개; the 최종 공개구분 columns come only from a saved human review.
(The 공개재분류 기준서 download is standard.py / hwpx.py.)
"""
import io

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


def write_detail(meta, data, reviews, types=None):
    """types: 유형 per row (the job's 유형 확정 or 자동 제안)."""
    S = data['rows']['strings']
    wb = Workbook()
    ws = wb.active
    ws.title = 'AI 판단 결과'
    head = ['순번', '시트', '행', '문서번호', '유형', '기록물철', '제목', '생산부서', '전자여부', '생산일자',
            '확인 상태', '최종 공개구분(사람)', '비공개 사유(호, 사람)', '공개제한 부분(사람)', '메모', '검토자', '확인 시각',
            'AI 판단', '판단 경로', '비공개 방향 참고점수', '검토 순서', '근거 상태', '호수 후보', '세부항목 후보', '추천 사유',
            '세부기준 판 메모', '전문가 확인사항', '처음 보는 부서', '비슷한 과거 기록(연도·공개구분·유사도, 상위 3건)']
    ws.append(head)
    past = data.get('past', {})
    for r in data['rows']['items']:
        rv = reviews.get(str(r['i']), {})
        e = r['evidence']
        near = '; '.join(f"{past[k]['year']} {past[k]['decision']} ({s:.2f})" for k, s in r['near'][:3] if k in past)
        status = {'confirmed': '확정', 'changed': '변경'}.get(rv.get('status'), '미확인') + (' (일괄)' if rv.get('batch') else '')
        ws.append([r['i'] + 1, r['sheet'], r['row'], r['doc_no'], types[r['i']] if types else '', r['folder_title'], r['title'], r['department'],
                   r['electronic_status'], r['date'], status,
                   rv.get('decision', ''), ', '.join(f'{c}호' for c in rv.get('codes', [])), rv.get('limit', ''), rv.get('memo', ''),
                   rv.get('reviewer', ''), rv.get('time', ''),
                   r['ai'], r.get('path_text', ''), r['score'], r.get('rank', ''), e['status'],
                   ', '.join(f'{c}호' for c in e['shown_codes']), ', '.join(x.replace('JBNU-9-1-', '') for x in e['shown_items']),
                   S[e['reason']], '\n'.join(e.get('version_notes') or []), '\n'.join(S[i] for i in e['checks']),
                   '' if r['dept_known'] else '예', near])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill('solid', fgColor='DDE6F1')
        c.alignment = Alignment(wrap_text=True, vertical='top')
    widths = [6, 10, 5, 14, 12, 30, 40, 14, 8, 11, 8, 10, 12, 20, 20, 8, 17, 11, 22, 9, 8, 22, 8, 12, 50, 30, 50, 8, 30]
    for k, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, k + 1).column_letter].width = w
    ws.freeze_panes = 'H2'
    ws.auto_filter.ref = ws.dimensions
    guide = wb.create_sheet('읽는 법')
    cv = meta.get('criteria_version') or {}
    for line in [
        'AI 판단은 "비공개 추천" 또는 "검토 필요"만 냅니다. 공개·부분공개는 AI가 정하지 않습니다.',
        '최종 공개구분(사람) 칸은 화면에서 확정·변경한 행만 채워집니다. 미확인 행은 아직 사람이 보지 않은 행입니다.',
        '확인 상태의 "(일괄)"은 여러 건을 한꺼번에 확정·변경한 행입니다.',
        '유형은 유형 확정 단계에서 정한 기록물 유형입니다(확정 전이면 자동 제안).',
        '공개재분류 심의서(최종)는 따로 내려받습니다. 그 파일의 전문요원 의견 칸에는 사람이 확정·변경한 결과만 들어갑니다.',
        '비공개 방향 참고점수는 과거 기록에서 배운 점수이며 확률이나 법적 판단이 아닙니다.',
        '근거 후보는 제목·철명만 보고 고른 확인 과제입니다. 본문 확인과 예외(다만) 검토는 전문가가 해야 합니다.',
        f"평가연도 {meta['year']} · 세부기준 {cv.get('title', '')} ({cv.get('effective_date', '')}) · 원본 파일 {meta['filename']}",
    ]:
        guide.append([line])
    guide.column_dimensions['A'].width = 110
    if data['read']['n_errors']:
        bad = wb.create_sheet('판정에서 뺀 행')
        bad.append(['시트', '행', '이유'])
        for x in data['read']['errors']:
            bad.append([x['sheet'], x['row'], x['reason']])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
