"""공개재분류 기준서 — 유형별 자동 초안, 사람이 고친 칸 저장, 한글(HWPX) 내보내기 (hwpx.py, rhwp-python).

서식은 연도별 '비공개기록물 공개재분류 추진계획(안)'의 [공개재분류 기준서 서식]을 따른다.
  ■ 대상 기록물   기록물 유형 / 생산기관 및 처리부서 / 기록물 제목 / 생산년도 / 수량
  ■ 기록물 내용   개요 / 기록물 상세내용
  ■ 재분류 결과   기존 공개이력 / 재분류 검토의견 / 비공개 대상정보
유형을 나누는 기본 낱말은 2017~2022년 기준서의 유형·기록물 제목·철명과 그해 기록물철(단위업무) 이름에서 골랐다
(2024년 시험 자료는 보지 않음). '유형 나누기'에서 바꾸면 var/disclosure/record_types.json 에 저장되어 모든 작업에 쓰인다.
낱말 규칙은 제안일 뿐이고, 작업마다 '유형 확정' 단계에서 사람이 건 단위로 고쳐 확정한다(types.json). 기준서는 그 유형으로
나눈다. 담당자의 유형별 목록과 비교하면 낱말 규칙은 2024년 철 기준 64%를 맞혔고, 담당자도 13%의 건을 같은 철의 다른
유형으로 나눴다(scripts/eval_type_association.py).
초안의 공개구분은 사람이 확인한 결과(확정·변경)와 과거 재분류 결과만 적는다. AI는 비공개 사유(호) 후보만 보탠다.
"""
import json
import re
from pathlib import Path
from collections import Counter
from datetime import datetime

from . import hwpx

FIELDS = ('dept', 'titles', 'years', 'count', 'overview', 'details', 'history', 'opinion', 'info')
OTHER = '기타'
TOP = 8  # 기록물철 written into the draft of each type (the real 기준서 lists 4~10)

# 기본 유형표는 학교의 가장 최근(2024년) 유형별 분류 방식이다. 지침(2026년 대학 기록물관리 지침 8절)은 유형 목록을 정하지
# 않고 기관이 정한다(기준서 서식의 유형 칸은 '예시'). 'from' 은 과거 담당자가 쓴 유형 이름(typelearn.canon)으로, 분류기가
# 배운 과거 유형을 이 유형으로 모은다. 이름을 바꾸거나 합쳐도 'from' 만 맞추면 다시 판정하지 않고 바로 따른다.
_K = {
    '감사·민원·소송': ('감사 국정감사 국회 의원요구 요구자료 행정지도 수감 서면질의 감사원 부패방지 청렴 '
                  '민원 소송 행정심판 소청 가처분 집행정지 고소 고발 진정 이의신청 건의 탄원 국민신문고 손해배상', '감사 민원·소송'),
    '계약·회계': ('계약 회계 지급 납부 세입 세출 급여 인건비 수당 연말정산 보험료 소득세 지방세 주민세 예탁금 환불 반납 물품 구입 '
               '조달 등록금 예산 정산 원천징수 과세 품의 지출 경비 비용 입찰 보험금 기탁 발전기금 강의료 기금 재무 결산 수입 대금 '
               '송금 사업비 연구비 회원제 맞춤형복지 복지', '기탁서'),
    '인사·상훈': ('인사 임용 채용 승진 전보 발령 신원 전력조회 결격 징계 공채 면직 퇴직 복직 휴직 포상 표창 상훈 훈장 공적 근무성적 '
               '평정 경력 호봉 재임용 위촉 공무원범죄 경고 시험위원 심사위원 평가위원 교수추천 연구교수 전입 전출 정원 겸직 파견 '
               '고용계약 계약직 병역', ''),
    '보안·개인정보보호': ('보안 개인정보 비밀 대외비 재난 안전교육 비상 을지 충무 정보보호 사이버 암호화 안전관리 연구실안전 연구활동종사자 민방위', ''),
    '학사·학생': ('학적 학력조회 졸업 성적 장학 학자금 근로장학 교육조교 수강 계절수업 휴학 복학 제적 퇴학 학점 논문 학위 생활기록부 '
               '교류학생 재이수 교육급여 기초생활 기초수급 저소득 학생 학사 교육과정 교육실습 교직이수 전공 수업 교과 강의', '학사·장학'),
    '총무': ('근무상황 출장 회의록 위원회 국외여행 국외출장 귀국보고 자율연수 연수 재산등록 정보공개 복무 연가 서무 관인 문서 행사 의전 '
           '차량 시설 공사 보수', '시설·공사'),
    '입시·고시': ('입시 입학 모집 전형 합격 편입 재입학 면접 수능 신입생 고사 출제 재외국민 의전원 정시 수시', ''),
    '연구·사업': ('연구과제 연구소 연구원 연구실 연구윤리 산학협력 산학 협약 사업단 사업계획 국책 지원사업 학술 BK21 LINC RIS 특허 기술이전', ''),
}
DEFAULT_TYPES = [{'name': n, 'keywords': k.split(), 'from': f.split()} for n, (k, f) in _K.items()]


def norm(s):
    """기록물철·제목 묶음 이름: 숫자는 00 (기준서의 '00학년도'처럼), 공백 정리."""
    return re.sub(r'\s+', ' ', re.sub(r'\d+', '00', str(s or ''))).strip()


def _squash(s):
    return re.sub(r'\s+', '', str(s or ''))


class TypeStore:
    def __init__(self, path):
        self.path = path

    def get(self):
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {'types': DEFAULT_TYPES, 'default': True, 'updated': None}

    def save(self, types):
        clean, seen = [], set()
        for t in types:
            name = re.sub(r'\s+', ' ', t['name']).strip()
            if not name:
                raise ValueError('유형 이름이 비어 있습니다.')
            if name == OTHER or name in seen:
                raise ValueError(f"유형 이름 '{name}'을 쓸 수 없습니다 (중복이거나 '기타'는 자동으로 붙습니다).")
            seen.add(name)
            kws = list(dict.fromkeys(k.strip() for k in t['keywords'] if k.strip()))
            if not kws:
                raise ValueError(f"'{name}' 유형에 낱말이 하나도 없습니다.")
            past = [x for x in dict.fromkeys(re.sub(r'\s+', ' ', x).strip() for x in t.get('from') or []) if x and x != name]
            clean.append({'name': name, 'keywords': kws, 'from': past})
        if not clean:
            raise ValueError('유형이 하나 이상 있어야 합니다.')
        data = {'types': clean, 'default': False, 'updated': datetime.now().strftime('%Y-%m-%d %H:%M')}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        return data

    def reset(self):
        self.path.unlink(missing_ok=True)
        return self.get()


def classifier(types):
    """기록물철(2배)·제목에 들어 있는 낱말 길이의 합이 가장 큰 유형. 하나도 없으면 '기타'."""
    names = [t['name'] for t in types]
    kws = [[_squash(k) for k in t['keywords'] if _squash(k)] for t in types]
    folder_cache = {}

    def cls(folder, title):
        f = _squash(folder)
        if f not in folder_cache:
            folder_cache[f] = [sum(2 * len(k) for k in ks if k in f) for ks in kws]
        t = _squash(title)
        best, score = OTHER, 0
        for name, fs, ks in zip(names, folder_cache[f], kws):
            s = fs + sum(len(k) for k in ks if k in t)
            if s > score:
                best, score = name, s
        return best
    return cls


# ---- 작업마다 사람이 정하는 유형 (유형 확정 단계): 건 단위. 정하지 않은 건은 낱말 규칙의 자동 제안을 쓴다. ----
# var/disclosure/jobs/<id>/types.json: see routes._types_saved (사람이 옮긴 건 + 확정 때의 고정본).
def auto_types(items, types):
    """(자동 제안, 확인 필요) per row: 낱말 규칙 + 과거 유형 분류기 (typelearn.suggest)."""
    from .typelearn import suggest
    return suggest(items, types, OTHER, classifier(types))


def type_order(types, used=()):
    """유형 나누기 설정의 순서, 그다음 이 작업에서만 쓰는 이름(설정에서 바뀌거나 빠진 유형), 마지막에 '기타'."""
    names = [t['name'] for t in types]
    extra = sorted(set(used) - set(names) - {OTHER})
    return names + extra + [OTHER]


def _new():
    return {'n': 0, 'dept': Counter(), 'ai': Counter(), 'codes': Counter(), 'items': Counter(), 'human': Counter(),
            'hcodes': Counter(), 'limits': Counter()}


def collect(items, reviews, types, assign=None):
    """assign: 유형 per row (the job's 유형 확정). Without it the keyword rule decides."""
    cls = classifier(types)
    secs = {}
    for k, r in enumerate(items):
        name = assign[k] if assign is not None else cls(r['folder_title'], r['title'])
        s = secs.setdefault(name, {**_new(), 'name': name, 'years': Counter(), 'folders': {}})
        key = norm(r['folder_title']) or '(기록물철 없음)'
        f = s['folders'].setdefault(key, {**_new(), 'title': key, 'raw': Counter(), 'memos': Counter(), 'titles': Counter()})
        rv = reviews.get(str(r['i']))
        e = r['evidence']
        for x in (s, f):
            x['n'] += 1
            x['dept'][r['department'] or '(부서 없음)'] += 1
            x['ai'][r['action']] += 1
            x['codes'].update(e['shown_codes'])
            x['items'].update(e['shown_items'])
            if rv:
                x['human'][rv['decision']] += 1
                x['hcodes'].update(rv.get('codes') or [])
                if rv.get('limit'):
                    x['limits'][rv['limit']] += 1
        y = re.match(r'\s*((?:19|20)\d\d)', str(r.get('date') or ''))
        if y:
            s['years'][int(y.group(1))] += 1
        f['raw'][r['folder_title']] += 1
        f['titles'][norm(r['title'])] += 1
        if rv and rv.get('memo'):
            f['memos'][rv['memo']] += 1
    order = type_order(types, secs)
    return [secs[n] for n in order if n in secs]


def past_index(rows):
    """rows: (기록물철, 연도, 공개구분, 건수) of past records → {묶음 이름: {'years': {..}, '공개': n, ...}}."""
    out = {}
    for folder, year, decision, n in rows:
        p = out.setdefault(norm(folder), {'years': Counter(), '공개': 0, '부분공개': 0, '비공개': 0})
        p['years'][year] += n
        if decision in p:
            p[decision] += n
    return out


class Names:
    def __init__(self, doc):
        self.clause = {c['code']: c for c in doc['clauses']}
        code_of = {c['id']: c['code'] for c in doc['clauses']}
        self.item = {}
        for x in doc['items']:
            short = x.get('short') or re.sub(r'^\s*[\w가-힣]{1,3}[.)]\s*', '', x.get('text', ''))[:24].strip()
            self.item[x['id']] = (code_of.get(x['clause']), f"{code_of.get(x['clause'], '?')}-{x['label']} {short}".strip())

    def code(self, code):
        c = self.clause.get(code)
        return f"{code}호 {c['short']}" if c and c.get('short') else f'{code}호'

    def codes_with_items(self, codes, items, limit=3):
        """'6호 개인 사생활 정보(6-3 …, 6-4 …)' for the 호 in `codes` (most frequent first)."""
        parts = []
        for code, _ in codes.most_common():
            its = [self.item[i][1] for i, _ in items.most_common() if i in self.item and self.item[i][0] == code][:limit]
            parts.append(self.code(code) + (f"({', '.join(its)})" if its else ''))
        return ', '.join(parts)


def _dept_text(dept):
    top = dept.most_common(1)[0][0]
    return top if len(dept) == 1 else f'{top} 등 {len(dept)}개 부서'


def _years_text(years):
    n = sum(years.values())
    ys = sorted(y for y, c in years.items() if c >= 0.01 * n)
    if not ys:
        return ''
    return f'{ys[0]}년도' if ys[0] == ys[-1] else f'{ys[0]}~{ys[-1]}년도'


def _human_text(h):
    return ' · '.join(f'{d} {h[d]:,}건' for d in ('공개', '부분공개', '비공개') if h[d])


def _past_text(p):
    if not p:
        return ''
    years = '·'.join(str(y) for y in sorted(p['years']))
    return f"과거 재분류({years}년) 같은 철: " + ' · '.join(f'{d} {p[d]:,}건' for d in ('공개', '부분공개', '비공개') if p[d])


def drafts(s, names, past):
    fs = sorted(s['folders'].values(), key=lambda f: (-f['n'], f['title']))
    reviewed = sum(s['human'].values())
    details, opinion = [], []
    for f in fs[:TOP]:
        cand = names.codes_with_items(f['codes'], f['items'])
        details += [f"❏ 철명 : {f['title']}",
                    f"{f['n']:,}건({_dept_text(f['dept'])}). 제목으로 본 비공개 사유 후보: {cand or '특정하지 못함'} — 본문 확인 필요"]
        k = sum(f['human'].values())
        line = (f"- ‘{f['title']}’: 확인 {k:,}/{f['n']:,}건 — {_human_text(f['human'])}" if k
                else f"- ‘{f['title']}’({f['n']:,}건): 검토의견 작성 필요")
        if f['limits']:
            line += f". 공개제한 부분: {', '.join(x for x, _ in f['limits'].most_common(3))}"
        if f['memos']:
            line += f". 메모: {' / '.join(x for x, _ in f['memos'].most_common(2))}"
        pt = _past_text(past.get(f['title']))
        opinion.append(line + (f' [{pt}]' if pt else ''))
    if len(fs) > TOP:
        rest = fs[TOP:]
        details.append(f"그 밖에 기록물철 {len(rest):,}개({sum(f['n'] for f in rest):,}건)")
    codes = s['hcodes'] + s['codes']
    info = names.codes_with_items(codes, s['items']) if codes else ''
    info_lines = [info or '제목만으로 비공개 사유를 특정하지 못함 (본문 확인 필요)']
    if s['limits']:
        info_lines.append('공개제한 부분(확인한 기록): ' + ', '.join(x for x, _ in s['limits'].most_common(5)))
    overview = (f"{s['name']} 관련 비공개 기록물 {s['n']:,}건입니다. 기록물철 {len(fs):,}개, {len(s['dept'])}개 부서에서 생산했습니다."
                + (f" 이 중 {reviewed:,}건을 확인했습니다({_human_text(s['human'])})." if reviewed else ''))
    return {
        'dept': _dept_text(s['dept']),
        'titles': ', '.join(f['title'] for f in fs[:6]) + (' 등' if len(fs) > 6 else ''),
        'years': _years_text(s['years']),
        'count': f"{s['n']:,}건",
        'overview': overview,
        'details': '\n'.join(details),
        'history': '비공개',
        'opinion': '\n'.join(opinion),
        'info': '\n'.join(info_lines),
    }


def make(meta, items, reviews, doc, types, past_rows, saved, assign=None):
    names = Names(doc)
    past = past_index(past_rows)
    secs = collect(items, reviews, types, assign)
    out = []
    for s in secs:
        fs = sorted(s['folders'].values(), key=lambda f: (-f['n'], f['title']))
        out.append({
            'name': s['name'], 'n': s['n'], 'reviewed': sum(s['human'].values()),
            'draft': drafts(s, names, past),
            'saved': {k: v for k, v in (saved.get('sections', {}).get(s['name']) or {}).items() if k in FIELDS},
            'folders': [{'title': f['title'], 'raw': f['raw'].most_common(1)[0][0], 'n': f['n'], 'dept': _dept_text(f['dept']),
                         'ai_np': f['ai'][2], 'ai_rv': f['ai'][1], 'cand': names.codes_with_items(f['codes'], f['items'], 2),
                         'human': dict(f['human']), 'past': _past_text(past.get(f['title'])),
                         'titles': [t for t, _ in f['titles'].most_common(3)]} for f in fs[:40]],
            'n_folders': len(fs),
        })
    v = meta.get('criteria_version') or {}
    return {'title_draft': f"{meta['year']}년도 비공개기록물 공개재분류 기준서", 'title': saved.get('title') or '',
            'types': [s['name'] for s in secs], 'all_types': [t['name'] for t in types], 'sections': out,
            'updated': saved.get('updated'), 'criteria': f"{v.get('title', '')} ({v.get('effective_date', '')})",
            # edits saved under a type name that has no records now (type renamed or removed) — kept, not shown
            'hidden': {k: v for k, v in saved.get('sections', {}).items() if k not in {s['name'] for s in secs}}}


TEMPLATE = Path(__file__).resolve().parents[2] / 'models/disclosure/standard/template.hwpx'


def write(std, doc):
    """한글 문서(HWPX) bytes — 실제 기준서 한글 파일에서 만든 틀(hwpx.make_template)에 내용을 채운다."""
    if not TEMPLATE.exists():
        raise ValueError('기준서 한글 틀이 없습니다. 서버에서 scripts/disclosure_build_standard_template.py 를 실행해 주세요.')
    return hwpx.fill(TEMPLATE.read_bytes(), std, doc)
