"""Write the 담당자's 기록물 유형 of past rounds into the 과거 기록 저장소 (cases.rtype), for the 유형 자동 제안
(app/disclosure/typelearn.py). Reads each round's 대상목록(유형별 분류) file (sheet name = 유형) and matches its records to
the stored records of that year by 건 제목 · 생산부서 · 생산일자. Prints counts only. Run once per server (and again
when a new round's 유형별 목록 arrives); a job's 확정한 유형 are added by 심의 결과 올리기 without this script.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/disclosure_import_types.py --data <데이터 폴더> [--var DIR] [--dry-run]
"""
import argparse
import collections
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.disclosure.cases import DisclosureCaseStore  # noqa: E402
from app.disclosure.typelearn import match_key, read_type_list  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder with <연도>년/*유형별* files')
    ap.add_argument('--var', default=str(ROOT / 'var'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    store = DisclosureCaseStore(Path(a.var) / 'disclosure/cases.sqlite')
    total = 0
    for folder in sorted(glob.glob(f'{a.data}/*년')):
        year = int(Path(folder).name[:4])
        files = sorted(glob.glob(f'{folder}/*유형별*'))
        if not files:
            continue
        stored = collections.defaultdict(list)
        for key, title, dept, date in store.type_rows(year):
            stored[match_key(title, dept, date)].append(key)
        labels, missing = {}, 0
        listed = read_type_list(files[0])
        for typ, _folder, title, dept, date in listed:
            keys = stored.get(match_key(title, dept, date))
            if not keys:
                missing += 1
                continue
            labels[keys.pop(0)] = typ  # several records can share title·부서·날짜: one stored record each
        n = 0 if a.dry_run else store.set_types(labels)
        total += n
        print(year, Path(files[0]).name, '| 목록', len(listed), '| 맞춤', len(labels), '| 못 맞춤', missing, '| 저장', n,
              '| 유형', dict(collections.Counter(labels.values()).most_common()))
    print('저장한 건', total, '| 저장소의 과거 유형', store.type_counts())


if __name__ == '__main__':
    main()
