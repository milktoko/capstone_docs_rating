"""Add the 심의회 의견 of a finished 심의서 to the case store: python scripts/import_cases.py <xlsx> <year>.

Initial store: the finished 심의서 of past years (one call per file). The web app's 사례 저장소 tab does the same
for later years.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.records.cases import CaseStore, committee_cases  # noqa: E402
from app.records.io_files import read_upload  # noqa: E402

path, year = Path(sys.argv[1]), int(sys.argv[2])
rows, info, errors, source = read_upload(path)
cases, skipped = committee_cases(rows, info, year, path.name)  # a source is the file name (as the web app names it)
store = CaseStore(ROOT / 'var/cases.sqlite')
print(f'{path.name}: rows {len(rows)}, read errors {len(errors)}, no committee label {skipped}, written {store.upsert(cases)}')
