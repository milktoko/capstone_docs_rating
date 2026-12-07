"""Make (again) the 공개 재분류 연습용 샘플 from this server's 과거 기록 저장소 (app/disclosure/samples.py).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/disclosure_make_samples.py

The app also makes them by itself the first time the screen asks and they are missing, so this is only needed to
replace them (e.g. after registering a newer year). Files: var/disclosure/samples/ (not in git: titles may hold names).
Prints counts only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.common import VAR  # noqa: E402
from app.disclosure import samples  # noqa: E402
from app.disclosure.cases import DisclosureCaseStore  # noqa: E402

folder = VAR / 'disclosure/samples'
for name in (*samples.FILES, 'samples.json', 'sample_2024_60.xlsx', 'sample_2024_60_answers.xlsx'):
    (folder / name).unlink(missing_ok=True)
info = samples.build(folder, DisclosureCaseStore(VAR / 'disclosure/cases.sqlite'))
print(json.dumps(info, ensure_ascii=False) if info else '과거 기록 저장소에 62건 이상인 연도가 없어 샘플을 만들지 못했습니다.')
