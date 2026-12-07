"""공개재분류 기준서 한글 틀 만들기 (models/disclosure/standard/template.hwpx, git에 없음).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/disclosure_build_standard_template.py --source '<YYYY년도 비공개기록물 재분류 기준서.hwp>'

기록관이 쓰던 기준서 한글 파일을 rhwp로 읽어 제목 띠와 유형 표 하나만 남기고 내용 칸을 모두 비운다(원본 기록 내용은 남기지 않음).
다른 해 기준서로 바꾸려면 그 파일로 다시 실행하면 된다. 글꼴·표 모양은 그 파일을 따른다.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.disclosure.hwpx import make_template, rhwp  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, help='기준서 한글 파일(.hwp)')
    ap.add_argument('--out', default=str(ROOT / 'models/disclosure/standard/template.hwpx'))
    a = ap.parse_args()
    data = make_template(a.source)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    d = rhwp().Document.from_bytes(data)
    print({'out': str(out), 'bytes': len(data), 'pages': d.page_count, 'text': d.extract_text()})


if __name__ == '__main__':
    main()
