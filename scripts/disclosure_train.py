"""공개 재분류 모델 학습 — 과거 기록 저장소의 최종 공개구분으로 models/disclosure/ 를 만듭니다 (app/disclosure/train.py).

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/disclosure_train.py              # 저장소의 모든 연도
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/disclosure_train.py --until 2024 # 2024년 앞 연도만

When: on a new server after registering past 최종 심의서 (웹 화면 → 공개 재분류 → 과거 기록 저장소), and again after a
new year is registered. The latest year tunes the system and the earlier years train it, so two or more years are
best. About 10 minutes on one GPU for ~50,000 records (CPU: hours). Needs models/klue-roberta-base (README).
A model already in --out is kept as <out>.backup-<시각> (its standard/ 한글 틀 is copied over). Restart the app after:
./run.sh restart. Prints counts only, never titles.
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.common import VAR  # noqa: E402
from app.disclosure.cases import DisclosureCaseStore  # noqa: E402
from app.disclosure.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='*', help='쓸 연도 (기본: 저장소의 모든 연도)')
    ap.add_argument('--until', type=int, help='이 연도보다 앞선 연도만 씀')
    ap.add_argument('--out', default=str(ROOT / 'models/disclosure'))
    ap.add_argument('--base', default=str(ROOT / 'models/klue-roberta-base'), help='RoBERTa 원본 모델 폴더')
    ap.add_argument('--device', default='cuda', help='cuda (없으면 cpu) 또는 cpu')
    a = ap.parse_args()
    store = DisclosureCaseStore(VAR / 'disclosure/cases.sqlite')
    years = a.years or store.years()
    if a.until:
        years = [y for y in years if y < a.until]
    if not years:
        sys.exit('과거 기록 저장소에 쓸 연도가 없습니다. 웹 화면의 과거 기록 저장소에 최종 심의서를 먼저 등록해 주세요.')
    if not (Path(a.base) / 'config.json').exists():
        sys.exit(f'{a.base} 에 RoBERTa 원본 모델이 없습니다. README의 설치 순서대로 내려받아 주세요.')
    device = a.device
    if device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            print('GPU를 찾지 못해 CPU로 학습합니다(몇 시간 걸릴 수 있습니다).', flush=True)
            device = 'cpu'
    out = Path(a.out)
    new = out.with_name(out.name + '.new')
    if new.exists():
        shutil.rmtree(new)
    print(f'학습 연도 {years} → {out}', flush=True)
    train(store, years, new, a.base, device, say=lambda s: print(s, flush=True))
    if (out / 'standard').exists():
        shutil.copytree(out / 'standard', new / 'standard')
    if out.exists():
        backup = out.with_name(f"{out.name}.backup-{datetime.now().strftime('%Y%m%d-%H%M')}")
        out.rename(backup)
        print(f'있던 모델은 {backup} 로 옮겼습니다.')
    new.rename(out)
    print(f'새 모델: {out}. 앱을 다시 시작하면 씁니다: ./run.sh restart')


if __name__ == '__main__':
    main()
