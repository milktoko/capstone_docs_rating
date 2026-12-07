# AI와 규칙기반 기록물의 기록물 평가 자동화 구현

대학 기록관의 두 가지 일을 돕는 웹 앱입니다.
- **기록물 평가**: 보존기간이 끝난 기록을 폐기, 재책정, 보류 중 무엇으로 할지 제안
- **공개 재분류**: 비공개 기록 가운데 그대로 비공개로 둘 것을 제안. 나머지는 사람이 검토하고, 공개·부분공개는 사람만 정합니다.

AI는 **여러분 기관의 과거 심의 결과로 배웁니다.** 이 저장소에는 코드와 규칙만 있고, 실제 기록과 학습된 모델은 없습니다. 화면 사용법은 앱 안의 "사용 안내"에 있습니다.

## 1. 설치
필요한 것:
- Linux(또는 macOS·Windows)
- [uv](https://docs.astral.sh/uv/)
- 디스크 약 10GB
- 공개 재분류 학습용 GPU 권장(NVIDIA 드라이버 580 이상)

```bash
git clone https://github.com/milktoko/capstone_docs_rating.git && cd capstone_docs_rating
uv sync --frozen --extra cu130        # GPU가 없으면 --extra cpu

# 공개 모델 2개 내려받기 (설치할 때만 인터넷 사용)
uv run hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3 \
  --include "*.json" --include "pytorch_model.bin" --include "sentencepiece.bpe.model" --exclude "onnx/*"
uv run hf download klue/roberta-base --revision 02f94ba5e3fcb7e2a58a390b8639b0fac974a8da --local-dir models/klue-roberta-base \
  --include "*.json" --include "*.safetensors" --include "vocab.txt"

./run.sh password                     # 로그인 비밀번호 정하기 (그냥 Enter: 무작위로 만들어 한 번 보여 줌)
./run.sh start                        # http://127.0.0.1:8790
```

## 2. 우리 기관 자료 넣기
**기록물 평가**
- 화면의 "사례 저장소" 탭에 지난 해의 최종 평가심의서(심의회 의견이 있는 엑셀)를 올립니다.
  - 명령으로도 됩니다: `uv run python scripts/import_cases.py <심의서.xlsx> <연도>`
- 따로 학습할 필요는 없습니다. 판정할 때 평가연도보다 앞선 해의 사례로 AI가 알아서 기준을 만듭니다.
- 심의서 양식으로 내려받으려면 끝난 심의서 하나로 양식 틀을 만듭니다.
  - `uv run python scripts/make_form_template.py <끝난 심의서.xlsx>` → `data/form_template.xlsx`

**공개 재분류**
1. 화면의 "공개 재분류 → 과거 기록 저장소"에 지난 해들의 최종 의견서·심의서를 올립니다. 전문요원 공개여부 칸이 있어야 합니다. 두 해 이상이면 좋습니다.
2. 학습합니다. GPU 하나로 5만 건에 10분쯤 걸립니다.
   ```bash
   CUDA_VISIBLE_DEVICES=0 uv run python scripts/disclosure_train.py
   ./run.sh restart
   ```
   - 가장 최근 해로 기준을 맞추고, 그 앞 해들로 학습합니다.
   - 새 해의 심의서를 등록하면 다시 학습합니다. 있던 모델은 `models/disclosure.backup-<시각>`으로 남습니다.
3. 할 수 있으면 하기: 공개재분류 기준서를 한글로 받으려면 기준서 HWP로 틀을 만듭니다.
   - `uv run python scripts/disclosure_build_standard_template.py --source <기준서.hwp>`

## 3. 실행과 관리
| 명령 | 하는 일 |
|---|---|
| `./run.sh start` / `stop` / `restart` / `status` | 켜기·끄기. 다른 GPU: `GPU=4 ./run.sh start`, GPU 없이: `APP_DEVICE=cpu ./run.sh start` |
| `./run.sh password` | 비밀번호 바꾸기 (바로 적용, 모두 로그아웃) |
| `./run.sh unlock` | 비밀번호를 여러 번 틀려 잠긴 로그인 풀기 |
| `./run.sh logout-all` | 지금 로그인한 사람을 모두 내보내기 |

- 로그: `var/server.log`
- **Windows:** `run.sh`는 bash용입니다. 대신 이렇게 합니다.
  - 켜기: `uv run python -m app.main --port 8790` (GPU 고르기: PowerShell `$env:CUDA_VISIBLE_DEVICES=0`)
  - 비밀번호: `uv run python scripts/set_password.py`
  - 잠금 풀기: `var` 폴더에 `unlock` 빈 파일 만들기 / 모두 로그아웃: `var\session.key` 지우기
  - 다른 계정이 파일을 못 읽게 하는 설정(umask)은 Windows에 없으니, 폴더 권한으로 막아 주세요.
- **백업:** `var/` 전체(사례 저장소, 과거 기록, 준칙 판, 작업)와 `models/disclosure/`
- 실제 기록에는 사람 이름이 있을 수 있습니다. `var/`, `models/`를 메일·노트북·저장소로 옮기지 마세요.

## 4. 보안
- **로그인:** 모든 화면과 API가 로그인 뒤에 있습니다.
  - 서버에는 비밀번호 원문이 아니라 scrypt 해시만 저장합니다(`var/password`).
- **잠금:**
  - 같은 주소에서 5번 틀리면 10분 동안 잠깁니다.
  - 어디서든 한 시간에 20번 틀리면 모든 로그인이 한 시간 동안 잠깁니다.
- **파일 권한:** 앱이 만드는 파일은 같은 서버의 다른 계정이 읽을 수 없습니다(`umask 077`, `var/` 700).
- **외부 공개:** 앱은 `127.0.0.1`에서만 듣습니다. 밖에 열 때는 HTTPS 터널을 씁니다(아래).
- 브라우저는 이 사이트 밖으로 데이터를 보낼 수 없게 막았습니다(Content-Security-Policy). 올리는 엑셀은 안전하게 읽습니다(defusedxml).

### 내 도메인으로 열기 (Cloudflare 터널)
1. Cloudflare 대시보드 → Zero Trust → Networks → Tunnels → Create a tunnel
2. 토큰을 `var/tunnel.token`에 저장
3. Public Hostname: Service `HTTP`, URL `127.0.0.1:8790`
4. 실행: `uv run python scripts/demo.py --url https://<내 주소>` (앱과 터널을 같이 켜고, Ctrl+C로 같이 끔)
- **권장:** 같은 대시보드의 Access → Applications에서 이 주소에 허용할 메일만 등록하세요. 허용되지 않은 사람은 로그인 화면에도 닿지 못합니다.

## 구성
| 경로 | 내용 |
|---|---|
| `app/` | 웹 앱 (`records/` 기록물 평가, `disclosure/` 공개 재분류, `static/` 화면, `auth.py` 로그인) |
| `capstone/` | 기록물 평가 AI의 특징 만들기·k-NN 코드 |
| `data/` | 준칙(`policy.json`), 업무 규칙, 기록물 평가 설정값(`records_model.json`), 공개 재분류 세부기준·근거 규칙(`disclosure/`) |
| `scripts/` | 사례 등록, 학습, 양식 틀 만들기, 비밀번호, 시연 |
| `models/`, `var/` | 내려받은 모델·학습한 모델, 운영 데이터 (git에 없음) |
