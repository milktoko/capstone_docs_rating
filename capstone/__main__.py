from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import build
from .reviews import import_review
from .refinement import refine_pilot
from .corpus import label_corpus
from .splitting import build_split
from .independent_review import import_independent_review
from .evidence_revision import revise_evidence


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="기록물 정책 근거 파일럿 파이프라인")
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="정제본·정책·기준성능·파일럿·검수표 생성")
    build_parser.add_argument("--out", type=Path, default=root / "artifacts/pilot_v1")
    build_parser.add_argument("--use-human-reasons", action="store_true", help="명시적 정책 정보가 있는 I/K 사유를 선택적으로 검색에 사용 (기본: 미사용)")
    review_parser = commands.add_parser("import-review", help="검수한 Excel을 검증하고 별도 JSONL로 가져오기")
    review_parser.add_argument("--workbook", required=True, type=Path)
    review_parser.add_argument("--run", required=True, type=Path)
    review_parser.add_argument("--out", required=True, type=Path)
    refine_parser = commands.add_parser("refine-pilot", help="동일 파일럿의 AI 검토와 업무 규칙 개선본 생성")
    refine_parser.add_argument("--base-run", type=Path, default=root / "artifacts/pilot_v1")
    refine_parser.add_argument("--out", type=Path, default=root / "artifacts/pilot_v2")
    corpus_parser = commands.add_parser("label-corpus", help="고정된 V2 규칙으로 전체 근거 후보·검수표 생성")
    corpus_parser.add_argument("--base-run", type=Path, default=root / "artifacts/pilot_v2")
    corpus_parser.add_argument("--out", type=Path, default=root / "artifacts/corpus_v1")
    split_parser = commands.add_parser("split-corpus", help="그룹 분할 고정과 독립 검수 패킷 생성")
    split_parser.add_argument("--base-run", type=Path, default=root / "artifacts/corpus_v1")
    split_parser.add_argument("--out", type=Path, default=root / "artifacts/split_v2")
    split_parser.add_argument("--config", type=Path, default=root / "config/split_v1.json")
    independent = commands.add_parser("import-independent-review", help="정답 비공개 정책 근거 검수 결과 가져오기")
    independent.add_argument("--workbook", required=True, type=Path)
    independent.add_argument("--run", required=True, type=Path)
    independent.add_argument("--split", required=True, choices=("validation", "test"))
    independent.add_argument("--out", required=True, type=Path)
    independent.add_argument("--reviewer", required=True)
    independent.add_argument("--reviewer-type", required=True, choices=("human_expert", "human_reviewer", "ai_assistant"))
    independent.add_argument("--attest-blind-review", action="store_true", help="검수자가 심의회 GT·사람 의견·자동 후보를 참고하지 않았다는 신고")
    evidence = commands.add_parser("revise-evidence", help="train·정책 원문 검토 규칙으로 전체 근거 후보 재검토")
    evidence.add_argument("--corpus-run", type=Path, default=root / "artifacts/corpus_v1")
    evidence.add_argument("--split-run", type=Path, default=root / "artifacts/split_v2")
    evidence.add_argument("--rules", type=Path, default=root / "config/semantic_rules_v5.json")
    evidence.add_argument("--out", type=Path, default=root / "artifacts/evidence_v5")
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build(root, args.out, args.use_human_reasons)
        elif args.command == "refine-pilot":
            result = refine_pilot(root, args.base_run, args.out)
        elif args.command == "label-corpus":
            result = label_corpus(root, args.base_run, args.out)
        elif args.command == "split-corpus":
            result = build_split(root, args.base_run, args.out, args.config)
        elif args.command == "import-independent-review":
            result = import_independent_review(args.workbook, args.run, args.split, args.out,
                                               args.reviewer, args.reviewer_type, args.attest_blind_review)
        elif args.command == "revise-evidence":
            result = revise_evidence(root, args.corpus_run, args.split_run, args.rules, args.out)
        else:
            result = import_review(args.workbook, args.run, args.out)
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"오류: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
