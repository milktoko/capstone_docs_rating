"""Local batch inference. Reads metadata only; never calls the historical label parser."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import joblib
from openpyxl import Workbook, load_workbook

from .common import INPUT_FIELDS, clean, write_csv, write_json, write_jsonl
from .modeling import PolicyEngine, adapted_vectors, metadata_text, output_record, validate_input


HEADERS = {"생산부서": "department", "생산연도": "production_year", "보존기간": "retention_years",
           "보존기간 만료일": "expiry_year", "보존기간만료일": "expiry_year", "만료연도": "expiry_year",
           "제목": "title", "권수": "volumes", **{f:f for f in INPUT_FIELDS}, "record_id": "record_id"}


def parse_integer(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not an integer field")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("Fractional count/year is invalid")
        return int(value)
    text = str(value).strip()
    if text.endswith("년"):
        text = text[:-1]
    return int(text)


def canonical_row(values, row_id):
    m = {}
    for field in INPUT_FIELDS:
        value = values[field]
        m[field] = clean(value) if field in ("department", "title") and value is not None else value
        if field not in ("department", "title"):
            m[field] = parse_integer(value)
    return validate_input({"record_id": str(values.get("record_id") or row_id), "metadata": m})


def read_inputs(path):
    path = Path(path)
    valid, errors, seen = [], [], set()
    def add(rownum, fn):
        try:
            row = fn()
            if row["record_id"] in seen:
                raise ValueError("Duplicate record_id")
            seen.add(row["record_id"])
            valid.append(row)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
            errors.append({"source_row": rownum, "error": str(e), "decision": None, "review_required": True})
    def header_names(header):
        names = [HEADERS.get(str(x).strip(), str(x).strip()) for x in header]
        if len(set(names)) != len(names) or not set(INPUT_FIELDS) <= set(names):
            raise ValueError("Missing or duplicate metadata columns")
        if set(names) - set(INPUT_FIELDS) - {"record_id"}:
            raise ValueError("Generic input may contain only six metadata columns and optional record_id")
        return names
    if path.suffix.lower() == ".jsonl":
        def json_row(line):
            row = validate_input(json.loads(line))
            return canonical_row(row["metadata"], row["record_id"])
        for n,line in enumerate(path.read_text().splitlines(),1):
            if line.strip():
                add(n, lambda line=line: json_row(line))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f)
            header=header_names(next(reader))
            def csv_row(values, n):
                if len(values) != len(header):
                    raise ValueError("CSV row width differs from metadata header")
                return canonical_row(dict(zip(header, values)), f"input-{n:06d}")
            for n,values in enumerate(reader,2):
                add(n,lambda values=values,n=n: csv_row(values,n))
    elif path.suffix.lower() == ".xlsx":
        wb=load_workbook(path,read_only=True,data_only=True)
        try:
            if "통합 목록" in wb.sheetnames:
                # Existing source format: B:G only, without accessing H:L values.
                iterator=wb["통합 목록"].iter_rows(min_row=4,min_col=2,max_col=7,values_only=True)
                for n,values in enumerate(iterator,4):
                    if all(v is None for v in values):
                        continue
                    add(n,lambda values=values,n=n: canonical_row(dict(zip(INPUT_FIELDS,values)),f"R2026-{n:06d}"))
            else:
                iterator=wb.active.iter_rows(values_only=True)
                header=header_names(next(iterator))
                for n,values in enumerate(iterator,2):
                    if all(v is None for v in values):
                        continue
                    add(n,lambda values=values,n=n: canonical_row(dict(zip(header,values)),f"input-{n:06d}"))
        finally:
            wb.close()
    else:
        raise ValueError("Supported formats: .jsonl, .csv, .xlsx")
    return valid,errors


def predict_rows(bundle, rows, model_version, device="cpu"):
    if not rows:
        return []
    name=bundle["selected"]
    scores=bundle["lexical"].score(rows)
    if name != "lexical":
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(bundle["encoder"]["path"],device=device,trust_remote_code=False,local_files_only=True)
        model.max_seq_length=bundle["config"]["encoder_max_length"]
        x=model.encode([metadata_text(r) for r in rows],batch_size=bundle["config"]["encode_batch_size"],normalize_embeddings=True,show_progress_bar=True)
        if "adapter" in name:
            x=adapted_vectors(x,bundle["adapter"])
        dense=x @ bundle["policy_vectors"].T
        scores=0.7*dense+0.3*scores if "hybrid" in name else dense
    engine=PolicyEngine(bundle["policies"],bundle["rules"],bundle["config"]["evaluation_year"])
    predictions=engine.batch(rows,scores)
    clf=bundle["direct_classifier"]
    probs=clf.predict_proba([metadata_text(r) for r in rows])
    risk=1-probs[:,list(clf.classes_).index("폐기")]
    # Keep module import lazy so inference does not instantiate the experiment runner.
    from .experiments import logits
    risk=bundle["risk_calibrator"].predict(logits(risk))
    correct=bundle["correctness_calibrator"].predict([p["score"] for p in predictions])
    by_id={p["policy_id"]:p for p in bundle["policies"]}
    return [output_record(r,{**p,"evaluation_year":bundle["config"]["evaluation_year"]},by_id[p["policy_id"]],
                         float(rp),float(cp),bundle["risk_threshold"],model_version,bundle["calibration_version"])
            for r,p,rp,cp in zip(rows,predictions,risk,correct)]


def export_outputs(prefix, outputs, errors=None):
    prefix=Path(prefix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    write_jsonl(prefix.with_suffix(".jsonl"),outputs)
    flat=[]
    for r in outputs:
        e=r["evidence"][0] if r["evidence"] else {}
        flat.append({"record_id":r["record_id"],**r["metadata"],"decision":r["decision"],
            "target_retention":r["target_retention"],"raw_decision":r["raw_decision"],"policy_id":e.get("policy_id"),
            "policy_name":e.get("task_name"),"source_quote":e.get("source_quote"),"retention_quote":e.get("retention_quote"),
            "source":e.get("source"),"applicability_conditions":e.get("applicability_conditions"),
            "evidence_status":r["evidence_status"],"rationale":r["rationale"],
            **r["confidence"],"review_required":r["review_required"],"review_reasons":r["review_reasons"],
            "model_version":r["model_version"]})
    write_csv(prefix.with_suffix(".csv"),flat)
    wb=Workbook()
    ws=wb.active
    ws.title="추론결과"
    if flat:
        fields=list(flat[0])
        ws.append(fields)
        for row in flat:
            values=[]
            for k in fields:
                v=row[k]
                if isinstance(v,(dict,list)):
                    v=json.dumps(v,ensure_ascii=False)
                if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")):
                    v="'"+v
                values.append(v)
            ws.append(values)
        ws.freeze_panes="A2"
        ws.auto_filter.ref=ws.dimensions
    notes=wb.create_sheet("설명")
    for text in ("Decision은 연구용 추천이며 실제 폐기 승인 결과가 아닙니다.",
                 "빈 Decision은 판단 유보이며 심의회 클래스인 보류와 다릅니다.",
                 "raw_decision은 정책 적용 조건·위험 점검 전 진단값입니다.",
                 "정책 근거는 전문가 미검수이며 확률은 잠정 보정값입니다.",
                 "학습 원본 전체 목록을 추론한 결과는 독립 test 성능이 아닙니다."):
        notes.append([text])
    err=wb.create_sheet("입력오류")
    err.append(["source_row","error"])
    for e in errors or []:
        err.append([e["source_row"],e["error"]])
    wb.save(prefix.with_suffix(".xlsx"))
    write_jsonl(prefix.parent/(prefix.name+"_errors.jsonl"),errors or [])


def main():
    parser=argparse.ArgumentParser(description="메타데이터 6개로 정책 기반 일괄 추론")
    parser.add_argument("--model",type=Path,required=True,help="Trusted local bundle.joblib only")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="New output prefix, without extension")
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    args=parser.parse_args()
    if args.device=="cuda:0" and os.environ.get("CUDA_VISIBLE_DEVICES")!="0":
        parser.error("GPU inference requires CUDA_VISIBLE_DEVICES=0")
    if any(args.out.with_suffix(s).exists() for s in (".jsonl",".csv",".xlsx")):
        parser.error("Output already exists; choose a new prefix")
    rows,errors=read_inputs(args.input)
    bundle=joblib.load(args.model)
    outputs=predict_rows(bundle,rows,args.model.parent.parent.name,args.device)
    export_outputs(args.out,outputs,errors)
    write_json(args.out.parent/(args.out.name+"_summary.json"),{"input":str(args.input),"valid_rows":len(rows),
        "input_error_rows":len(errors),"recommendations":sum(not r["review_required"] for r in outputs),
        "review_required":sum(r["review_required"] for r in outputs),"model":str(args.model),
        "evaluation_year":bundle["config"]["evaluation_year"],"interpretation":"Batch inference, not independent evaluation"})
    print(json.dumps({"outputs":len(outputs),"errors":len(errors),"prefix":str(args.out)},ensure_ascii=False))


if __name__=="__main__":
    main()
