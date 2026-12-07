"""Batch CLI for the Decision-first model. No committee/human fields are consumed."""
import argparse
import os
from pathlib import Path
import json
import joblib

from .inference import read_inputs
from .modeling import metadata_text
from .decision_finalize import raw_probabilities,risk_values
from .decision_delivery import temperature,make_outputs,export_outputs
from .common import write_json,write_jsonl


def predict(bundle,rows,device='cpu'):
    if not rows:return []
    from sentence_transformers import SentenceTransformer
    encoder=SentenceTransformer(bundle['encoder']['path'],device=device,trust_remote_code=False,local_files_only=True)
    encoder.max_seq_length=512
    emb=encoder.encode([metadata_text(r) for r in rows],batch_size=32,normalize_embeddings=True,show_progress_bar=True)
    raw=raw_probabilities(bundle,rows,emb);p=temperature(raw,bundle['calibration']['temperature'])
    from .common import GT_LABELS
    labels=[GT_LABELS[i] for i in raw.argmax(1)]
    sidecars=bundle['sidecar'].batch(rows,labels,emb)
    return make_outputs(rows,p,sidecars,bundle,risk_values(bundle,rows,raw))


def main():
    parser=argparse.ArgumentParser(description='Decision 우선 + 보조 정책 검색')
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='New output prefix without extension')
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    args=parser.parse_args()
    if args.device=='cuda:0' and os.environ.get('CUDA_VISIBLE_DEVICES')!='0':parser.error('CUDA_VISIBLE_DEVICES=0 required')
    if any(args.out.with_suffix(ext).exists() for ext in ('.jsonl','.xlsx','.csv')):parser.error('Use a new output prefix')
    rows,errors=read_inputs(args.input)
    bundle=joblib.load(args.model)
    outputs=predict(bundle,rows,args.device)
    export_outputs(args.out,outputs)
    write_jsonl(args.out.parent/(args.out.name+'_errors.jsonl'),errors)
    summary={'n':len(outputs),'input_errors':len(errors),'decision_present':sum(o['decision'] is not None for o in outputs),
        'review_required':sum(o['review_required'] for o in outputs),'model':str(args.model),'year':bundle['year']}
    write_json(args.out.parent/(args.out.name+'_summary.json'),summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
