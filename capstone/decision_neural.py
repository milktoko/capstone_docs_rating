"""Supervised Decision finetuning of the last two BGE-M3 transformer layers."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

from .common import write_json
from .decision_models import weights
from .modeling import metadata_text


class NeuralDecision:
    def __init__(self,encoder_info,seed=20261005,last_layers=2):
        self.encoder_info=encoder_info;self.seed=seed;self.max_length=256;self.device='cuda:0'
        self.state=None;self.last_layers=last_layers

    def create(self):
        torch.manual_seed(self.seed);torch.set_num_threads(8)
        tokenizer=AutoTokenizer.from_pretrained(self.encoder_info['path'],local_files_only=True)
        model=AutoModel.from_pretrained(self.encoder_info['path'],local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,attn_implementation='sdpa').to(self.device)
        prefixes=tuple(f'encoder.layer.{i}.' for i in range(24-self.last_layers,24))
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith(prefixes))
            if p.requires_grad:p.data=p.data.float()
        if not any(p.requires_grad for p in model.parameters()):raise ValueError('No trainable transformer layers found')
        head=torch.nn.Linear(model.config.hidden_size,4,device=self.device,dtype=torch.float32)
        if self.state:
            model.load_state_dict({k:torch.tensor(v,device=self.device,dtype=torch.float32) for k,v in self.state['encoder'].items()},strict=False)
            head.load_state_dict({k:torch.tensor(v,device=self.device) for k,v in self.state['head'].items()})
        return tokenizer,model,head

    def tokenize(self,tokenizer,rows):
        return tokenizer([metadata_text(r) for r in rows],padding=True,truncation=True,max_length=self.max_length,return_tensors='pt')

    def fit(self,rows,y,groups,eval_rows=None,epochs=4,class_power=.5):
        tokenizer,model,head=self.create()
        encoded=self.tokenize(tokenizer,rows)
        eval_encoded=self.tokenize(tokenizer,eval_rows) if eval_rows is not None else None
        sample_w=weights(y,groups,class_power,0)
        opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':2e-5},
                               {'params':head.parameters(),'lr':.001}],weight_decay=.01)
        rng=np.random.default_rng(self.seed);history=[];eval_predictions={}
        for epoch in range(1,epochs+1):
            model.train();head.train();total=0;start=time.time()
            order=rng.permutation(len(rows))
            for begin in range(0,len(rows),32):
                ids=order[begin:begin+32]
                batch={k:v[ids].to(self.device) for k,v in encoded.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    hidden=model(**batch).last_hidden_state[:,0,:].float()
                logits=head(hidden)
                loss=(torch.nn.functional.cross_entropy(logits,torch.tensor(np.asarray(y)[ids],dtype=torch.long,device=self.device),reduction='none')*
                    torch.tensor(sample_w[ids],dtype=torch.float32,device=self.device)).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(list(head.parameters())+[p for p in model.parameters() if p.requires_grad],1.)
                opt.step();total+=float(loss.detach())*len(ids)
            history.append({'epoch':epoch,'loss':total/len(rows),'seconds':time.time()-start})
            if eval_encoded is not None:eval_predictions[epoch]=self._predict(model,head,eval_encoded)
            print('NEURAL',self.seed,'epoch',epoch,'loss',round(total/len(rows),4),'seconds',round(time.time()-start,1),flush=True)
        self.state={'encoder':{k:p.detach().float().cpu().numpy() for k,p in model.named_parameters() if p.requires_grad},
                    'head':{k:p.detach().cpu().numpy() for k,p in head.state_dict().items()}}
        self.training_history=history
        del model,head,opt
        torch.cuda.empty_cache()
        return eval_predictions

    @torch.inference_mode()
    def _predict(self,model,head,encoded):
        model.eval();head.eval();out=[]
        for i in range(0,len(encoded['input_ids']),32):
            batch={k:v[i:i+32].to(self.device) for k,v in encoded.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                hidden=model(**batch).last_hidden_state[:,0,:].float()
            logits=head(hidden)
            out.append(torch.softmax(logits,dim=-1).cpu().numpy())
        return np.concatenate(out)

    def predict(self,rows):
        tokenizer,model,head=self.create()
        result=self._predict(model,head,self.tokenize(tokenizer,rows))
        del model,head
        torch.cuda.empty_cache();return result


def main():
    from .decision_research import Research
    root=Path(__file__).resolve().parent.parent
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=root/'artifacts/experiments/decision_first_v2')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':parser.error('CUDA_VISIBLE_DEVICES=0 required')
    research=Research(root,args.out)
    info=json.loads((root/'artifacts/experiments/research_v1/encoder.json').read_text())
    probabilities={epoch:np.zeros((len(research.rows),4)) for epoch in (1,2,3,4)}
    histories=[]
    for fold,(tr,va) in enumerate(research.splits()):
        cache=args.out/'search'/f'neural_fold_{fold}.npz'
        if cache.exists():
            d=np.load(cache);pred={epoch:d[f'epoch{epoch}'] for epoch in probabilities}
        else:
            model=NeuralDecision(info,seed=research.seed+fold)
            pred=model.fit([research.rows[i] for i in tr],research.y[tr],research.groups[tr],
                [research.rows[i] for i in va],epochs=4)
            np.savez_compressed(cache,**{f'epoch{k}':v for k,v in pred.items()},indices=va)
            histories.append({'fold':fold,'history':model.training_history})
            del model
        for epoch in probabilities:probabilities[epoch][va]=pred[epoch]
    results=[]
    for epoch,p in probabilities.items():
        name=f'neural_last2_e{epoch}'
        cfg={'name':name,'kind':'transformer','mode':'text','epochs':epoch,'class_power':.5,'last_trainable_layers':2}
        result={'config':cfg,'metrics':research.score(p),'status':'completed','training':'Last two BGE layers + new classifier head; train only'}
        np.savez_compressed(args.out/'search'/(name+'.npz'),probabilities=p,indices=np.arange(len(p)))
        write_json(args.out/'search'/(name+'.json'),result);results.append(result)
        print(name,'acc',result['metrics']['accuracy'],'f1',result['metrics']['macro_f1'],'danger',result['metrics']['dangerous_disposal_count'],flush=True)
    write_json(args.out/'search/neural_history.json',histories)


if __name__=='__main__':
    from capstone.decision_neural import main as module_main
    module_main()
