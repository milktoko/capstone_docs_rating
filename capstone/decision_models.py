"""Decision-first estimators; exclusively six-field metadata, no policy or human opinions."""
from __future__ import annotations
from collections import Counter
import re

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .common import GT_LABELS
from .modeling import metadata_text, validate_input


def numeric_features(rows, year=2026):
    return np.array([[m['production_year']-2000,m['retention_years'],m['expiry_year']-2000,
        year-m['expiry_year'],np.log1p(m['volumes']),
        float(m['production_year']+m['retention_years']!=m['expiry_year'])]
        for m in [validate_input(r)['metadata'] for r in rows]],dtype=np.float32)


def title_text(row):
    m=validate_input(row)['metadata']
    title=re.sub(r'(?:19|20)\d{2}(?:학년도|회계년도|회계연도|년도|년)?',' 연도 ',m['title'])
    title=re.sub(r'\d{1,2}(?:[~～-]\d{1,2})?월|\d{1,2}일',' 날짜 ',title)
    return title+' '+title+' 부서 '+m['department']


def categoricals(rows):
    result=[]
    for r in rows:
        m=validate_input(r)['metadata'];age=2026-m['expiry_year']
        recent='recent' if age<=1 else 'middle' if age<=4 else 'old'
        result.append({'department':m['department'],'retention':str(m['retention_years']),
                       'department_retention':m['department']+'/'+str(m['retention_years']),
                       'department_recency':m['department']+'/'+recent})
    return result


class FeatureBuilder:
    def __init__(self,mode):self.mode=mode

    def fit_transform(self,rows,embeddings=None):
        self.vectorizer=None;self.svd=None
        if self.mode in ('raw','structured','hybrid','tree'):
            self.vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=60000,sublinear_tf=True)
            texts=[metadata_text(r) if self.mode=='raw' else title_text(r) for r in rows]
            char=self.vectorizer.fit_transform(texts)
            if self.mode=='tree':
                self.svd=TruncatedSVD(n_components=min(96,len(rows)-1,char.shape[1]-1),random_state=20261005)
                self.svd.fit(char)
        self.dictvec=DictVectorizer();self.dictvec.fit(categoricals(rows))
        self.scaler=StandardScaler().fit(numeric_features(rows))
        return self.transform(rows,embeddings)

    def transform(self,rows,embeddings=None):
        char=None
        if self.vectorizer is not None:
            char=self.vectorizer.transform([metadata_text(r) if self.mode=='raw' else title_text(r) for r in rows])
        if self.mode=='raw':return char.tocsr()
        cat=self.dictvec.transform(categoricals(rows)).astype(np.float32)
        num=sparse.csr_matrix(self.scaler.transform(numeric_features(rows))*.25)
        if self.mode=='structured':return sparse.hstack([char,cat*.5,num],format='csr')
        if embeddings is None:raise ValueError('Frozen semantic embeddings required')
        dense=sparse.csr_matrix(np.asarray(embeddings,dtype=np.float32)*3)
        if self.mode=='hybrid':return sparse.hstack([char,cat*.5,num,dense],format='csr')
        if self.mode=='dense':return sparse.hstack([dense,cat*.5,num],format='csr')
        if self.mode=='tree':return np.hstack([self.svd.transform(char),embeddings,cat.toarray(),num.toarray()]).astype(np.float32)
        raise ValueError(self.mode)


def weights(y,groups,class_power=.5,family_power=0):
    counts=Counter(map(int,y));gcounts=Counter(groups)
    values=np.array([(len(y)/counts[int(t)])**class_power/(gcounts[g]**family_power) for t,g in zip(y,groups)])
    return values/values.mean()


class MLP:
    def __init__(self,config,seed):self.config=config;self.seed=seed
    def fit(self,x,y,sample_weight):
        import torch
        torch.set_num_threads(8);torch.manual_seed(self.seed)
        if sparse.issparse(x):x=x.toarray()
        self.scaler=StandardScaler().fit(x)
        xx=self.scaler.transform(x).astype(np.float32)
        self.input_dim=xx.shape[1]
        model=torch.nn.Sequential(torch.nn.Linear(self.input_dim,256),torch.nn.GELU(),torch.nn.Dropout(.25),torch.nn.Linear(256,4)).to('cuda:0')
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
        xx=torch.tensor(xx,device='cuda:0');yy=torch.tensor(y,dtype=torch.long,device='cuda:0');ww=torch.tensor(sample_weight,dtype=torch.float32,device='cuda:0')
        for epoch in range(self.config.get('epochs',100)):
            model.train();opt.zero_grad()
            loss=(torch.nn.functional.cross_entropy(model(xx),yy,reduction='none')*ww).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        self.state={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
        del model,xx,yy,ww
        torch.cuda.empty_cache()
        self.classes_=np.arange(4)
        return self
    def predict_proba(self,x):
        if sparse.issparse(x):x=x.toarray()
        x=self.scaler.transform(x).astype(np.float32)
        # GELU exact form matching torch default.
        from scipy.special import erf
        h=x@self.state['0.weight'].T+self.state['0.bias'];h=.5*h*(1+erf(h/np.sqrt(2)))
        return softmax(h@self.state['3.weight'].T+self.state['3.bias'],axis=1)


class Hierarchical:
    def __init__(self,c):self.c=c
    def fit(self,x,y,sample_weight):
        binary=(np.asarray(y)!=0).astype(int)
        self.binary=LogisticRegression(C=self.c,max_iter=1600).fit(x,binary,sample_weight=sample_weight)
        keep=binary==1
        self.sub=LogisticRegression(C=self.c,max_iter=1600).fit(x[keep],np.asarray(y)[keep],sample_weight=sample_weight[keep])
        self.classes_=np.arange(4);return self
    def predict_proba(self,x):
        risk=self.binary.predict_proba(x)[:,1];sub=self.sub.predict_proba(x)
        p=np.zeros((len(risk),4));p[:,0]=1-risk
        for i,c in enumerate(self.sub.classes_):p[:,int(c)]=risk*sub[:,i]
        return p


class Neighbor:
    def __init__(self,k):self.k=k
    def fit(self,x,y,sample_weight):
        from sklearn.preprocessing import normalize
        self.x=normalize(x);self.y=np.asarray(y);self.classes_=np.arange(4);return self
    def predict_proba(self,x):
        from sklearn.preprocessing import normalize
        s=normalize(x)@self.x.T
        if sparse.issparse(s):s=s.toarray()
        ids=np.argsort(-s,axis=1,kind='stable')[:,:self.k]
        w=softmax(np.take_along_axis(s,ids,axis=1)*20,axis=1)
        return np.column_stack([(w*(self.y[ids]==c)).sum(1) for c in range(4)])


def fit_estimator(config,x,y,groups,seed=20261005):
    w=weights(y,groups,config.get('class_power',.5),config.get('family_power',0))
    kind=config['kind'];c=config.get('C',4)
    if kind=='lr':model=LogisticRegression(C=c,max_iter=1600,random_state=seed)
    elif kind=='svm':model=LinearSVC(C=c,max_iter=6000,random_state=seed)
    elif kind=='rbf':model=SVC(C=c,kernel='rbf',gamma='scale',probability=False,random_state=seed)
    elif kind=='hierarchical':model=Hierarchical(c)
    elif kind=='knn':model=Neighbor(config.get('k',5))
    elif kind=='mlp':model=MLP(config,seed)
    elif kind=='catboost':
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(iterations=config.get('iterations',600),depth=config.get('depth',5),
            learning_rate=.04,loss_function='MultiClass',random_seed=seed,task_type='GPU',devices='0',
            thread_count=8,verbose=False,allow_writing_files=False,l2_leaf_reg=8,gpu_ram_part=.1)
    else:raise ValueError(kind)
    model.fit(x,np.asarray(y),sample_weight=w)
    return model


def probabilities(model,x):
    if hasattr(model,'predict_proba'):p=model.predict_proba(x)
    else:p=softmax(model.decision_function(x),axis=1)
    out=np.zeros((x.shape[0],4))
    for i,c in enumerate(model.classes_):out[:,int(c)]=p[:,i]
    if not np.isfinite(out).all():raise ValueError('Nonfinite classifier output')
    return np.maximum(out,1e-12)/np.maximum(out,1e-12).sum(1,keepdims=True)


def candidate_configs():
    result=[{'name':'baseline_raw','kind':'lr','mode':'raw','C':4,'class_power':1,'family_power':1}]
    for mode in ('structured','dense','hybrid'):
        for c in (1,8):
            for power in (.5,1):
                result.append({'name':f'lr_{mode}_c{c}_w{power}','kind':'lr','mode':mode,'C':c,'class_power':power})
    for c in (.5,2,8):
        for power in (.5,1):
            result.append({'name':f'svm_struct_c{c}_w{power}','kind':'svm','mode':'structured','C':c,'class_power':power})
    for c in (3,15):
        result.append({'name':f'rbf_dense_c{c}','kind':'rbf','mode':'dense','C':c,'class_power':.5})
    for depth in (4,6):
        for power in (.5,1):
            result.append({'name':f'cat_d{depth}_w{power}','kind':'catboost','mode':'tree','depth':depth,'class_power':power})
    for epochs in (80,160):
        for power in (.5,1):
            result.append({'name':f'mlp_e{epochs}_w{power}','kind':'mlp','mode':'dense','epochs':epochs,'class_power':power})
    for power in (.5,1):
        result.append({'name':f'hierarchy_w{power}','kind':'hierarchical','mode':'hybrid','C':4,'class_power':power})
    for k in (3,7):result.append({'name':f'knn_hybrid_k{k}','kind':'knn','mode':'hybrid','k':k})
    return result
