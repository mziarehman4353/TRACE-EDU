"""Bounded matched development evaluation. No target-label access."""
import numpy as np, pandas as pd, time, json, hashlib, os, warnings
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix
from scipy.special import expit, logit
from phase3_features import KEY, SENSITIVE
SEED=42
INNER=3
JOBS=min(4,os.cpu_count() or 1)
BASE=['B03','B04','B06','B07']
ALL=[f'B{i:02d}' for i in range(16)]+['C01']
NAMES=dict(B00='Prevalence',B01='Logistic regression',B02='Decision tree',B03='Random forest',
 B04='ExtraTrees',B05='Gradient boosting',B06='Hist gradient boosting',B07='LightGBM',B08='XGBoost',
 B09='RBF SVC',B10='SGD hinge',B11='MLP',B12='LSTM',B13='TCN',B14='Uniform mean',B15='Logistic stack',C01='Availability gate')
# Default Phase I stack constituent settings preserved where viable; 2 options only for four promising tabular families.
GRID={
'B00':[{}], 'B01':[{'C':1.},{'C':.1}], 'B02':[{'min_samples_leaf':15,'min_samples_split':10,'max_features':8}],
'B03':[{'n_estimators':300,'min_samples_leaf':2}], 'B04':[{'n_estimators':300,'min_samples_leaf':2,'max_features':.4}],
'B05':[{'n_estimators':100,'learning_rate':.05,'max_depth':3},{'n_estimators':150,'learning_rate':.05,'max_depth':2}],
'B06':[{'max_iter':300,'learning_rate':.04,'l2_regularization':2.0},{'max_iter':150,'learning_rate':.05,'l2_regularization':2.0}],
'B07':[{'n_estimators':600,'learning_rate':.02,'num_leaves':31,'subsample':.8,'subsample_freq':1,'colsample_bytree':.7,'min_child_samples':30},
       {'n_estimators':300,'learning_rate':.04,'num_leaves':15,'subsample':.8,'subsample_freq':1,'colsample_bytree':.7,'min_child_samples':30}],
'B08':[{'n_estimators':200,'max_depth':4,'learning_rate':.05,'subsample':.8,'colsample_bytree':.8}],
'B09':[{'gamma':'auto','C':1.0}], 'B10':[{'max_iter':1000,'tol':1e-3,'loss':'hinge'}],
'B11':[{'hidden':[32,16],'dropout':.2,'epochs':35,'patience':5,'lr':.001}],
'B12':[{'hidden':16,'dropout':.2,'epochs':30,'patience':5,'lr':.001}],
'B13':[{'hidden':16,'dropout':.2,'epochs':30,'patience':5,'lr':.001}]
}
COMPLEXITY={m:i for i,m in enumerate(ALL)}
# Dedicated retrospective protocol with exact source model2 width and dropout, not the four-class predictors.
RETRO_RF={'n_estimators':100,'max_depth':30,'min_samples_split':50}
RETRO_NN={'hidden':[5,3],'dropout':.5,'epochs':2000,'patience':25,'lr':.001,'batch':32}

def clip(p):return np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
def prob(m,X):
    return clip(m.predict_proba(X)[:,1] if hasattr(m,'predict_proba') else expit(m.decision_function(X)))
def groupsplit(y,g,seed,n=INNER):
    y=np.asarray(y); g=np.asarray(g)
    splits=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g))
    for tr,va in splits:
        assert not set(g[tr])&set(g[va]) and len(np.unique(y[tr]))==len(np.unique(y[va]))==2
    return splits
class Preprocessor:
    """One common training-fitted representation for all tabular families. KMeans coordinates preserve Phase I stack branch."""
    def __init__(self,seed): self.seed=seed
    def fit(self,X):
        cat=[c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
        num=[c for c in X if c not in cat]
        trans=[]
        if cat: trans.append(('cat',make_pipeline(SimpleImputer(strategy='constant',fill_value='__MISSING__'),OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)),cat))
        if num: trans.append(('num',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler()),num))
        self.ct=ColumnTransformer(trans,remainder='drop').fit(X)
        self.beh=[c for c in X if c.startswith(('clicks','days_','type_')) or c in ['sum_click','Before_Clicks','After_Clicks','active_days','sites']]
        self.km=None
        if self.beh and len(X)>=8 and 'exam_score' not in X:
            self.km=make_pipeline(StandardScaler(),KMeans(n_clusters=8,n_init=5,random_state=self.seed)).fit(self.beh_array(X))
        return self
    def beh_array(self,X):return np.log1p(X[self.beh].fillna(0).clip(lower=0).to_numpy(dtype=float))
    def transform(self,X):
        A=self.ct.transform(X)
        if self.km is not None: A=np.column_stack([A,self.km.transform(self.beh_array(X))])
        assert np.isfinite(A).all()
        return A.astype(np.float32)
def estimator(mid,params,seed):
    p=dict(params)
    if mid=='B00': return DummyClassifier(strategy='prior')
    if mid=='B01': return LogisticRegression(max_iter=500,random_state=seed,**p)
    if mid=='B02': return DecisionTreeClassifier(random_state=seed,**p)
    if mid=='B03': return RandomForestClassifier(random_state=seed,n_jobs=JOBS,**p)
    if mid=='B04': return ExtraTreesClassifier(random_state=seed,n_jobs=JOBS,**p)
    if mid=='B05': return GradientBoostingClassifier(random_state=seed,**p)
    if mid=='B06': return HistGradientBoostingClassifier(random_state=seed,early_stopping=False,**p)
    if mid=='B07':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed,n_jobs=JOBS,verbosity=-1,**p)
    if mid=='B08':
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed,n_jobs=JOBS,tree_method='hist',eval_metric='logloss',**p)
    if mid=='B09': return SVC(cache_size=512,**p)
    if mid=='B10': return SGDClassifier(random_state=seed,**p)
    raise ValueError(mid)

def neural_predict(mid,params, Xtrain,ytrain,gtrain,Xeval,seqtrain,seqeval,seed):
    # Explicit group-separated stopping set. Refit on full inner training set for selected number of epochs.
    import torch
    from torch import nn
    torch.set_num_threads(JOBS)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.use_deterministic_algorithms(True,warn_only=True)
    def seed_all(s): torch.manual_seed(s); np.random.seed(s)
    ytrain=np.asarray(ytrain,dtype=np.float32)
    train,valid=groupsplit(ytrain,gtrain,seed,3)[0]
    def make_model(d,channels):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                drop=params['dropout']; hidden=params['hidden']
                if mid=='B11':
                    h=hidden; self.net=nn.Sequential(nn.Linear(d,h[0]),nn.ReLU(),nn.Dropout(drop),nn.Linear(h[0],h[1]),nn.ReLU(),nn.Linear(h[1],1))
                elif mid=='B12':
                    self.temporal=nn.LSTM(channels,hidden,batch_first=True)
                    self.head=nn.Sequential(nn.Linear(d+hidden,16),nn.ReLU(),nn.Dropout(drop),nn.Linear(16,1))
                else:
                    self.temporal=nn.Sequential(nn.Conv1d(channels,hidden,3,padding=2),nn.ReLU(),nn.Conv1d(hidden,hidden,3,padding=2),nn.ReLU())
                    self.head=nn.Sequential(nn.Linear(d+hidden,16),nn.ReLU(),nn.Dropout(drop),nn.Linear(16,1))
            def forward(self,x,s):
                if mid=='B11': return self.net(x).squeeze(-1)
                if mid=='B12': h=self.temporal(s)[0][:,-1,:]
                else: h=self.temporal(s.transpose(1,2))[:,:,:s.shape[1]][:,:,-1]
                return self.head(torch.cat([x,h],1)).squeeze(-1)
        return Net()
    # fit common preprocessing on stopping-training subset, not on its validation features
    p=Preprocessor(seed).fit(Xtrain.iloc[train])
    A=p.transform(Xtrain.iloc[train]); V=p.transform(Xtrain.iloc[valid])
    def seq_arr(s,idx=None):
        s=np.asarray(s,dtype=np.float32)
        return np.log1p(s if idx is None else s[idx])
    S=seq_arr(seqtrain,train); T=seq_arr(seqtrain,valid)
    seed_all(seed)
    model=make_model(A.shape[1],S.shape[2]); loss=nn.BCEWithLogitsLoss()
    opt=torch.optim.Adam(model.parameters(),lr=params['lr'])
    batch=params.get('batch',128)
    def tensors(a,s,y=None):
        out=(torch.from_numpy(a),torch.from_numpy(s))
        return out if y is None else out+(torch.from_numpy(y),)
    def epoch(model,opt,a,s,y,rng):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/batch)))):
            x,w,z=tensors(a[idx],s[idx],y[idx]);opt.zero_grad()
            l=loss(model(x,w),z);l.backward();opt.step()
    rng=np.random.default_rng(seed);best=np.inf;best_epoch=1;stale=0
    for e in range(1,params['epochs']+1):
        epoch(model,opt,A,S,ytrain[train],rng);model.eval()
        with torch.no_grad(): val=float(loss(model(*tensors(V,T)),torch.from_numpy(ytrain[valid])).item())
        if np.isfinite(val) and val<best-1e-6: best=val;best_epoch=e;stale=0
        else: stale+=1
        if stale>=params['patience']:break
    if not np.isfinite(best): raise RuntimeError('nonfinite neural validation')
    # identical full inner training pool as tabular baselines, stopping epoch selected independently.
    p=Preprocessor(seed).fit(Xtrain);A=p.transform(Xtrain);B=p.transform(Xeval)
    S=seq_arr(seqtrain); T=seq_arr(seqeval)
    seed_all(seed);model=make_model(A.shape[1],S.shape[2]);opt=torch.optim.Adam(model.parameters(),lr=params['lr'])
    rng=np.random.default_rng(seed)
    for _ in range(best_epoch): epoch(model,opt,A,S,ytrain,rng)
    model.eval()
    with torch.no_grad():out=torch.sigmoid(model(*tensors(B,T))).numpy()
    return clip(out),best_epoch

def canonical_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()
def cache_save(path,oof,test,meta):
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,oof=oof,test=test,meta=np.array(json.dumps(meta,sort_keys=True,default=str)))
    os.replace(temp,path)
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.sha256').write_text(h)
def cache_load(path,ntr,nte):
    if not path.exists() or not path.with_suffix('.sha256').exists():return None
    if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix('.sha256').read_text().strip():return None
    with np.load(path,allow_pickle=False) as z:
        oof=z['oof'];test=z['test'];meta=json.loads(str(z['meta']))
    if len(oof)!=ntr or len(test)!=nte or not np.isfinite(oof).all() or not np.isfinite(test).all():return None
    return oof,test,meta

def inner_predictions(mid,params,X,y,g,Z,Xe,Ze,splits,seed):
    """All inner validation predictions use fit on inner training only; outer predictions are inner-ensemble averages."""
    oof=np.full(len(y),np.nan); test=[]; epochs=[]
    for k,(tr,va) in enumerate(splits):
        joined=pd.concat([X.iloc[va],Xe],ignore_index=True)
        if mid in ['B11','B12','B13']:
            # zero sequences for tabular exact retrospective NN.
            z=np.concatenate([Z[va],Ze],axis=0)
            p,e=neural_predict(mid,params,X.iloc[tr],y[tr],g[tr],joined,Z[tr],z,seed+k)
            epochs.append(e)
        else:
            enc=Preprocessor(seed+k).fit(X.iloc[tr])
            A=enc.transform(X.iloc[tr]); B=enc.transform(joined)
            m=estimator(mid,params,seed+k).fit(A,y[tr]);p=prob(m,B)
        oof[va]=p[:len(va)];test.append(p[len(va):])
    assert np.isfinite(oof).all()
    return clip(oof),clip(np.mean(test,axis=0)),epochs
def fit_calibrator(score,y):
    # no-skills stay prevalence based; fit logistic sigmoid calibration on training OOF predictions.
    score=clip(score)
    if np.std(score)<1e-10:return None,float(np.mean(y))
    m=LogisticRegression(C=100,max_iter=500).fit(logit(score).reshape(-1,1),y)
    if m.coef_[0,0]<0: return None,float(np.mean(y)) # monotonic calibration, avoid reversed ranking
    return m,float(np.mean(y))
def calibrate(m,prior,score):
    return clip(np.full(len(score),prior) if m is None else m.predict_proba(logit(clip(score)).reshape(-1,1))[:,1])
def meta_stack(A,B,y,splits):
    # cross-fitted logistic meta predictions for calibration/threshold; base OOF scores already grouped.
    # Cross-meta predictions are only for training-side calibration; potential dependency on other base folds is disclosed.
    o=np.zeros(len(y))
    for tr,va in splits:
        m=LogisticRegression(max_iter=500).fit(A[tr],y[tr])
        o[va]=m.predict_proba(A[va])[:,1]
    m=LogisticRegression(max_iter=500).fit(A,y)
    return clip(o),clip(m.predict_proba(B)[:,1])
def metrics(y,raw,cal,pred,alert):
    y=np.asarray(y);pred=np.asarray(pred);alert=np.asarray(alert);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),prevalence=float(y.mean()),ap=average_precision_score(y,raw),auroc=roc_auc_score(y,raw),
       accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
       risk_recall=recall_score(y,pred,zero_division=0),risk_precision=precision_score(y,pred,zero_division=0),
       risk_f1=f1_score(y,pred,zero_division=0),brier=brier_score_loss(y,cal),logloss=log_loss(y,cal,labels=[0,1]),
       alert_recall=recall_score(y,alert,zero_division=0),alert_precision=precision_score(y,alert,zero_division=0),
       alert_rate=float(alert.mean()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def decision(y,oof,test,keys,mid):
    m,prior=fit_calibrator(oof,y);a=calibrate(m,prior,oof);b=calibrate(m,prior,test)
    # Select threshold from training OOF only. Accuracy is co-reported per professor; fixed-budget recall is complementary.
    thresholds=np.arange(.20,.801,.01)
    if mid=='B00': threshold=.5
    else: threshold=float(max(thresholds,key=lambda t:(accuracy_score(y,a>=t),-abs(t-.5))))
    pred=(b>=threshold).astype(int)
    # Equal alert budget on each outer fold. Stable tie order by pre-sorted enrollment key.
    alert=np.zeros(len(b),dtype=int); k=int(np.ceil(.2*len(b)))
    order=np.lexsort((np.arange(len(b)), -b));alert[order[:k]]=1
    return b,pred,alert,threshold,dict(coef=None if m is None else float(m.coef_[0,0]),intercept=None if m is None else float(m.intercept_[0]),prior=prior)

class Runner:
    def __init__(self,out,run_key,max_hours=4):
        self.out=Path(out);self.cache=self.out/'cache';self.cache.mkdir(exist_ok=True,parents=True)
        self.run_key=run_key;self.deadline=time.monotonic()+max_hours*3600
        self.predictions=[];self.records=[];self.fitlog=[];self.failures=[];self.innerrecords=[];self.splitrecords=[]
        self.selection=[]
    def status(self,**x):
        self.failures.append(x); self.flush()
    def flush(self):
        for filename,stuff in [('metrics_per_fold.csv',self.records),('fit_log.csv',self.fitlog),('not_run_registry.csv',self.failures),
          ('inner_tuning.csv',self.innerrecords),('candidate_selection.csv',self.selection),('inner_split_audit.csv',self.splitrecords)]:
            if stuff:pd.DataFrame(stuff).to_csv(self.out/filename,index=False)
        if self.predictions:
            pd.concat(self.predictions,ignore_index=True).to_csv(self.out/'predictions.csv.gz',index=False,compression='gzip')
    def model(self,mid,X,y,g,Z,Xe,Ze,splits,tag,fold,seed,grid=None):
        configs=grid or GRID[mid]
        attempts=[]
        for idx,params in enumerate(configs):
            signature=canonical_hash([self.run_key,tag,fold,mid,params,seed,len(X),len(Xe),list(X.columns),
                                      hashlib.sha256(np.asarray(g).tobytes()).hexdigest()])
            path=self.cache/(signature+'.npz')
            start=time.monotonic();state='reused'
            result=cache_load(path,len(y),len(Xe))
            if result is None:
                if time.monotonic()>self.deadline and mid!='B00':
                    self.status(tag=tag,fold=fold,model=mid,config=idx,status='NOT_RUN_BUDGET',reason='wall-clock cap reached before next fit')
                    continue
                try:
                    o,p,ep=inner_predictions(mid,params,X,y,g,Z,Xe,Ze,splits,seed)
                    meta=dict(config=params,epochs=ep,inner_ap=float(average_precision_score(y,o)),seconds=time.monotonic()-start)
                    cache_save(path,o,p,meta);result=o,p,meta;state='fitted'
                except Exception as e:
                    self.status(tag=tag,fold=fold,model=mid,config=idx,status='NOT_RUN_ERROR',reason=f'{type(e).__name__}: {str(e)[:400]}')
                    continue
            o,p,meta=result
            self.fitlog.append(dict(tag=tag,fold=fold,model=mid,config=idx,state=state,fit_seconds=meta['seconds'],wall_seconds=time.monotonic()-start,
                                    epochs=json.dumps(meta['epochs'])))
            self.innerrecords.append(dict(tag=tag,fold=fold,model=mid,config=idx,params=json.dumps(params,sort_keys=True),
                        inner_ap=meta['inner_ap'],inner_logloss=log_loss(y,clip(o),labels=[0,1])))
            attempts.append((o,p,meta,idx))
        if not attempts:return None
        best=max(attempts,key=lambda a:(a[2]['inner_ap'],-log_loss(y,a[0],labels=[0,1]),-a[3]))
        return best[:3]
    def record(self,t,tr,te,tag,fold,mid,result,extra=''):
        o,p,meta=result; y=t.y.to_numpy()
        cal,pred,alert,threshold,calmeta=decision(y[tr],o,p,t.iloc[te][KEY],mid)
        z=t.iloc[te][KEY+['y']].copy()
        for c in ['uncertain_withdrawal_status','grade_proxy_available','gender','age_band','disability','imd_band','region','final_result']:
            if c in t:z[c]=t.iloc[te][c].to_numpy()
        z['tag']=tag;z['fold']=fold;z['model']=mid;z['raw_score']=p;z['probability']=cal;z['prediction']=pred;z['alert20']=alert
        self.predictions.append(z)
        stats=metrics(y[te],p,cal,pred,alert)
        self.records.append(dict(tag=tag,fold=fold,model=mid,model_name=NAMES[mid],features=extra,
             params=json.dumps(meta.get('config',{}),sort_keys=True),threshold=threshold,calibration=json.dumps(calmeta),**stats))
        print(f'{tag} fold={fold} {mid}: AP={stats["ap"]:.4f}, accuracy={stats["accuracy"]:.4f}',flush=True)
        # Per-fit numeric checkpoint is already saved; fold-level flush avoids repeatedly compressing all predictions.
    def run_fold(self,t,seq,features,tr,te,tag,fold,mids=None,overrides=None,strict_results=None,freeze=None,seed=SEED):
        mids=list(mids or ALL);overrides=overrides or {}
        y=t.y.to_numpy();g=t.id_student.to_numpy();assert not set(g[tr])&set(g[te])
        assert len(set(y[tr]))==len(set(y[te]))==2
        splits=groupsplit(y[tr],g[tr],seed+fold)
        for k,(a,b) in enumerate(splits):
            assert not set(g[tr[a]])&set(g[tr[b]])
            self.splitrecords.append(dict(tag=tag,fold=fold,inner=k,train_rows=len(a),validation_rows=len(b),student_overlap=0,
                training_student_hash=canonical_hash(sorted(set(map(int,g[tr[a]])))),validation_student_hash=canonical_hash(sorted(set(map(int,g[tr[b]]))))))
        X=t[features];results={}
        need=set(mids)
        if need.intersection(['B14','B15','C01']):need.update(BASE)
        for mid in sorted(need.intersection(GRID)):
            # Frozen params on sensitivity arms; main arms use only registered grid.
            grid=overrides.get(mid) or ([freeze[mid]] if freeze and mid in freeze else None)
            # In retrospective 02 the source RF and stack's RF constituent must retain their own configurations.
            if tag=='retro02' and mid=='B03':
                source_result=self.model(mid,X.iloc[tr],y[tr],g[tr],seq[tr],X.iloc[te],seq[te],splits,tag,fold,seed+fold,grid)
                if source_result is not None and mid in mids:self.record(t,tr,te,tag,fold,mid,source_result,'matched retrospective features; source RF config')
                grid=[freeze[mid]] if freeze and mid in freeze else None
            result=self.model(mid,X.iloc[tr],y[tr],g[tr],seq[tr],X.iloc[te],seq[te],splits,tag,fold,seed+fold,grid)
            if result is not None:
                results[mid]=result
                if mid in mids and not (tag=='retro02' and mid=='B03'):self.record(t,tr,te,tag,fold,mid,result,'common tabular + weekly sequence' if mid in ['B12','B13'] else 'common tabular')
        if need.intersection(['B14','B15','C01']) and all(b in results for b in BASE):
            A=np.column_stack([results[b][0] for b in BASE]);B=np.column_stack([results[b][1] for b in BASE])
            if 'B14' in mids:
                results['B14']=(A.mean(1),B.mean(1),dict(config={'base':BASE,'rule':'uniform'}))
                self.record(t,tr,te,tag,fold,'B14',results['B14'],'same fold constituent probabilities')
            if need.intersection(['B15','C01']):
                o,p=meta_stack(A,B,y[tr],splits);results['B15']=(o,p,dict(config={'base':BASE,'rule':'group OOF logistic'}))
                if 'B15' in mids:self.record(t,tr,te,tag,fold,'B15',results['B15'],'same fold constituent probabilities')
        elif need.intersection(['B14','B15','C01']):
            for mid in need.intersection(['B14','B15','C01']):self.status(tag=tag,fold=fold,model=mid,status='NOT_RUN_DEPENDENCY',reason='at least one base model unavailable')
        # Candidate uses strict expert for all, score-informed specialist only when proxy available.
        # On strict arm C01 is intentionally identical to B15; no grade path permitted.
        if 'C01' in mids and 'B15' in results:
            if strict_results is None:
                results['C01']=results['B15']
                self.record(t,tr,te,tag,fold,'C01',results['C01'],'strict: identical score-free expert (no novel path)')
            elif 'B15' in strict_results:
                if 'grade_proxy_available' not in t:raise ValueError('grade availability feature missing')
                try:
                    if time.monotonic()>self.deadline: raise RuntimeError('budget exhausted before specialist')
                    avail=t.grade_proxy_available.to_numpy(dtype=bool); ytr=y[tr];Xtr=X.iloc[tr];Xte=X.iloc[te]
                    o,p,_=strict_results['B15']; oo=o.copy();pp=p.copy()
                    # Fit LightGBM specialist only on available score-proxy training subset. Fit preprocessing on same subset.
                    spec_o=[];spec_p=[];spec_ix=[]
                    cfg=results['B07'][2]['config']
                    for k,(a,b) in enumerate(splits):
                        at=a[avail[tr[a]]];bt=b[avail[tr[b]]]
                        if len(at)<30 or len(np.unique(ytr[at]))<2: raise ValueError('insufficient available training subset')
                        enc=Preprocessor(seed+fold+k).fit(Xtr.iloc[at])
                        model=estimator('B07',cfg,seed+fold+k).fit(enc.transform(Xtr.iloc[at]),ytr[at])
                        if len(bt):oo[bt]=prob(model,enc.transform(Xtr.iloc[bt]))
                        spec_p.append(prob(model,enc.transform(Xte)))
                    specialist=np.mean(spec_p,axis=0);pp[avail[te]]=specialist[avail[te]]
                    results['C01']=(clip(oo),clip(pp),dict(config={'fallback':'strict_B15','specialist':'B07','specialist_params':cfg,'gate':'grade_proxy_available'}))
                    self.record(t,tr,te,tag,fold,'C01',results['C01'],'proxy gate: not confirmed grade availability')
                except Exception as e:self.status(tag=tag,fold=fold,model='C01',status='NOT_RUN_ERROR',reason=str(e)[:400])
            else:self.status(tag=tag,fold=fold,model='C01',status='NOT_RUN_DEPENDENCY',reason='strict expert unavailable')
        self.flush()
        return results

def fixed_params(m,tag):
    q=m[(m.tag==tag)&m.model.isin(GRID)]
    out={}
    for mid,g in q.groupby('model'):
        counts=g.params.value_counts()
        choice=sorted(counts[counts==counts.max()].index)[0]
        out[mid]=json.loads(choice)
    return out
def summarize(m):
    measures=['ap','auroc','accuracy','balanced_accuracy','macro_f1','risk_recall','risk_precision','brier','logloss','alert_recall','alert_precision','alert_rate']
    a=m.groupby(['tag','model'])[measures].agg(['mean','std','count'])
    a.columns=['_'.join(c) for c in a.columns]
    return a.reset_index()
def best_complete(summary,tag,models,folds=3):
    q=summary[(summary.tag==tag)&summary.model.isin(models)&(summary.ap_count==folds)].copy()
    if q.empty:return None
    q['complexity']=q.model.map(COMPLEXITY)
    # AP primary, within numerical tie (1e-8) logloss then complexity
    best=q.ap_mean.max();q=q[q.ap_mean>=best-1e-8]
    return q.sort_values(['logloss_mean','complexity']).iloc[0].model
