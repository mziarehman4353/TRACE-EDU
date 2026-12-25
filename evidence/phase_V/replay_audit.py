import hashlib,zipfile,io,json,sys, pathlib, time, numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
import argparse,tempfile
cli=argparse.ArgumentParser(description='Replay frozen OULAD evidence; no model refit.')
cli.add_argument('archive',type=pathlib.Path)
cli.add_argument('--output',type=pathlib.Path,default=pathlib.Path('phase5_replay'))
args=cli.parse_args()
path=args.archive.resolve()
assert hashlib.sha256(path.read_bytes()).hexdigest()=='8d54c8fcde844cc2c5362428cc44d8b4da31c7e0d35f2b96e755698167ba88ff','Unexpected Phase IV archive'
D=args.output.resolve();D.mkdir(exist_ok=True,parents=True)
tmp=tempfile.TemporaryDirectory();P=pathlib.Path(tmp.name)
with zipfile.ZipFile(path) as trusted:
    for name in ['phase3_engine.py','phase3_features.py']:
        (P/name).write_bytes(trusted.read(name))
sys.path.insert(0,str(P));import phase3_engine as E;import phase3_features as F
KEY=F.KEY
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(z):
    rows=[x.split('  ',1) for x in z.read('SHA256SUMS.txt').decode().splitlines() if x.strip()]
    assert len(z.namelist())==len(set(z.namelist()))
    assert {n for _,n in rows}|{'SHA256SUMS.txt'}==set(z.namelist())
    for h,n in rows:assert sha(z.read(n))==h,n
    return len(rows)
z4=zipfile.ZipFile(path);z3=zipfile.ZipFile(io.BytesIO(z4.read('OULAD_Phase_III_da6ca98f487b_REVIEW.zip')))
z2=zipfile.ZipFile(io.BytesIO(z3.read('OULAD_Phase_II_Benchmark_Eligibility_Lock.zip')))
z1=zipfile.ZipFile(io.BytesIO(z2.read('PHASE_I_ORIGINALS/OULAD_Professor_Revision_REVIEW.zip')))
audit={'phase4_sha256':sha(path.read_bytes()),'manifest_matches':{k:verify(z) for k,z in [('IV',z4),('III',z3),('II',z2),('I',z1)]}}
print('MANIFEST',audit,flush=True)
def r(z,n):return pd.read_csv(z.open(n),compression='gzip' if n.endswith('.gz') else None,float_precision='round_trip',low_memory=False)
# Phase I eight metrics plus confusion matrix
a=r(z1,'predictions.csv.gz');m1=r(z1,'metrics_per_split.csv');keys=['benchmark','split','features','method'];errors=[];metric_checks=0
a['benchmark']=a.benchmark.astype(str).str.zfill(2);m1['benchmark']=m1.benchmark.astype(str).str.zfill(2)
for k,q in a.groupby(keys):
    old=m1.set_index(keys).loc[k];y=q.y;pdct=q.prediction;sc=q.score
    met={'accuracy':accuracy_score(y,pdct),'balanced_accuracy':balanced_accuracy_score(y,pdct),'risk_precision':precision_score(y,pdct,zero_division=0),'risk_recall':recall_score(y,pdct,zero_division=0),'risk_f1':f1_score(y,pdct,zero_division=0),'macro_f1':f1_score(y,pdct,average='macro'),'auroc':roc_auc_score(y,sc),'auprc':average_precision_score(y,sc)}
    tn,fp,fn,tp=confusion_matrix(y,pdct,labels=[0,1]).ravel()
    assert (tn,fp,fn,tp)==tuple(old[x] for x in ['tn','fp','fn','tp'])
    for name,v in met.items():errors.append(abs(float(v)-float(old[name])));metric_checks+=1
assert len(m1)==43 and metric_checks==344 and max(errors)<1e-10
audit['phase1']={'conditions':len(m1),'prediction_events':len(a),'metric_values':metric_checks,'max_error':max(errors)}
del a
# Phase III and IV exact saved scores metric replay
def replay(z,pred,metrics,group):
    p=r(z,pred);m=r(z,metrics);mi=m.set_index(group)
    assert not m.duplicated(group).any() and set(map(tuple,m[group].to_numpy()))==set(p.groupby(group).groups)
    assert not p.duplicated(group+KEY).any()
    err=[];nvals=0
    for k,q in p.groupby(group):
        v=E.metrics(q.y,q.raw_score,q.probability,q.prediction,q.alert20);old=mi.loc[k]
        for key,val in v.items():err.append(abs(float(val)-float(old[key])));nvals+=1
    assert max(err)<1e-10
    return p,m,{'conditions':len(m),'prediction_events':len(p),'metric_values':nvals,'max_error':max(err)}
p3,m3,audit['phase3']=replay(z3,'predictions.csv.gz','metrics_per_fold.csv',['tag','fold','model'])
assert len(m3)==135 and set(p3.code_presentation)==set(F.DEV)
del p3
p,m,audit['phase4']=replay(z4,'predictions.csv.gz','metrics.csv',['tag','seed','model'])
assert len(m)==112
reg=r(z4,'condition_registry.csv')
assert len(reg)==112 and reg.status.eq('COMPLETE').all()
assert set(map(tuple,reg[['tag','seed','model']].to_numpy()))==set(map(tuple,m[['tag','seed','model']].to_numpy()))
# Blind seal, score/decision identity; target y blank, retro development labels allowed.
seal=json.loads(z4.read('predictions_seal.json'));assert sha(z4.read('predictions_BLIND.csv.gz'))==seal['sha256']
blind=r(z4,'predictions_BLIND.csv.gz');k=['tag','seed','model']+KEY;fields=k+['raw_score','probability','prediction','alert20','threshold']
assert len(blind)==len(p)==seal['rows']
assert not blind.duplicated(k).any()
assert blind[blind.code_presentation.isin(F.TARGET)].y.isna().all()
assert p[fields].sort_values(k).reset_index(drop=True).equals(blind[fields].sort_values(k).reset_index(drop=True))
audit['blind_seal']={'rows':len(blind),'byte_hash_match':True,'score_and_decision_identity':True,'target_y_blank':True,'limitations':'artifact seal does not prove wall-clock execution ordering independently; notebook code shows intended ordering'}
del blind
target=p[p.code_presentation.isin(F.TARGET)]
assert target.y.eq(target.final_result.isin(['Fail','Withdrawn']).astype(int)).all()
assert target.groupby(KEY).y.nunique().max()==1
# source bounds and train/target exact matches for each condition
chron=r(z4,'chronological_eligibility.csv');bounds=pd.to_datetime(chron.latest_completion_plus_buffer)<=pd.to_datetime(chron.earliest_target_cutoff)
assert (chron.eligible==(bounds & ((chron.target!='2014B')|(chron.code_presentation=='2013B')))).all()
split_results=[];all_target_ids=set(target.id_student)
for (tag,seed),q in p.groupby(['tag','seed']):
    if tag.startswith('retro'):
        mem=r(z4,f'{tag}_{seed}_membership.csv.gz');tr=mem[mem.role=='train'];te=mem[mem.role=='test']
    else:
        tr=r(z4,f'{tag}_train.csv.gz');te=r(z4,f'{tag}_target.csv.gz')
        target_tag=tag.split('_')[-1];w='28' if 'day28' in tag else '56' if 'day56' in tag else 'relative20'
        allowed=chron[(chron.target==target_tag)&(chron.window.astype(str)==w)&chron.eligible]
        assert set(map(tuple,tr[F.MOD].drop_duplicates().to_numpy()))<=set(map(tuple,allowed[F.MOD].to_numpy()))
        assert set(te.code_presentation)=={target_tag}
    assert not set(tr.id_student)&set(te.id_student)
    assert not set(tr.id_student)&all_target_ids
    assert not tr.duplicated(KEY).any() and not te.duplicated(KEY).any()
    actual=set(map(tuple,te[KEY].to_numpy()))
    for mid,g in q.groupby('model'):assert set(map(tuple,g[KEY].to_numpy()))==actual
    split_results.append(dict(tag=tag,seed=int(seed),train_rows=len(tr),test_rows=len(te),train_students=tr.id_student.nunique(),test_students=te.id_student.nunique(),models=q.model.nunique(),overlap=0))
pd.DataFrame(split_results).to_csv(D/'independent_membership_audit.csv',index=False)
a=r(z4,'group_split_audit.csv');assert len(a)==66 and a.inner_overlap.eq(0).all() and a.target_overlap.eq(0).all()
audit['membership']={'outer_conditions':len(split_results),'inner_logged_conditions':len(a),'inner_membership_limit':'inner hashes/zero-overlap logs verified as archived; exact inner assignment cannot be independently checked from Phase IV review alone without labels from raw data'}
print('CORE',audit,flush=True)
# Verify full manifest for members present; cache omitted in review.
full=[x.split('  ',1) for x in z4.read('FULL_LOCAL_SHA256SUMS.txt').decode().splitlines() if x.strip()]
present=[(h,n) for h,n in full if n in z4.namelist()]
for h,n in present:assert sha(z4.read(n))==h,n
audit['full_local_manifest']={'total_entries':len(full),'present_verified':len(present),'not_in_review':len(full)-len(present),'scope':'remaining cache paths not independently read'}
# Replay retrospective deltas and primary observed AP/accuracy/alert deltas, Holm; bootstrap and permutation replay exact source function.
nb=json.loads(z4.read('OULAD_Phase_IV_Locked_Chronological_Confirmation.ipynb'))
src=''.join(nb['cells'][15]['source']);assert src.startswith('def contrast(')
SEED=42;BOOT=1000;PERM=999
exec(src.split("primary_tag='strict20_2014J'")[0])
c=r(z4,'primary_confirmatory_contrasts.csv')
replayed=[]
for row in c.itertuples():
    rec=contrast(row.tag,row.baseline,row.candidate,int(row.seed),True)
    assert rec['status']=='COMPLETE'
    for name in ['ap_delta','accuracy_delta','alert_recall_delta','ap_ci_low','ap_ci_high','accuracy_ci_low','accuracy_ci_high','alert_recall_ci_low','alert_recall_ci_high','p_raw']:
        assert abs(float(rec[name])-float(getattr(row,name)))<1e-10,(row.baseline,name,rec[name],getattr(row,name))
    replayed.append(rec)
    print('PRIMARY contrast replay',row.baseline,flush=True)
pv=np.array([x['p_raw'] for x in replayed]);order=np.argsort(pv);adj=np.empty(len(pv));adj[order]=np.minimum(1,np.maximum.accumulate((len(pv)-np.arange(len(pv)))*pv[order]))
assert np.allclose(adj,c.p_holm,atol=1e-12,rtol=0)
sup=(adj<.05)&(c.ap_ci_low>0)&(c.alert_recall_ci_low>=-.02)
assert np.array_equal(sup,c.ap_superiority)
assert np.array_equal(c.accuracy_ci_low>0,c.accuracy_ci_positive)
pd.DataFrame(replayed).assign(p_holm=adj,ap_superiority=sup).to_csv(D/'primary_contrast_replay.csv',index=False)
rd=r(z4,'retrospective_seed_deltas.csv')
for row in rd.itertuples():
    aa=m[(m.tag==row.tag)&(m.seed==row.seed)&(m.model==row.baseline)].iloc[0];bb=m[(m.tag==row.tag)&(m.seed==row.seed)&(m.model==row.candidate)].iloc[0]
    assert abs(row.accuracy_delta-(bb.accuracy-aa.accuracy))<1e-12
    assert abs(row.ap_delta-(bb.ap-aa.ap))<1e-12
audit['contrasts']={'primary_replayed':len(replayed),'bootstrap_draws_per_comparison':BOOT,'permutation_draws_per_comparison':PERM,'holm_matches':True,'ap_superiority':int(sup.sum()),'accuracy_ci_positive':int(c.accuracy_ci_positive.sum()),'retrospective_deltas_replayed':len(rd)}
audit['raw_data']='recorded 7/7 exact table hashes and exact source ZIP; raw bytes not included in review; no independent raw-feature rebuild or model refit'
audit['status']='PASS_BOUNDED_EVIDENCE_AUDIT'
(D/'independent_audit.json').write_text(json.dumps(audit,indent=2))
print('FINAL',json.dumps(audit,indent=2),flush=True)
