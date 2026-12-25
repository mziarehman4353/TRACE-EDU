"""OULAD cutoff-first, development-only feature construction. No 2014 labels in returned tables."""
import numpy as np, pandas as pd
from pathlib import Path
import zipfile, hashlib, json, csv, io
KEY=['code_module','code_presentation','id_student']
MOD=KEY[:2]
DEV=['2013B','2013J']; TARGET=['2014B','2014J']
STATIC=['code_module','session','gender','region','highest_education','imd_band','age_band','disability',
        'num_of_prev_attempts','studied_credits','date_registration','module_presentation_length']
WEEK_CHANNELS=['clicks','active_days','sites','submissions','late_submissions','due_submissions']
SENSITIVE=['gender','region','imd_band','age_band','disability']
WEEKS=10
TABLES=['studentInfo','studentRegistration','courses','assessments','studentAssessment','studentVle','vle']
def hashfile(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def idhash(ids): return hashlib.sha256('\n'.join(map(str,sorted(set(ids)))).encode()).hexdigest()
class Source:
    def __init__(self,p):
        self.path=Path(p)
        if self.path.is_dir():
            self.members={t:self.path/(t+'.csv') for t in TABLES}
            assert all(x.is_file() for x in self.members.values())
            self.digest=hashlib.sha256(''.join(hashfile(self.members[t]) for t in TABLES).encode()).hexdigest()
        else:
            self.digest=hashfile(self.path)
            with zipfile.ZipFile(self.path) as z:
                self.members={}
                for t in TABLES:
                    matches=[m for m in z.namelist() if Path(m).name==t+'.csv']
                    assert len(matches)==1,(t,matches)
                    self.members[t]=matches[0]
    def read(self,t,**kw):
        # For chunks, maintain ZIP handle until reader is exhausted.
        if self.path.is_dir(): return pd.read_csv(self.members[t],na_values='?',**kw)
        if 'chunksize' in kw:
            def gen():
                with zipfile.ZipFile(self.path) as z, z.open(self.members[t]) as f:
                    yield from pd.read_csv(f,na_values='?',**kw)
            return gen()
        with zipfile.ZipFile(self.path) as z,z.open(self.members[t]) as f:
            return pd.read_csv(f,na_values='?',**kw)
    def dev_info(self):
        # Filter CSV by presentation BEFORE materializing a dataframe containing outcome columns.
        def filter_stream(f):
            rd=csv.reader(f); header=next(rd); idx=header.index('code_presentation')
            rows=[row for row in rd if row[idx] in DEV]
            out=io.StringIO(); writer=csv.writer(out);writer.writerow(header);writer.writerows(rows);out.seek(0)
            return pd.read_csv(out,na_values='?')
        if self.path.is_dir():
            with self.members['studentInfo'].open('r',encoding='utf-8-sig',newline='') as f:return filter_stream(f)
        with zipfile.ZipFile(self.path) as z,z.open(self.members['studentInfo']) as b,io.TextIOWrapper(b,encoding='utf-8-sig',newline='') as f:
            return filter_stream(f)
    def manifest(self):
        if self.path.is_dir(): return [{'table':t,'bytes':self.members[t].stat().st_size,'sha256':hashfile(self.members[t])} for t in TABLES]
        rows=[]
        with zipfile.ZipFile(self.path) as z:
            for t in TABLES:
                h=hashlib.sha256()
                with z.open(self.members[t]) as f:
                    for b in iter(lambda:f.read(2**20),b''): h.update(b)
                rows.append(dict(table=t,bytes=z.getinfo(self.members[t]).file_size,sha256=h.hexdigest()))
        return rows
def combine_dev(source,t,**kw):
    pieces=[]; total=0
    for chunk in source.read(t,chunksize=250000,**kw):
        total+=len(chunk); pieces.append(chunk[chunk.code_presentation.isin(DEV)].copy())
    return pd.concat(pieces,ignore_index=True),total
def load_dev(source):
    # ID and presentation only from 2014. Target label column is never returned by this read.
    identity=source.read('studentInfo',usecols=KEY)
    assert len(identity)==32593 and not identity.duplicated(KEY).any()
    target_ids=set(identity.loc[identity.code_presentation.isin(TARGET),'id_student'])
    dev_ids=set(identity.loc[identity.code_presentation.isin(DEV),'id_student'])-target_ids
    # read one source chunk, retain only dev rows before storing; no target outcome inspect or evaluation
    info=source.dev_info()
    info=info[info.id_student.isin(dev_ids)].copy()
    assert set(info.id_student).isdisjoint(target_ids)
    assert set(info.final_result)=={'Fail','Withdrawn','Pass','Distinction'}
    reg,_=combine_dev(source,'studentRegistration')
    reg=reg[reg.id_student.isin(dev_ids)]
    courses=source.read('courses'); assert len(courses)==22 and not courses.duplicated(MOD).any()
    courses=courses[courses.code_presentation.isin(DEV)]
    assess=source.read('assessments')
    assess=assess[assess.code_presentation.isin(DEV)]
    assert not assess.id_assessment.duplicated().any()
    base=info.merge(reg,on=KEY,how='left',validate='one_to_one').merge(courses,on=MOD,validate='many_to_one')
    base['y']=base.final_result.isin(['Fail','Withdrawn']).astype(int)
    base['session']=base.code_presentation.str[-1]
    rawsub=source.read('studentAssessment')
    sub=rawsub.merge(assess,on='id_assessment',how='inner',validate='many_to_one')
    sub=sub[sub.id_student.isin(dev_ids)].merge(base[KEY],on=KEY,how='inner',validate='many_to_one')
    logs,total=combine_dev(source,'studentVle',dtype={'id_student':'int32','id_site':'int32','date':'int16','sum_click':'int32'})
    assert total==10655280,(total,'Unexpected VLE source size')
    logs=logs[logs.id_student.isin(dev_ids)].merge(base[KEY],on=KEY,how='inner',validate='many_to_one')
    sites=source.read('vle',usecols=MOD+['id_site','activity_type'])
    sites=sites[sites.code_presentation.isin(DEV)]
    assert not sites.duplicated(MOD+['id_site']).any()
    audit={'raw_enrolments':len(identity),'raw_click_rows':total,'target_students_id_only':len(target_ids),
           'target_id_hash':idhash(target_ids),'development_students_after_purge':len(dev_ids),
           'development_id_hash':idhash(dev_ids),'development_enrolments':len(base),
           'purged_development_enrolments':int((identity.code_presentation.isin(DEV)&identity.id_student.isin(target_ids)).sum()),
           'target_label_access':'not retained, consulted, summarized, or evaluated; studentInfo filtered by presentation before dataframe construction',
           'dev_presentations':DEV,'reserved_presentations':TARGET}
    return base,sub,assess,logs,sites,audit

def build_window(base,sub,assess,logs,sites,window):
    b=base.copy()
    b['cutoff']=(b.module_presentation_length*.2).round().astype(int) if window=='relative20' else int(window)
    keep=b.date_registration.notna()&(b.date_registration<=b.cutoff)&(b.date_unregistration.isna()|(b.date_unregistration>b.cutoff))
    t=b.loc[keep,KEY+['y','final_result','date_unregistration','cutoff']+[c for c in STATIC if c!='code_module']].copy()
    t=t.sort_values(KEY).reset_index(drop=True)
    t['uncertain_withdrawal_status']=((t.final_result=='Withdrawn')&t.date_unregistration.isna()).astype(int)
    # uncertain only audit/sensitivity, never predictor.
    cuts=t[KEY+['cutoff']]
    a=sub.merge(cuts,on=KEY,how='inner',validate='many_to_one')
    a=a[(a.assessment_type!='Exam')&(a.is_banked==0)&(a.date_submitted<=a.cutoff)].copy()
    assert (a.date_submitted<=a.cutoff).all()
    a=a.sort_values(KEY+['date_submitted','id_assessment'])
    a['late']=(a.date.notna()&(a.date_submitted>a.date)).astype(int)
    a['unknown_deadline']=a.date.isna().astype(int)
    a['days_late']=(a.date_submitted-a.date).clip(lower=0)
    a['point']=a.score*a.weight/100
    a['due_submission']=a.date.notna()&(a.date<=a.cutoff)
    gg=a.groupby(KEY)
    ag=gg.agg(submitted=('id_assessment','nunique'),late_submissions=('late','sum'),unknown_deadline=('unknown_deadline','sum'),
              late_mean=('days_late','mean'),last_submission=('date_submitted','max'))
    ag['submitted_due']=a[a.due_submission].groupby(KEY).id_assessment.nunique()
    scores=gg.agg(score_count=('score','count'),score_mean=('score','mean'),score_min=('score','min'),
      score_last=('score','last'),weighted_points=('point','sum'))
    coursecuts=t[MOD+['cutoff']].drop_duplicates()
    due=assess[(assess.assessment_type!='Exam')&assess.date.notna()].merge(coursecuts,on=MOD,validate='many_to_one')
    due=due[due.date<=due.cutoff]
    n_due=due.groupby(MOD).id_assessment.nunique().rename('due')
    v=logs.merge(cuts,on=KEY,how='inner',validate='many_to_one')
    v=v[v.date<=v.cutoff].copy()
    assert (v.date<=v.cutoff).all()
    g=v.groupby(KEY)
    click=g.agg(clicks=('sum_click','sum'),active_days=('date','nunique'),sites=('id_site','nunique'),
                first_day=('date','min'),last_day=('date','max'))
    for w in [7,14,28]:
        q=v[v.date>v.cutoff-w].groupby(KEY)
        click[f'clicks_{w}d']=q.sum_click.sum(); click[f'days_{w}d']=q.date.nunique()
    click['prestart_clicks']=v[v.date<0].groupby(KEY).sum_click.sum()
    per=v.groupby(KEY+['id_site'],as_index=False).sum_click.sum()
    typed=per.merge(sites,on=MOD+['id_site'],how='left',validate='many_to_one')
    typed['activity_type']=typed.activity_type.fillna('unknown')
    types=typed.pivot_table(index=KEY,columns='activity_type',values='sum_click',aggfunc='sum',fill_value=0)
    types.columns=['type_'+str(c) for c in types]
    # weekly representation: right-aligned relative to each permitted cutoff; pre-course history before 10 weeks retained in scalar features.
    v['week']=((v.cutoff-v.date)//7).clip(0,WEEKS-1)
    a['week']=((a.cutoff-a.date_submitted)//7).clip(0,WEEKS-1)
    wg=v.groupby(KEY+['week']).agg(clicks=('sum_click','sum'),active_days=('date','nunique'),sites=('id_site','nunique'))
    wa=a.groupby(KEY+['week']).agg(submissions=('id_assessment','nunique'),late_submissions=('late','sum'),due_submissions=('due_submission','sum'))
    weekly=wg.join(wa,how='outer')
    for frame in [click,types,ag,scores]:
        t=t.merge(frame.reset_index(),on=KEY,how='left',validate='one_to_one')
    t=t.merge(n_due.reset_index(),on=MOD,how='left',validate='many_to_one')
    zero=[c for c in t.columns if c.startswith(('clicks','days_','type_')) or c in ['active_days','sites','prestart_clicks','submitted','late_submissions','unknown_deadline','submitted_due','due','score_count','weighted_points']]
    t[zero]=t[zero].fillna(0)
    t['missed']=(t.due-t.submitted_due).clip(lower=0)
    t['submit_ratio']=t.submitted_due/t.due.replace(0,np.nan)
    t['inactive_days']=t.cutoff-t.last_day; t['since_submission']=t.cutoff-t.last_submission
    t['clicks_per_day']=t.clicks/t.active_days.replace(0,np.nan)
    t['grade_proxy_available']=(t.score_count>0).astype(int)
    # right-aligned oldest to newest; aggregate old history into oldest bin, as stated.
    idx=pd.MultiIndex.from_frame(t[KEY])
    seq=np.zeros((len(t),WEEKS,len(WEEK_CHANNELS)),dtype=np.float32)
    for j,c in enumerate(WEEK_CHANNELS):
        wide=weekly[c].unstack('week').reindex(index=idx,columns=list(range(WEEKS))).fillna(0)
        seq[:,:,j]=wide.to_numpy(dtype=np.float32)[:,::-1]
    fstrict=STATIC+list(click.columns)+list(types.columns)+list(ag.columns)+['due','missed','submit_ratio','inactive_days','since_submission','clicks_per_day']
    fproxy=fstrict+list(scores.columns)+['grade_proxy_available']
    assert len(fstrict)==len(set(fstrict)) and len(fproxy)==len(set(fproxy))
    forbidden={'id_student','final_result','date_unregistration','y','uncertain_withdrawal_status','exam_score'}
    assert not forbidden.intersection(fproxy); assert not any('score' in c or 'point' in c or 'grade' in c for c in fstrict)
    assert not t.duplicated(KEY).any() and len(t)==len(seq) and np.isfinite(seq).all()
    flow=dict(window=str(window),before=len(b),kept=len(t),students=t.id_student.nunique(),excluded_missing_registration=int(b.date_registration.isna().sum()),
       excluded_after_registration=int((b.date_registration.notna()&(b.date_registration>b.cutoff)).sum()),
       excluded_known_withdrawal=int((b.date_registration.notna()&(b.date_registration<=b.cutoff)&b.date_unregistration.notna()&(b.date_unregistration<=b.cutoff)).sum()),
       uncertain_withdrawal=int(t.uncertain_withdrawal_status.sum()),positive_rate=float(t.y.mean()),
       cutoff_min=int(t.cutoff.min()),cutoff_max=int(t.cutoff.max()),grade_proxy_available=int(t.grade_proxy_available.sum()))
    return t,seq,fstrict,fproxy,flow

def build_retrospective(base,sub,assess,logs):
    # Phase I 02 feature contract, outcome-derived dropout excluded; 03 retained in Phase I.
    g=logs.groupby(KEY)
    total=g.sum_click.sum().rename('sum_click')
    before=logs[logs.date<0].groupby(KEY).sum_click.sum().rename('Before_Clicks')
    after=logs[logs.date>=0].groupby(KEY).sum_click.sum().rename('After_Clicks')
    t02=base.merge(pd.concat([total,before,after],axis=1).reset_index(),on=KEY,how='left',validate='one_to_one')
    has=t02.sum_click.notna()
    t02.loc[has,['Before_Clicks','After_Clicks']]=t02.loc[has,['Before_Clicks','After_Clicks']].fillna(0)
    t02['date_registration']=t02.date_registration.fillna(0).abs()
    t02['highest_education']=(~t02.highest_education.isin(['A Level or Equivalent','Lower Than A Level','No Formal quals'])).astype(int)
    t02['num_of_prev_attempts']=(t02.num_of_prev_attempts>0).astype(int)
    t02['Starting_Month']=np.where(t02.code_presentation.str.endswith('B'),'February','October')
    t02['Code_Category']=np.where(t02.code_module.isin(['AAA','BBB','GGG']),'Social_Science','STEM')
    f02=['code_module','gender','region','highest_education','imd_band','age_band','disability','num_of_prev_attempts','studied_credits','date_registration','module_presentation_length','sum_click','Before_Clicks','After_Clicks','Starting_Month','Code_Category']
    cw=sub[sub.assessment_type!='Exam'].copy(); cw['passed']=(cw.score>=40).astype(int)
    a=cw.groupby(KEY).passed.sum().rename('n_pass').reset_index()
    n=assess[assess.assessment_type!='Exam'].groupby(MOD).id_assessment.nunique().rename('n_ass').reset_index()
    a=a.merge(n,on=MOD,validate='many_to_one'); a['pass_rate']=a.n_pass/a.n_ass
    ex=sub[sub.assessment_type=='Exam'].groupby(KEY).score.max().rename('exam_score').reset_index()
    site=logs.groupby(KEY+['id_site'])[['date','sum_click']].mean().groupby(level=[0,1,2]).mean().reset_index()
    t04=base[base.final_result!='Withdrawn'].merge(a[a.n_pass>0],on=KEY,validate='one_to_one').merge(ex,on=KEY,validate='one_to_one').merge(site,on=KEY,validate='one_to_one')
    t04=t04[t04.exam_score.notna()&(t04.sum_click<=10)&(t04.num_of_prev_attempts<=4)].copy()
    f04=['num_of_prev_attempts','pass_rate','exam_score','date','sum_click']
    return (t02.sort_values(KEY).reset_index(drop=True),f02),(t04.sort_values(KEY).reset_index(drop=True),f04)
