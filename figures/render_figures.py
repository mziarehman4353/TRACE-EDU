from pathlib import Path
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, roc_curve
import shutil, sys
BASE=Path('/tmp/p5/lock/02_AUDIT'); OUT=Path(__file__).resolve().parent; DATA=OUT/'Source_data'
DATA.mkdir(exist_ok=True)
names=['PHASE_I_metrics_per_split','PHASE_I_paired_accuracy_contrasts','PHASE_I_03_crossed_accuracy','PHASE_I_historical_scores','phase3_summary_metrics','phase3_paired_contrasts','metrics','primary_confirmatory_contrasts','cohort_sensitivity','window_flow_blind','calibration_bins','chronological_eligibility','independent_membership_audit','retrospective_seed_deltas','raw_source_manifest','condition_registry']
for n in names:
 if (BASE/(n+'.csv')).exists(): shutil.copyfile(BASE/(n+'.csv'),DATA/(n+'.csv'))
for n in ['independent_audit','feature_registry']:
 if (BASE/(n+'.json')).exists(): shutil.copyfile(BASE/(n+'.json'),DATA/(n+'.json'))
def read(n):return pd.read_csv(DATA/(n+'.csv'))
m=read('metrics'); m=m[m.seed==42]; main=m[m.tag=='strict20_2014J'].set_index('model'); sec=m[m.tag=='strict20_2014B'].set_index('model')
hist=read('PHASE_I_metrics_per_split'); hist['benchmark']=hist.benchmark.astype(str).str.zfill(2)
pc=read('PHASE_I_paired_accuracy_contrasts'); pc['benchmark']=pc.benchmark.astype(str).str.zfill(2)
dev=read('phase3_summary_metrics'); effect=read('primary_confirmatory_contrasts'); sens=read('cohort_sensitivity'); flow=read('window_flow_blind'); calib=read('calibration_bins')
blue='#236B8E'; teal='#168C83'; ochre='#D59B38'; red='#B34C55'; gray='#82929D'; dark='#233847'; purple='#7968A6'; light='#E8EEF1'
palette=[blue,teal,ochre,red,purple,gray]
cmap=LinearSegmentedColormap.from_list('sea',['#F5F8F8','#B9DADC','#4B9EAA','#19506D'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#73848C','axes.linewidth':.65,'axes.labelcolor':dark,'text.color':dark,'xtick.color':dark,'ytick.color':dark,'legend.fontsize':8,'legend.frameon':False,'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42,'axes.titleweight':'semibold'})
reg=json.load(open(DATA/'feature_registry.json'))['relative20']; features=reg['strict']
# Aggregation from authenticated predictions; no student-level records are exported.
predpath=Path('/tmp/p5/predictions.csv.gz')
if predpath.exists() and not (DATA/'curves.csv').exists():
 p=pd.read_csv(predpath,usecols=['tag','seed','model','y','raw_score','probability','prediction','alert20','cutoff','grade_proxy_available','code_module','id_student','code_presentation'])
 p=p[(p.seed==42)&p.tag.isin(['strict20_2014J','strict20_2014B','score_proxy20_2014J','score_proxy20_2014B'])]
 curves=[]; densities=[]; transitions=[]; cut=[]
 for (t,mid),g in p.groupby(['tag','model']):
  if mid in ['B00','B04','B05','B08','B12','B15']:
   pr,re,_=precision_recall_curve(g.y,g.raw_score); fpr,tpr,_=roc_curve(g.y,g.raw_score)
   for kind,x,y in [('PR',re,pr),('ROC',fpr,tpr)]:
    ix=np.unique(np.linspace(0,len(x)-1,min(len(x),500)).astype(int))
    curves.extend(dict(tag=t,model=mid,curve=kind,x=x[i],y=y[i]) for i in ix)
   if mid=='B08':
    for y,gg in g.groupby('y'):
     cnt,edges=np.histogram(gg.probability,bins=np.linspace(0,1,21));densities.extend(dict(tag=t,y=y,lo=edges[i],hi=edges[i+1],count=v) for i,v in enumerate(cnt))
    if t.startswith('strict'):
     cut.extend(dict(tag=t,code_module=k,cutoff=c,n=n) for (k,c),n in g.groupby(['code_module','cutoff']).size().items())
 for co in ['2014J','2014B']:
  q=p[(p.model=='B08')&(p.tag=='strict20_'+co)]
  r=p[(p.model=='B08')&(p.tag=='score_proxy20_'+co)]
  j=q.merge(r,on=['code_module','code_presentation','id_student','y'],suffixes=('_strict','_proxy'),validate='one_to_one')
  for a,b in [('prediction_strict','prediction_proxy'),('alert20_strict','alert20_proxy')]:
   for (x,y),n in j.groupby([a,b]).size().items():transitions.append(dict(cohort=co,decision=a.split('_')[0],strict=x,proxy=y,n=n))
 for name,rows in [('curves',curves),('probability_histograms',densities),('prediction_transitions',transitions),('cutoff_distribution',cut)]:pd.DataFrame(rows).to_csv(DATA/(name+'.csv'),index=False)
 del p
# subgroup source suppress exact counts below policy; no small-group values exposed
sgp=Path('/tmp/p5/subgroups.csv')
if sgp.exists():
 sg=pd.read_csv(sgp);sg=sg[sg.status=='DESCRIPTIVE'];sg.to_csv(DATA/'subgroups_supported.csv',index=False)
cur=read('curves'); den=read('probability_histograms'); trans=read('prediction_transitions'); cut=read('cutoff_distribution'); sg=read('subgroups_supported'); sg['group']=sg['group'].fillna('Unknown').astype(str)
fig_index=[]
def fig(rows=2,cols=3,wide=12.2,height=7.9):
 f,axs=plt.subplots(rows,cols,figsize=(wide,height),layout='constrained')
 f.set_constrained_layout_pads(w_pad=.11,h_pad=.10,wspace=.12,hspace=.14)
 return f,np.asarray(axs).ravel()
def title(ax,label,name):
 ax.set_title(name,loc='left',pad=10);ax.text(-.08,1.05,label,transform=ax.transAxes,fontsize=13,fontweight='bold',ha='left',va='bottom')
def done(f,name,caption,sources):
 folder=OUT/('Supplementary' if name.startswith('Figure_S') else 'Main');folder.mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:
  f.savefig(folder/(name+'.'+ext),dpi=450 if ext=='png' else 150,bbox_inches='tight',pad_inches=.13)
 plt.close(f);fig_index.append((name,caption,sources));print(name,flush=True)
def grid(ax,axis='y'):ax.grid(axis=axis,color='#DDE5E8',lw=.6);ax.set_axisbelow(True)
def heat(ax,M,rows,cols,fmt='.2f',vmin=None,vmax=None,cmap_=cmap):
 M=np.asarray(M,float); im=ax.imshow(M,aspect='auto',cmap=cmap_,vmin=vmin,vmax=vmax)
 ax.set_xticks(range(len(cols)),cols,rotation=30,ha='right');ax.set_yticks(range(len(rows)),rows)
 for i in range(M.shape[0]):
  for j in range(M.shape[1]):
   if np.isfinite(M[i,j]):ax.text(j,i,format(M[i,j],fmt),ha='center',va='center',fontsize=7,color='white' if im.norm(M[i,j])>.68 else dark)
 return im
def forest(ax,d,lab='baseline',val='ap_delta',lo='ap_ci_low',hi='ap_ci_high',color=None,factor=1,zero=True):
 d=d.reset_index(drop=True);y=np.arange(len(d));v=d[val]*factor
 for i,r in d.iterrows():
  c=color if color else (teal if r.get('ap_superiority',False) else gray)
  ax.errorbar(r[val]*factor,i,xerr=[[max(0,(r[val]-r[lo])*factor)],[max(0,(r[hi]-r[val])*factor)]],fmt='o',color=c,ms=4,capsize=2,lw=1.2)
 ax.set_yticks(y,d[lab]);ax.invert_yaxis()
 if zero:ax.axvline(0,color=dark,lw=.8,ls='--')
 grid(ax,'x')
def scatter_labels(ax,x,y,labels,colors=None):
 for i,k in enumerate(labels):
  ax.scatter(x[i],y[i],color=(colors[i] if colors else gray),s=34 if k not in ['B08','B05','B04'] else 62,edgecolor='white',linewidth=.6,zorder=3)
  if k in ['B08','B05','B00','C01']:
   offset={'B08':(-18,-12),'B05':(6,7),'B00':(4,3),'C01':(5,-10)}[k];ax.annotate(k,(x[i],y[i]),xytext=offset,textcoords='offset points',fontsize=8)
 grid(ax)
def schematic(ax,nodes,edges):
 ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
 for a,b in edges:
  x,y,_,_=nodes[a];u,v,_,_=nodes[b]
  ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=10,lw=1.15,color=gray,shrinkA=24,shrinkB=24))
 for k,(x,y,t,c) in nodes.items():
  ax.add_patch(FancyBboxPatch((x-.115,y-.06),.23,.12,boxstyle='round,pad=.012,rounding_size=.025',fc=c,ec='white',lw=1))
  ax.text(x,y,t,ha='center',va='center',fontsize=7.5,color='white' if c!=light else dark,fontweight='medium')
def curves_panel(ax,t,kind,mids):
 for k,c in zip(mids,[teal,blue,ochre,purple,gray,red]):
  q=cur[(cur.tag==t)&(cur.curve==kind)&(cur.model==k)]
  ax.plot(q.x,q.y,color=c,lw=1.5,label=k)
 if kind=='PR':ax.axhline(float(main.prevalence.iloc[0] if t.endswith('2014J') else sec.prevalence.iloc[0]),ls='--',lw=.8,color=gray);ax.set(xlabel='Recall',ylabel='Precision')
 else:ax.plot([0,1],[0,1],ls='--',lw=.8,color=gray);ax.set(xlabel='False positive rate',ylabel='True positive rate')
 ax.set(xlim=(0,1),ylim=(0,1.02));ax.legend(ncol=2,loc='lower left' if kind=='PR' else 'lower right');grid(ax)
def rank(ax):
 r1=main.ap.rank(ascending=False,method='min');r2=sec.ap.rank(ascending=False,method='min')
 for k in r1.index:
  c=teal if k=='B08' else blue if k=='B04' else ochre if k=='B05' else '#CED7DB'
  ax.plot([0,1],[r1[k],r2[k]],'-o',color=c,lw=2.2 if k in ['B08','B04','B05'] else .9,ms=4)
  ax.text(-.04,r1[k],k,ha='right',va='center',fontsize=7,color=dark);ax.text(1.04,r2[k],k,ha='left',va='center',fontsize=7,color=dark)
 ax.set_xlim(-.22,1.22);ax.set_ylim(16.6,.4);ax.set_xticks([0,1],['2014J','2014B']);ax.set_ylabel('AP rank');ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0)
def fixed(ax,metric='ap'):
 q=sens[(sens.model=='B08')&sens.condition.str.startswith('fixed')]
 for co,c in [('2014J',teal),('2014B',blue)]:
  tags=['strict_day28_'+co,'strict20_'+co,'strict_day56_'+co];g=q.set_index('tag').reindex(tags)
  ax.plot(range(3),g[metric],'-o',c=c,label=co,lw=2)
 ax.set_xticks(range(3),['Day 28','20%','Day 56']);ax.set_ylabel({'ap':'Average precision','accuracy':'Accuracy','alert_recall':'Alert recall'}[metric]);grid(ax);ax.legend()
def cal(ax,co,mids=['B08','B05','B04','B15']):
 ax.plot([0,1],[0,1],'--',c=gray,lw=.8)
 for k,c in zip(mids,[teal,ochre,blue,purple]):
  q=calib[(calib.tag=='strict20_'+co)&(calib.model==k)].sort_values('bin')
  ax.plot(q.mean_probability,q.observed_risk,'-o',ms=2.8,lw=1.2,color=c,label=k)
 ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted risk',ylabel='Observed risk');ax.legend(ncol=2);grid(ax)
def paired(ax,co,metric):
 q=m[m.tag.isin(['strict20_'+co,'score_proxy20_'+co])].pivot(index='model',columns='tag',values=metric)
 for k,r in q.iterrows():
  c=teal if k=='B08' else gray;ax.plot([0,1],r[['strict20_'+co,'score_proxy20_'+co]],'-o',color=c,lw=2 if k=='B08' else .75,ms=4 if k=='B08' else 2,alpha=1 if k=='B08' else .7)
 ax.set_xticks([0,1],['Strict','Score proxy']);ax.set_ylabel(metric.replace('_',' ').title());grid(ax)
# Figure 1: study architecture + evidence condition counts
f,a=fig(2,2,11.6,7.1)
title(a[0],'a','Benchmark validity'); schematic(a[0],{'a':(.16,.75,'01 · ID overlap',red),'b':(.50,.75,'02 · target leak',red),'c':(.84,.75,'03 · features',ochre),'d':(.50,.35,'04 · validation',ochre),'e':(.50,.13,'Matched tasks',teal)},[('a','e'),('b','e'),('c','e'),('d','e')])
title(a[1],'b','Temporal admissibility'); ax=a[1];ax.set_xlim(-12,100);ax.set_ylim(0,4);ax.axis('off')
for i,(name,col) in enumerate([('VLE activity',blue),('Submissions',teal),('Grade availability',ochre)]):
 y=3-i;ax.hlines(y,0,92,color=light,lw=7);ax.hlines(y,0,45,color=col,lw=7,alpha=.85);ax.text(-2,y,name,ha='right',va='center',fontsize=8)
ax.axvline(45,ls='--',c=dark);ax.text(45,3.6,'20% cutoff',ha='center');ax.text(73,.3,'Future excluded',ha='center',c=red);ax.text(22,.3,'Observed events',ha='center');ax.text(23,1,'release unknown',ha='center',va='center',fontsize=7,c='white')
title(a[2],'c','Student-disjoint chronology');schematic(a[2],{'a':(.17,.75,'2013B',blue),'b':(.50,.75,'2013J',blue),'c':(.32,.43,'Grouped CV',teal),'d':(.32,.14,'Frozen B08',teal),'e':(.83,.60,'2014B',purple),'f':(.83,.22,'2014J',ochre)},[('a','c'),('b','c'),('c','d'),('d','e'),('d','f')])
title(a[3],'d','Decision and verification');schematic(a[3],{'a':(.18,.8,'AP > 0',blue),'b':(.5,.8,'Holm p < .05',blue),'c':(.82,.8,'Recall margin',blue),'d':(.5,.48,'10 of 15',teal),'e':(.5,.16,'Metric replay',dark)},[('a','d'),('b','d'),('c','d'),('d','e')])
done(f,'Figure_01_TRACE_EDU_framework','a, benchmark validity threats; b, temporal feature restrictions (schematic); c, student-disjoint chronological design; d, confirmatory decision and replay.','Locked protocol; primary_confirmatory_contrasts; independent_audit')
# Figure 2 population
f,a=fig()
title(a[0],'a','Raw relational data footprint');r=read('raw_source_manifest').sort_values('bytes');a[0].barh(r.table,r.bytes,color=[gray]*6+[blue]);a[0].set_xscale('log');a[0].set_xlabel('File size (bytes; log scale)');grid(a[0],'x')
title(a[1],'b','Development eligibility');q=flow[flow.population=='development'];x=np.arange(3);a[1].bar(x,q.kept,color=teal,label='Eligible');a[1].bar(x,q.before-q.kept,bottom=q.kept,color=light,label='Excluded');a[1].set_xticks(x,['20%','28 d','56 d']);a[1].set_ylabel('Enrolments');a[1].legend();grid(a[1])
title(a[2],'c','Target eligibility');q=flow[flow.population=='target_blind'];a[2].bar(x,q.kept,color=blue,label='Eligible');a[2].bar(x,q.before-q.kept,bottom=q.kept,color=light,label='Excluded');a[2].set_xticks(x,['20%','28 d','56 d']);a[2].set_ylabel('Enrolments');grid(a[2])
title(a[3],'d','Module-specific cutoff'); 
for i,(co,c) in enumerate([('2014J',teal),('2014B',blue)]):
 q=cut[cut.tag=='strict20_'+co].groupby('cutoff',as_index=False).n.sum(); a[3].scatter(q.cutoff,[i]*len(q),s=q.n/15,c=c,alpha=.45,label=co,edgecolors=dark,linewidth=.3)
a[3].set_yticks([0,1],['2014J','2014B']);a[3].set_xlabel('Cutoff (days)');a[3].set_ylim(-.75,1.75);grid(a[3],'x')
title(a[4],'e','Outcome composition');n=[8912,6286];pos=[3456,2929];a[4].bar([0,1],pos,color=red,label='Noncompletion');a[4].bar([0,1],np.array(n)-pos,bottom=pos,color=teal,label='Completion');a[4].set_xticks([0,1],['2014J','2014B']);a[4].set_ylabel('Enrolments');a[4].legend();grid(a[4])
title(a[5],'f','Historical training availability');q=read('chronological_eligibility');q=q[q.window=='relative20'].pivot_table(index=['code_presentation','code_module'],columns='target',values='eligible',aggfunc='max').fillna(False);heat(a[5],q.astype(int),[f'{p} {k}' for p,k in q.index],list(q.columns),'.0f',0,1)
done(f,'Figure_02_population_temporal_eligibility','a, raw source sizes; b–c, eligibility counts; d, module cutoff bubble sizes proportional to enrolments; e, outcome composition; f, source presentation eligibility (1 eligible).','raw_source_manifest; window_flow_blind; cutoff_distribution; chronological_eligibility; metrics')
# Figure 3 corrections
f,a=fig(2,2,11.6,7.7)
title(a[0],'a','Reference results vs corrected scores');histor=[99.4282,90,77.5426,94.9495];h01=hist[(hist.benchmark=='01_corrected')&(hist.method=='ExtraTrees01')];corr=[np.average(h01.accuracy,weights=h01.n)*100, hist[(hist.benchmark=='02')&(hist.features=='corrected_common')&(hist.method=='RF02')].accuracy.iloc[0]*100, hist[(hist.benchmark=='03')&(hist.features=='Kaggle_reduced')&(hist.method=='SVC03')].accuracy.iloc[0]*100,hist[(hist.benchmark=='04')&(hist.method=='Neural04')].accuracy.mean()*100];xx=np.arange(4)
for i in xx:a[0].plot([histor[i],corr[i]],[i,i],color=gray,lw=2);a[0].scatter(histor[i],i,c=red,s=50);a[0].scatter(corr[i],i,c=teal,s=50)
a[0].set_yticks(xx,['01 Extra Trees','02 Random Forest','03 SVC','04 Neural']);a[0].set_xlabel('Accuracy (%)');a[0].invert_yaxis();a[0].legend(handles=[Line2D([0],[0],marker='o',c=red,ls='',label='Historical'),Line2D([0],[0],marker='o',c=teal,ls='',label='Corrected')]);grid(a[0],'x')
title(a[1],'b','Repeated student dependence');q=hist[hist.benchmark.str.startswith('01_diagnostic')]; 
for i,(tag,g) in enumerate(q.groupby('benchmark')):a[1].scatter(np.repeat(i,len(g))+np.linspace(-.06,.06,len(g)),g.accuracy*100,c=[teal,red][i],s=36);a[1].hlines(g.accuracy.mean()*100,i-.13,i+.13,color=dark,lw=2)
a[1].set_xticks([0,1],['Grouped rows','Mixed rows']);a[1].set_ylabel('Accuracy (%)');grid(a[1])
title(a[2],'c','Matched accuracy differences');q=pc[pc.benchmark.isin(['01_corrected','02'])].copy();q['label']=['01 Stack – ET','02 Stack – RF','02 clean – leaked'];forest(a[2],q,'label','delta_pp','ci_low_pp','ci_high_pp',teal);a[2].set_xlabel('Accuracy difference (pp)')
title(a[3],'d','Outcome-derived predictor');q=hist[hist.benchmark=='02']; labels=['Leakage RF','Corrected RF','Matched stack'];a[3].barh(labels,q.accuracy*100,color=[red,teal,blue]);a[3].set_xlim(0,100);a[3].set_xlabel('Accuracy (%)');grid(a[3],'x')
done(f,'Figure_03_historical_benchmark_correction','a, historical and corrected reference accuracies (different reconstruction conditions); b, fold-level repeated-student diagnostic; c, paired accuracy differences and 95% intervals; d, outcome-derived feature ablation.','PHASE_I_metrics_per_split; PHASE_I_historical_scores; PHASE_I_paired_accuracy_contrasts')
# Figure 4 attribution
f,a=fig(2,2,11.6,7.9);q=read('PHASE_I_03_crossed_accuracy');labels=q.method.str.replace('03','').tolist()
title(a[0],'a','Crossed feature × model performance');heat(a[0],q.iloc[:,1:3]*100,labels,['Reduced','Enriched'],'.1f',77,96)
title(a[1],'b','Feature-associated effects');d=pc[(pc.benchmark=='03')&(pc.baseline==pc.candidate)].copy();d['method']=d.baseline.str.replace('03','');forest(a[1],d,'method','delta_pp','ci_low_pp','ci_high_pp',teal);a[1].set_xlabel('Accuracy gain (pp)')
title(a[2],'c','Architecture-controlled differences');d=pc[(pc.benchmark=='03')&(pc.baseline!=pc.candidate)].copy()
for i,(lab,g) in enumerate(d.groupby('candidate_features')):
 y=np.arange(len(g))+(i-.5)*.19; g=g.sort_values('baseline');a[2].errorbar(g.delta_pp,y,xerr=[g.delta_pp-g.ci_low_pp,g.ci_high_pp-g.delta_pp],fmt='o',c=[blue,ochre][i],capsize=2,label=lab.replace('Kaggle_','').replace('Our_',''))
a[2].set_yticks(range(4),sorted(d.baseline.unique()));a[2].axvline(0,c=gray,ls='--');a[2].set_xlabel('Stack – baseline (pp)');a[2].legend();grid(a[2],'x')
title(a[3],'d','Development feature sensitivity');d=dev[dev.tag.isin(['strict20','score_proxy20'])].pivot(index='model',columns='tag',values='ap_mean');scatter_labels(a[3],d.strict20.values,d.score_proxy20.values,d.index.tolist(),[teal if k=='B08' else red if k=='C01' else gray for k in d.index]);a[3].plot([.4,.85],[.4,.85],ls='--',c=gray,lw=.8);a[3].set(xlabel='Strict mean AP',ylabel='Score-proxy mean AP')
done(f,'Figure_04_feature_architecture_attribution','a, crossed feature–model accuracy matrix; b, paired informational effects; c, matched stacking contrasts; d, development AP under strict and score-proxy features.','PHASE_I_03_crossed_accuracy; PHASE_I_paired_accuracy_contrasts; phase3_summary_metrics')
# Figure 5 chronological ranking infer
f,a=fig(2,2,12.3,9.1)
title(a[0],'a','Primary discrimination and accuracy');scatter_labels(a[0],main.ap.values,main.accuracy.values*100,main.index.tolist(),[teal if k=='B08' else ochre if k=='B05' else gray for k in main.index]);a[0].set(xlabel='Average precision',ylabel='Accuracy (%)')
title(a[1],'b','Paired primary AP contrasts');d=effect.sort_values('ap_delta',ascending=False);forest(a[1],d);a[1].set_xlabel('B08 – comparator AP')
title(a[2],'c','Chronological rank transportability');rank(a[2])
title(a[3],'d','Relative AP and recall differences');d=effect
for _,r in d.iterrows():a[3].scatter(r.ap_delta,r.alert_recall_delta,c=teal if r.ap_superiority else gray,s=38);a[3].annotate(r.baseline,(r.ap_delta,r.alert_recall_delta),xytext=(3,2),textcoords='offset points',fontsize=7 if r.baseline in ['B00','B05','B02','B09','B15'] else 0)
a[3].axvline(0,ls='--',c=gray);a[3].axhline(-.02,ls=':',c=red);a[3].set(xlabel='AP difference',ylabel='Alert-recall difference');grid(a[3])
done(f,'Figure_05_chronological_comparative_evidence','a, primary AP versus accuracy; b, paired cluster bootstrap AP contrasts (teal meets joint superiority criterion); c, relative AP ranks; d, point-estimate discrimination and recall differences.','metrics; primary_confirmatory_contrasts')
# Figure 6 calibration alert subgroup
f,a=fig()
title(a[0],'a','Primary precision–recall');curves_panel(a[0],'strict20_2014J','PR',['B08','B05','B04','B15'])
title(a[1],'b','Primary reliability');cal(a[1],'2014J')
title(a[2],'c','Secondary reliability');cal(a[2],'2014B')
title(a[3],'d','Alert concentration'); 
for co,d,c in [('2014J',main,teal),('2014B',sec,blue)]:
 a[3].scatter(d.alert_recall,d.alert_precision,label=co,c=c,alpha=.7,s=30);a[3].scatter(d.loc['B08','alert_recall'],d.loc['B08','alert_precision'],s=100,facecolor='none',edgecolor=c,lw=1.8)
a[3].set(xlabel='Alert recall',ylabel='Alert precision');a[3].legend();grid(a[3])
title(a[4],'e','Conventional vs budget recall');g=pd.DataFrame([main.loc['B08'],sec.loc['B08']],index=['2014J','2014B']);xx=np.arange(2);a[4].bar(xx-.17,g.risk_recall,width=.34,color=gray,label='Threshold');a[4].bar(xx+.17,g.alert_recall,width=.34,color=teal,label='Top 20%');a[4].set_xticks(xx,g.index);a[4].set_ylim(0,1);a[4].set_ylabel('Recall');a[4].legend();grid(a[4])
title(a[5],'f','Socioeconomic subgroup recall');q=sg[(sg.model=='B08')&(sg.attribute=='imd_band')]
for co,c,off in [('2014J',teal,-.1),('2014B',blue,.1)]:
 g=q[q.tag=='strict20_'+co].sort_values('group'); y=np.arange(len(g))+off;a[5].errorbar(g.alert_recall,y,xerr=[g.alert_recall-g.ci_low,g.ci_high-g.alert_recall],fmt='o',c=c,ms=3,capsize=2,label=co)
a[5].set_yticks(range(len(g)),g.group);a[5].set_xlabel('Alert recall');a[5].legend();grid(a[5],'x')
done(f,'Figure_06_calibration_intervention_heterogeneity','a, primary precision–recall; b–c, calibration; d, alert recall and precision (B08 rings); e, conventional versus fixed-budget recall; f, supported IMD subgroup intervals.','curves; calibration_bins; metrics; subgroups_supported')
# Figure 7 robustness
f,a=fig()
title(a[0],'a','Fixed cohort AP');fixed(a[0])
title(a[1],'b','Fixed cohort accuracy');fixed(a[1],'accuracy')
title(a[2],'c','Fixed cohort intervention recall');fixed(a[2],'alert_recall')
title(a[3],'d','Score availability: primary');paired(a[3],'2014J','ap')
title(a[4],'e','Score availability: secondary');paired(a[4],'2014B','ap')
title(a[5],'f','Sensitivity of B08');cols=['ap','accuracy','alert_recall'];z=[]
for co in ['2014J','2014B']:
 base=m[(m.tag=='strict20_'+co)&(m.model=='B08')].iloc[0]
 for tag in ['score_proxy20_','strict20_no_sensitive_']:
  r=m[(m.tag==tag+co)&(m.model=='B08')].iloc[0];z.append((r[cols]-base[cols]).astype(float).values*100)
heat(a[5],z,['J proxy','J no demo.','B proxy','B no demo.'],['ΔAP ×100','ΔAcc (pp)','ΔRecall (pp)'],'.1f',-8,8,'RdBu')
done(f,'Figure_07_temporal_robustness','a–c, fixed-cohort horizon performance; d–e, strict versus score proxy AP for all models; f, selected-model changes from strict baseline.','cohort_sensitivity; metrics')
# S1 population and feature taxonomy
f,a=fig()
title(a[0],'a','Relational join architecture');schematic(a[0],{'a':(.16,.8,'Student info',blue),'b':(.5,.8,'Registration',blue),'c':(.84,.8,'Courses',blue),'d':(.5,.49,'Enrolment key',teal),'e':(.18,.16,'VLE + sites',purple),'f':(.82,.16,'Assessments',ochre)},[('a','d'),('b','d'),('c','d'),('e','d'),('f','d')])
title(a[1],'b','Feature registry'); counts=[12,12,18,6,3,2,1,6];labs=['Static','Engagement','Activity types','Submission','Obligations','Recency','Intensity','Score proxy'];a[1].barh(labs,counts,color=[blue,blue,teal,teal,teal,teal,teal,ochre]);a[1].set_xlabel('Registered columns');grid(a[1],'x')
title(a[2],'c','Eligibility losses');q=flow.copy();x=np.arange(6);bot=np.zeros(6)
for col,c,lab in [('excluded_missing_registration',gray,'Missing registration'),('excluded_after_registration',ochre,'Late registration'),('excluded_known_withdrawal',red,'Known withdrawal')]:
 a[2].bar(x,q[col],bottom=bot,color=c,label=lab);bot+=q[col].values
a[2].set_xticks(x,['D20','T20','D28','T28','D56','T56']);a[2].set_ylabel('Excluded enrolments');a[2].legend(fontsize=7,loc='upper left',bbox_to_anchor=(0,1.0),frameon=True,facecolor='white');grid(a[2])
title(a[3],'d','Exact outer membership audit');q=read('independent_membership_audit');a[3].scatter(q.train_students,q.test_students,s=25+q.models*3,c=teal,alpha=.6);a[3].set(xlabel='Train students',ylabel='Test students');a[3].text(.04,.95,'22 conditions · zero shared IDs',transform=a[3].transAxes,va='top',fontsize=8);grid(a[3])
title(a[4],'e','Cutoff enrolment distribution');q=cut.groupby(['tag','cutoff']).n.sum().unstack(0,fill_value=0);q.columns=[c.replace('strict20_','') for c in q.columns];q.plot.bar(ax=a[4],color=[blue,teal],width=.8);a[4].set(xlabel='Course day',ylabel='Enrolments');a[4].tick_params(axis='x',rotation=0);a[4].legend();grid(a[4])
title(a[5],'f','Recorded score-proxy availability');q=flow.copy();q['fraction']=q.grade_proxy_available/q.kept
for pop,c in [('development',teal),('target_blind',blue)]:
 v=q[q.population==pop].set_index('window').reindex(['28','relative20','56']);a[5].plot(range(3),v.fraction,'-o',c=c,label=pop.replace('_blind',''))
a[5].set_xticks(range(3),['28 d','20%','56 d']);a[5].set_ylabel('Fraction with recorded score');a[5].set_ylim(0,1);a[5].legend();grid(a[5])
done(f,'Figure_S01_relational_and_eligibility','a, schematic join architecture; b, registered feature counts (18 activity categories; 54 strict + 6 proxy); c, eligibility losses; d, train/test memberships; e, cutoff distribution; f, score-proxy availability.','feature_registry; window_flow_blind; independent_membership_audit; cutoff_distribution')
# S2 reconstruction details
f,a=fig()
title(a[0],'a','Benchmark 01 paired folds');q=hist[hist.benchmark=='01_corrected'].pivot(index='split',columns='method',values='accuracy')
for i,r in q.iterrows():a[0].plot([0,1],r[['ExtraTrees01','Stack']]*100,'-o',color=blue,alpha=.7)
a[0].set_xticks([0,1],['Extra Trees','Stack']);a[0].set_ylabel('Accuracy (%)');grid(a[0])
title(a[1],'b','Benchmark 02 class errors');q=hist[hist.benchmark=='02'];heat(a[1],q[['tn','fp','fn','tp']],['Leaked RF','Clean RF','Stack'],['TN','FP','FN','TP'],'.0f')
title(a[2],'c','Benchmark 03 feature response');q=read('PHASE_I_03_crossed_accuracy')
for i,r in q.iterrows():a[2].plot([0,1],r.iloc[1:3].astype(float)*100,'-o',c=palette[i],label=r.method)
a[2].set_xticks([0,1],['Reduced','Enriched']);a[2].set_ylabel('Accuracy (%)');a[2].legend(ncol=2);grid(a[2])
title(a[3],'d','Benchmark 03 matched effects');q=pc[(pc.benchmark=='03')&(pc.baseline==pc.candidate)].copy();forest(a[3],q,'baseline','delta_pp','ci_low_pp','ci_high_pp',teal);a[3].set_xlabel('Feature gain (pp)')
title(a[4],'e','Benchmark 04 seed contrasts');q=pc[pc.benchmark=='04'];forest(a[4],q,'split','delta_pp','ci_low_pp','ci_high_pp',blue);a[4].set_xlabel('Stack – neural (pp)')
title(a[5],'f','Benchmark 04 retrospective seed effects');q=read('retrospective_seed_deltas');q=q[q.tag=='retro04']
for k,c in [('B08',teal),('B15',purple)]:
 g=q[q.candidate==k];a[5].plot(range(len(g)),g.accuracy_delta*100,'-o',c=c,label=k)
a[5].axhline(0,c=gray,ls='--');a[5].set_xticks(range(5),g.seed);a[5].set(xlabel='Seed',ylabel='Accuracy difference (pp)');a[5].legend();grid(a[5])
done(f,'Figure_S02_benchmark_reconstruction_details','a, matched Benchmark 01 fold trajectories; b, Benchmark 02 confusion matrices; c–d, Benchmark 03 feature effects; e, Benchmark 04 seed-level paired intervals; f, Phase IV retrospective seed contrasts.','PHASE_I_metrics_per_split; PHASE_I_paired_accuracy_contrasts; PHASE_I_03_crossed_accuracy; retrospective_seed_deltas')
# S3 broader sensitivity and probability
f,a=fig()
title(a[0],'a','Model rank shifts');rank(a[0])
title(a[1],'b','Horizon and cohort effects');q=sens[(sens.model=='B08')&sens.condition.str.startswith('fixed')]
for co,c in [('2014J',teal),('2014B',blue)]:
 tags=['strict_day28_'+co,'strict20_'+co,'strict_day56_'+co];a[1].plot(range(3),m[m.model=='B08'].set_index('tag').reindex(tags).ap,'--o',c=c,alpha=.45);a[1].plot(range(3),q.set_index('tag').reindex(tags).ap,'-o',c=c,label=co)
a[1].set_xticks(range(3),['Day 28','20%','Day 56']);a[1].set_ylabel('AP');a[1].legend(title='Solid: fixed cohort',fontsize=7);grid(a[1])
title(a[2],'c','Strict → proxy classification');q=trans[trans.decision=='prediction'];mat=[]
for co in ['2014J','2014B']:
 d=q[q.cohort==co].set_index(['strict','proxy']).n;mat.append([d.get((i,j),0) for i,j in [(0,0),(0,1),(1,0),(1,1)]])
heat(a[2],mat,['2014J','2014B'],['0→0','0→1','1→0','1→1'],'.0f')
title(a[3],'d','Predicted risk distributions');q=den[den.tag=='strict20_2014J']
for y,c in [(0,blue),(1,red)]:
 r=q[q.y==y];a[3].stairs(r['count']/r['count'].sum(),np.r_[r.lo.values,r.hi.iloc[-1]],color=c,lw=1.7,label=['Completion','Noncompletion'][y],fill=True,alpha=.35)
a[3].set(xlabel='Calibrated probability',ylabel='Within-class fraction');a[3].legend();grid(a[3])
title(a[4],'e','Discrimination–calibration trade-off'); 
for co,d,c in [('2014J',main,teal),('2014B',sec,blue)]:a[4].scatter(d.brier,d.ap,s=20+d.alert_recall*130,color=c,alpha=.7,label=co);a[4].scatter(d.loc['B08','brier'],d.loc['B08','ap'],s=105,facecolor='none',edgecolor=c,lw=1.8)
a[4].set(xlabel='Brier score',ylabel='AP');a[4].legend();grid(a[4])
title(a[5],'f','Unknown withdrawal-date exclusion');q=sens[(sens.model=='B08')&sens.condition.str.startswith('exclude')&sens.tag.isin(['strict20_2014J','strict20_2014B'])];v=[]
for co in ['2014J','2014B']:
 b=m[(m.model=='B08')&(m.tag=='strict20_'+co)].iloc[0];r=q[q.tag=='strict20_'+co].iloc[0];v.append([(r[k]-b[k])*100 for k in ['ap','accuracy','alert_recall']])
heat(a[5],v,['2014J','2014B'],['AP ×100','Accuracy pp','Recall pp'],'.2f',-2,2,'RdBu')
done(f,'Figure_S03_sensitivity_and_calibration','a, ranking; b, changing (dashed) and fixed (solid) cohort horizons; c, classification transitions; d, risk distributions by outcome; e, AP/Brier with point area reflecting alert recall; f, unknown-date withdrawal sensitivity.','metrics; cohort_sensitivity; prediction_transitions; probability_histograms')
# S4 subgroup analyses
f,a=fig(2,3,13.3,9.4);q=sg[sg.model=='B08'].copy()
def subgroup_forest(ax,attr):
 d=q[q.attribute==attr];groups=sorted(d.group.unique());yy={k:i for i,k in enumerate(groups)}
 for co,c,off in [('2014J',teal,-.13),('2014B',blue,.13)]:
  g=d[d.tag=='strict20_'+co];ax.errorbar(g.alert_recall,[yy[x]+off for x in g.group],xerr=[g.alert_recall-g.ci_low,g.ci_high-g.alert_recall],fmt='o',c=c,ms=3.3,capsize=1.8,label=co)
 ax.set_yticks(range(len(groups)),groups,fontsize=7);ax.set_xlabel('Alert recall');ax.legend();grid(ax,'x')
title(a[0],'a','Socioeconomic support and recall');subgroup_forest(a[0],'imd_band')
title(a[1],'b','Geographical subgroup intervals');subgroup_forest(a[1],'region')
title(a[2],'c','Demographic subgroup intervals');d=q[q.attribute.isin(['gender','age_band','disability'])].copy();d['label']=d.attribute+': '+d.group;groups=sorted(d.label.unique());yy={k:i for i,k in enumerate(groups)}
for co,c,off in [('2014J',teal,-.13),('2014B',blue,.13)]:
 g=d[d.tag=='strict20_'+co];a[2].errorbar(g.alert_recall,[yy[x]+off for x in g.label],xerr=[g.alert_recall-g.ci_low,g.ci_high-g.alert_recall],fmt='o',c=c,ms=3,capsize=1.5,label=co)
a[2].set_yticks(range(len(groups)),groups,fontsize=7);a[2].set_xlabel('Alert recall');a[2].legend();grid(a[2],'x')
title(a[3],'d','Alert allocation and event prevalence');
for co,c in [('2014J',teal),('2014B',blue)]:
 g=q[q.tag=='strict20_'+co];a[3].scatter(g.risk_events/g.n,g.alert_rate,s=np.sqrt(g.n)*2,c=c,alpha=.45,label=co)
a[3].set(xlabel='Subgroup noncompletion prevalence',ylabel='Subgroup alert rate');a[3].legend();grid(a[3])
title(a[4],'e','Demographic-feature exclusion');v=[]
for co in ['2014J','2014B']:
 b=m[(m.tag=='strict20_'+co)&(m.model=='B08')].iloc[0];r=m[(m.tag=='strict20_no_sensitive_'+co)&(m.model=='B08')].iloc[0];v.append([(r[k]-b[k])*100 for k in ['ap','accuracy','alert_recall','brier']])
heat(a[4],v,['2014J','2014B'],['AP','Accuracy','Recall','Brier'],'.2f',-4,4,'RdBu')
title(a[5],'f','Support and interval width'); 
for co,c in [('2014J',teal),('2014B',blue)]:
 g=q[q.tag=='strict20_'+co];a[5].scatter(g.n,g.ci_high-g.ci_low,c=c,alpha=.65,s=23,label=co)
a[5].set(xscale='log',xlabel='Subgroup enrolments (log)',ylabel='Recall interval width');a[5].legend();grid(a[5])
done(f,'Figure_S04_subgroup_robustness','a–c, supported subgroup recall intervals, no small-support entries; d, allocation and prevalence (area scales with square root of n); e, demographic exclusion delta ×100; f, support versus interval width.','subgroups_supported; metrics')
# S5 audit
f,a=fig()
audit=json.load(open(DATA/'independent_audit.json'));ph=['I','III','IV'];vals=[audit[k] for k in ['phase1','phase3','phase4']]
title(a[0],'a','Evidence lineage');schematic(a[0],{'a':(.16,.77,'Phase I',blue),'b':(.5,.77,'Phase II',blue),'c':(.84,.77,'Phase III',teal),'d':(.5,.46,'Phase IV',teal),'e':(.5,.15,'Phase V',dark)},[('a','b'),('b','c'),('c','d'),('d','e')])
title(a[1],'b','Nested manifest authentication');q=audit['manifest_matches'];a[1].bar(q.keys(),q.values(),color=[teal,blue,purple,gray]);a[1].set(xlabel='Phase',ylabel='Verified entries');grid(a[1])
title(a[2],'c','Verified metric values');a[2].bar(ph,[r['metric_values'] for r in vals],color=[blue,teal,purple]);a[2].set_ylabel('Metric values');grid(a[2])
title(a[3],'d','Maximum replay discrepancy');v=[r['max_error'] for r in vals];a[3].scatter([1,2],v[1:],c=[teal,blue],s=60);a[3].scatter(0,1e-18,marker='v',c=gray,s=55);a[3].annotate('exact zero',(0,1e-18),xytext=(5,7),textcoords='offset points',fontsize=8);a[3].axhline(1e-10,ls='--',c=red,label='Tolerance');a[3].set(yscale='log',ylim=(5e-19,1e-9),ylabel='Absolute discrepancy');a[3].set_xticks(range(3),ph);a[3].legend();grid(a[3])
title(a[4],'e','Primary decision coverage');a[4].barh(['AP superiority','Positive accuracy CI'],[10,7],color=[teal,blue]);a[4].barh(['AP superiority','Positive accuracy CI'],[5,8],left=[10,7],color=light);a[4].set_xlim(0,15);a[4].set_xlabel('Contrasts (of 15)');grid(a[4],'x')
title(a[5],'f','Full-local manifest coverage');a[5].barh(['Manifest entries'],[63],color=teal,label='Verified in review');a[5].barh(['Manifest entries'],[304],left=[63],color=light,label='Not in review');a[5].set_xlim(0,367);a[5].set_xlabel('Files');a[5].legend(loc='lower center',bbox_to_anchor=(.5,-.32),fontsize=7);grid(a[5],'x')
done(f,'Figure_S05_evidence_verification','a, phase lineage schematic; b, nested manifest entries; c, metric replay totals; d, maximum discrepancies (zero marked separately); e, confirmatory and pointwise accuracy outcomes; f, full-local manifest coverage.','independent_audit; primary_confirmatory_contrasts')
pd.DataFrame(fig_index,columns=['figure','caption','source']).to_csv(OUT/'Figure_index.csv',index=False)
