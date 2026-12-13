"""Recreate the six white paper figures from public results. Run from the project root."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
Path("reports/analysis/figures").mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt, numpy as np,csv,json
plt.rcParams.update({'font.family':'Liberation Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
def base(labs,h):
 global f,a,y
 f,a=plt.subplots(figsize=(6.65,h),layout='constrained');y=np.arange(len(labs));a.set_yticks(y,labs);a.invert_yaxis();a.tick_params(length=0);a.set_axisbelow(True);a.grid(axis='x',color='#DDE9F1',lw=.55)
def save(i):
 f.savefig(f'reports/analysis/figures/f{i}.png',dpi=300);plt.close(f)
def paired(i,labs,series,keys,h,fmt='%.1f%%',mx=100):
 base(labs,h)
 for k,v in enumerate(series):
  b=a.barh(y+(k-.5)*.36,v,.32,label=keys[k],color=['#194C80','#58B4CC'][k]);a.bar_label(b,fmt=fmt,padding=3)
 a.set_xlim(0,mx);a.set_xticks([]);a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False,borderaxespad=0);save(i)
m=[r for r in csv.DictReader(open('experiments/2026-10-20/results/model_summary.csv')) if r['population']=='motor']
paired(1,['Base','Base + RAG','SFT','SFT + RAG'],[[float(next(r['balanced_abstention'] for r in m if r['condition']==cond and r['model']==model)) for cond in ['Base','Base + RAG','SFT','SFT + RAG']] for model in ['qwen3b','ministral3b']],['Qwen2.5-3B','Ministral-3B'],2.22,'%.3f',.83)
t=list(csv.DictReader(open('reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv')))[:-1]
v=np.array([100*(int(r['D2000 overall n'])/1988-int(r['D1000 n'])/1000) for r in t])
idx=np.argsort(-v)
base(np.array(['Vehicle repairs','Fire, theft and security','Glass and windscreen','Third-party and legal','Courtesy car','Breakdown and recovery','Injury and belongings','Drivers and use','Driving abroad','Claims and administration','Unclear'])[idx],3.65)
a.axvline(0,color='k',lw=.8);a.barh(y,v[idx],.58,color=['#13669E' if x>0 else '#DA8A43' for x in v[idx]])
for j,x in enumerate(v[idx]):a.text(x+(.08 if x>=0 else -.08),j,f'{x:+.2f}',va='center',ha='left' if x>=0 else 'right')
a.set_xlim(-2.85,2.2);a.set_xlabel('Change in share (percentage points)');save(2)
matched = {r['Condition']: int(r['False refusals / 67']) for r in csv.DictReader(open('reports/analysis/matched_temperature_0.5.csv'))}
paired(3,['D1000','D2000'],[[matched[d + c]*100/67 for d in ('D1000','D2000')] for c in (' SFT',' SFT + RAG')],['SFT alone','SFT with retrieval'],1.9,mx=85)
s=json.load(open('reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json'))
paired(4,['Correct, shared (60)','Correct, overall (67)','Correct and supported (67)'],[[s[z]['confirmed'][k]*100/s[z]['n'] for z in ['shared_correctness','all_correctness','all_correct_and_supported']] for k in ['t05','t08']],['Temperature 0.5','Temperature 0.8'],2.1,mx=80)
g=json.load(open('reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json'))['known_error_groups']
base(['Incorrect only','Unsupported only','Both defects'],2.05);l=np.array([x['SHOW'] for x in g.values()]);r=np.array([x.get('REFUSE',0) for x in g.values()])
for j,(vals,col,lab) in enumerate([(l,'#184E7E','Shown'),(r,'#F5B969','Blocked')]):
 b=a.barh(y,vals,.58,color=col,left=l*j,label=lab);a.bar_label(b,labels=[str(n) if n else '' for n in vals],label_type='center',color='black' if j else 'white')
a.set_xticks([]);a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False);save(5)
base(['Correct, shared (60)','Correct, overall (67)','Joint outcome, shared (60)','Joint outcome, overall (67)'],2.65)
a.axvline(0,ls='--',color='#6A7F92')
for j,k in enumerate(['shared_correctness','all_correctness','shared_correct_and_supported','all_correct_and_supported']):
 lo,hi=s[k]['net_range'];n=s[k]['net'];a.plot([lo,hi],[j,j],'|-',ms=11,color='#3789AE');a.plot(n,j,'o',color='#103E6C');a.text(lo-0.6,j,str(lo),ha='right',va='center');a.text(hi+.6,j,'+'+str(hi),ha='left',va='center')
a.set_xlim(-11,14);a.set_xlabel('Difference in counts (0.8 minus 0.5)');save(6)
