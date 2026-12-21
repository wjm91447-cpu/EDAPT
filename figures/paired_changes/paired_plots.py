"""Recompute Table 5 (THEIA) and Figure 6 (TRACE) using the base data ZIP.
python paired_plots.py EDAPT_Code_and_Data.zip
Requires numpy, scikit-learn and matplotlib. Outputs PDF, PNG, SVG and CSV.
"""
import io, zipfile, json, csv, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score as ap, f1_score
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
out = Path(__file__).resolve().parent
z = zipfile.ZipFile(sys.argv[1])
def arr(name):
    return np.load(io.BytesIO(z.read('EDAPT/'+name)))
def save(name, header, rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as stream:
        w=csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)
ty=arr('training/data/theia/labels.npz')['labels'].astype(bool)
theia=[]
for k in range(5):
    vals=[]
    for model in ['EDAPT-U-r34','EDAPT-U-r34-oas']:
        root=f'runs/{model}/theia/seed{k}/'
        s=arr(root+'TARGET_SCORES.npz')['score']
        r=arr(root+'REFERENCE_COMPONENTS.npz')
        vals.append([ap(ty,s)*100,f1_score(ty,s>=r['threshold'].item())*100])
    theia.append(np.array(vals).T.reshape(-1))
theia=np.array(theia)
assert np.allclose(theia.round(2),[[99.08,99.35,85.84,57.89],[84.09,99.36,89.03,88.57],[97.11,97.62,81.47,87.80],[70.74,99.55,88.83,79.24],[96.63,96.96,87.17,80.89]],atol=1e-6)
save('theia_paired',['seed','AP_std','AP_OAS','F1_std','F1_OAS'],[[i,*v] for i,v in enumerate(theia)])
# Each row holds percentages. Paired differences use full precision.
changes = [[seed, a, b, b-a, u, v, v-u] for seed, (a,b,u,v) in enumerate(theia)]
save('table5_theia',['seed','AP_std','AP_OAS','delta_AP_pp','F1_std','F1_OAS','delta_F1_pp'],changes)
mf=json.loads(z.read('EDAPT/training/data/trace/MANIFEST.json'))
tags=[g for g in mf['graphs'] if g['tag'].startswith('test')]
assert [g['tag'] for g in tags]==['test'+str(j) for j in range(5)]
lo=sum(int(g['nodes']) for g in tags[:3])
y=arr('training/data/trace/labels.npz')['labels'][lo:].astype(bool)
assert (len(y),y.sum())==(1297626,68081)
rows=[]
curve=[]
percentiles=np.arange(9900,9991)/100
for variant in ['EDAPT-full-index-cap-control','EDAPT-full-index']:
    for k in range(5):
        a=arr(f'analysis/trace/{variant}/seed{k}/scores.npz')
        s=a['target_score'][lo:]
        t,u=np.quantile(a['reference_score'],[.99,.999])
        pred=s>=t
        taus=np.quantile(a['reference_score'],percentiles/100)
        # The rule includes all ties at each threshold. Sort by label once.
        pos,neg=np.sort(s[y]),np.sort(s[~y])
        tp=len(pos)-np.searchsorted(pos,taus,side='left')
        fp=len(neg)-np.searchsorted(neg,taus,side='left')
        f1=200.*tp/(len(pos)+tp+fp)
        curve.extend([[variant,k,*v] for v in zip(percentiles,taus,tp,fp,f1)])
        rows.append([variant,k,ap(y,s)*100,f1_score(y,pred)*100,f1_score(y,s>=u)*100,(y&pred).sum(),(~y&pred).sum()])
save('trace_disjoint',['index','seed','AP','F1_q99','F1_q999','TP_q99','FP_q99'],rows)
trace=np.array([v[2:] for v in rows]).reshape(2,5,5).mean(axis=1)
assert np.allclose(trace.round(2),[[99.21,85.48,98.91,68079.,23130.6],[99.97,75.87,99.57,68078.2,43702.0]],atol=1e-6,rtol=0)
print('THEIA paired changes (pp)',(theia[:,1::2]-theia[:,::2]).round(2),'TRACE means',trace)
serif='Times New Roman' if any(f.name=='Times New Roman' for f in fm.fontManager.ttflist) else 'STIXGeneral'
plt.rcParams.update({'font.family':serif,'pdf.fonttype':42,'svg.fonttype':'path','font.size':8.5,'text.color':'#15191e'})

save('trace_disjoint_sweep',['index','seed','percentile','threshold','TP','FP','F1'],curve)
scores=np.array([v[-1] for v in curve]).reshape(2,5,91)
assert np.allclose(scores.mean(axis=1)[:,[0,-1]],trace[:,1:3],rtol=1e-10)
plt.rcParams.update({'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.82,
 'lines.linewidth':1.35,'axes.edgecolor':'#282828','xtick.direction':'in',
 'ytick.direction':'in','xtick.major.size':3.1,'ytick.major.size':3.1,
 'legend.frameon':False,'savefig.facecolor':'white'})
blue,orange='#28639E','#BD582B'
def start(h):
    fig=plt.figure(figsize=(237/72,h/72))
    ax=fig.add_axes([34/237,26/h,195/237,(h-32)/h])
    return fig,ax
def emit(name):
    for ext in ('pdf','png','svg'):
        fig.savefig(out/(name+'.'+ext),dpi=400,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else {})
    plt.close(fig)
fig,ax=start(106)
for j,c,mark,ls,lab in [(1,blue,'o','-','Full index'),(0,orange,'s','--','Capped index')]:
    a=scores[j]
    print(lab, a.min(),a.max(),a.mean(0).min(),a.mean(0).max())
    ax.fill_between(percentiles,a.min(0),a.max(0),color=c,alpha=.11,lw=0)
    ax.plot(percentiles,a.mean(0),c=c,ls=ls,marker=mark,markevery=15,ms=3.6,mfc='white',mew=.9,label=lab)
lo=5*np.floor((scores.min()-1.2)/5)
ax.set(xlim=(98.966,99.936),xticks=[99,99.3,99.6,99.9],ylim=(lo,102),yticks=np.arange(100,lo-.1,-10))
ax.set_xlabel('Reference percentile',labelpad=1.8)
ax.set_ylabel('F1 (%)',labelpad=1.8)
ax.legend(loc='lower right',handlelength=2.2,handletextpad=.5,borderaxespad=.6)
emit('trace_disjoint')
