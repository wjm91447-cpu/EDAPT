"""Plot Figure 4 (graph_alert_scores) and Figure 5 (cadets_equivalence) from adjacent CSV data."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
S=Path(__file__).resolve().parent
D=S/'data';OUT=S/'art';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],
 'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.linewidth':.78,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,
 'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
blue='#255D91';orange='#BE5534';green='#237C6D';purple='#743E77'
def read(n):
 with (D/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def axes():
 fig,aa=plt.subplots(1,2,figsize=(7.14,2.81))
 fig.subplots_adjust(left=.081,right=.987,top=.815,bottom=.28,wspace=.31)
 return fig,aa
def subtitle(ax,t):
 ax.text(.5,-.38,t,transform=ax.transAxes,ha='center',va='center',size=10)
def save(fig,n):
 for suffix in ('.pdf','.svg','.png'):fig.savefig(OUT/(n+suffix),dpi=600,facecolor='white')
 plt.close(fig)
def graph_scores():
 rr=read('graph_scores.csv');fig,aa=axes()
 for ax,ds,title in zip(aa,['streamspot','wget'],['(a) StreamSpot','(b) Wget']):
  selected=[r for r in rr if r['task']==ds]
  for val,color,marker in [('0',blue,'o'),('1',orange,'^')]:
   group=[r for r in selected if r['label']==val]
   ax.scatter([float(r['primary']) for r in group],[float(r['matched']) for r in group],
              s=17 if val=='0' else 22,marker=marker,alpha=.76,
              facecolors='none' if val=='0' else color,edgecolors=color,lw=.75,zorder=3)
  ax.set_xscale('log');ax.set_yscale('log')
  for f in (ax.axvline,ax.axhline):f(1,ls=(0,(4,2)),lw=.85,c='#444',zorder=1)
  lim=(.045,9)
  ax.set(xlim=lim,ylim=lim,xlabel='EDAPT-distance score / reference q99',
         ylabel='Matched score / reference q99')
  for axis in (ax.xaxis,ax.yaxis):
   axis.set_ticks([.1,.3,1,3]);axis.set_ticklabels(['0.1','0.3','1','3'])
   axis.set_minor_locator(matplotlib.ticker.NullLocator())
  note='Both alert on\n100 of 100 attacks' if ds=='streamspot' else 'Matched only\n8 of 25 attacks'
  ax.text(.044,.923,note,va='top',transform=ax.transAxes,fontsize=8.1,color='#313131')
  subtitle(ax,title)
 handles=[Line2D([],[],marker='o',ls='none',mfc='none',mec=blue,ms=5,label='Benign graph'),
          Line2D([],[],marker='^',ls='none',color=orange,ms=5,label='Attack graph'),
          Line2D([],[],ls='--',color='#444',lw=.9,label='Reference threshold')]
 fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,fontsize=8.8)
 save(fig,'graph_alert_scores')
def equivalence():
 rr=read('cadets_projection.csv');fig,(a,b)=axes()
 for cat,color,marker,size in [('Negative',blue,'.',6),('Other positive',orange,'^',21),('Tied group',purple,'*',139)]:
  rows=[r for r in rr if r['class']==cat]
  a.scatter([float(r['pc1']) for r in rows],[float(r['pc2']) for r in rows],s=size,marker=marker,
            color=color,alpha=.30 if cat=='Negative' else .96,
            edgecolors='#262626' if cat=='Tied group' else 'none',linewidths=.55)
 var=read('cadets_variance.csv')[0]
 a.set(xlabel=f"PC1 ({float(var['pc1']):.1f}%)",ylabel=f"PC2 ({float(var['pc2']):.1f}%)")
 a.legend(handles=[Line2D([],[],ls='none',marker='o',ms=4,color=blue,label='Negative'),
                   Line2D([],[],ls='none',marker='^',ms=5,color=orange,label='Other positive'),
                   Line2D([],[],ls='none',marker='*',ms=8,color=purple,label='Tied positives')],
          bbox_to_anchor=(.5,1.33),loc='upper center',ncol=3,handletextpad=.15,columnspacing=.48,
          fontsize=8,frameon=False)
 pts=[r for r in read('cadets_ap_steps.csv') if r['dominant']=='1']
 for cfg,dx,label,color,edge in [('primary',-.20,'Primary','#98B9D5',blue),('C34',.20,'Warmup-selection','#F0C39E',orange)]:
  vals=[float(next(r['ap_increment'] for r in pts if r['cohort']==cfg and int(r['seed'])==i)) for i in range(5)]
  b.bar(np.arange(5)+dx,vals,width=.35,facecolor=color,edgecolor=edge,lw=.85,label=label)
  for i,v in enumerate(vals):
   b.text(i+dx,v+2.0,f'{v:.1f}',ha='center',va='bottom',fontsize=7)
 b.legend(loc='upper center',bbox_to_anchor=(.5,1.33),ncol=2,fontsize=8.5,frameon=False)
 b.set(xlim=(-.57,4.57),ylim=(0,115),xticks=range(5),yticks=[0,25,50,75,100],
       xlabel='Checkpoint seed',ylabel='Contribution to grouped AP (pp)')
 subtitle(a,'(a) Target embeddings, warmup seed 0');subtitle(b,'(b) AP from the tied group')
 save(fig,'cadets_equivalence')
if __name__=='__main__':
 graph_scores();equivalence()

