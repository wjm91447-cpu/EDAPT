"""Draw EDAPT empirical comparisons: Figure 6 (trace_percentile) and Figure 7 (wget_deletion).
All plotted values come from the adjacent data folder.
"""
from pathlib import Path
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from datetime import time
D=Path(__file__).parent/'data'; OUT=D.parent/'art'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],
 'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,
 'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.82,'lines.linewidth':1.35,
 'axes.edgecolor':'#282828','xtick.direction':'in','ytick.direction':'in',
 'xtick.major.size':3.1,'ytick.major.size':3.1,'pdf.fonttype':42,'svg.fonttype':'none',
 'legend.frameon':False,'hatch.linewidth':.45,'savefig.facecolor':'white'})
blue='#28639E'; orange='#BD582B'; green='#338373'; ink='#262626'
def rows(n):
    with (D/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def layout(n,height,left=.073,right=.987,bottom=.28,top=.85,space=.36):
    f,aa=plt.subplots(1,n,figsize=(7.14,height),squeeze=False)
    f.subplots_adjust(left=left,right=right,bottom=bottom,top=top,wspace=space)
    return f,list(aa[0])
def panel(ax,t,offset=-.32):
    ax.text(.5,offset,t,ha='center',va='top',transform=ax.transAxes,fontsize=9.5)
def legend(fig,handles,ncol):
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,1.015),ncol=ncol,
               handlelength=2.1,handletextpad=.45,columnspacing=1.45)
def save(f,name):
    for suffix in ('.pdf','.svg','.png'):
        f.savefig(OUT/(name+suffix),dpi=600)
    plt.close(f)
def sensitivity():
    rr=rows('trace_response.csv')
    fig,axs=layout(3,2.5,left=.076,right=.985,space=.39,bottom=.295,top=.84)
    for ax,k,yt,title in zip(axs,['fp','fn','f1'],['False positives','False negatives','F1 (%)'],
                               ['(a) False alerts','(b) Missed positives','(c) Alert quality']):
        for m,c,mark,ls in [('Full',blue,'o','-'),('Capped',orange,'s','--')]:
            sub=[r for r in rr if r['index']==m]
            x=np.array([float(r['percentile']) for r in sub if r['seed']=='0'])
            y=np.array([[float(r[k]) for r in sub if int(r['seed'])==i] for i in range(5)])
            avg=y.mean(0)
            ax.fill_between(x,y.min(0),y.max(0),color=c,alpha=.11,lw=0)
            ax.plot(x,avg,c=c,ls=ls,marker=mark,markevery=15,ms=3.6,mfc='white',mew=.9)
        if k in ('fp','fn'):ax.set_yscale('log');ax.yaxis.set_minor_locator(mt.NullLocator())
        else:ax.set(ylim=(0,105),yticks=[0,25,50,75,100])
        ax.set(xlabel='Reference percentile',ylabel=yt,xticks=[99,99.3,99.6,99.9],xlim=(98.966,99.936))
        ax.xaxis.set_major_formatter(mt.FormatStrFormatter('%.1f'))
        panel(ax,title)
    legend(fig,[Line2D([],[],c=blue,marker='o',mfc='white',ms=4,label='Full index'),
                Line2D([],[],c=orange,ls='--',marker='s',mfc='white',ms=4,label='Capped index'),
                Patch(facecolor='#DADCE2',edgecolor='none',label='Five-checkpoint range')],3)
    save(fig,'trace_percentile')
def wget():
    rr=rows('WGET_REFERENCE_SENSITIVITY.csv')
    fig,axs=layout(3,2.46,left=.067,right=.985,bottom=.27,top=.845,space=.4)
    for ax,k,ylabel,sub in zip(axs,['f1_pct','fn','fp'],['F1 (%)','False negatives','False positives'],['(a) Alert quality','(b) Missed attack graphs','(c) Benign graphs alerted']):
        for i,(m,fc,ec,hatch) in enumerate([('primary','#91B4D1',blue,''),('W37','#F0BD96',orange,'///')]):
            r0=[r for r in rr if r['recipe']==m]
            def obs(g):return np.array([float(r[k]) for r in sorted((r for r in r0 if r['omitted_reference_graph']==g),key=lambda r:int(r['seed']))])
            others=sorted({r['omitted_reference_graph'] for r in r0}-{'','graph133','graph114'})
            assert len(others)==18 and all(np.array_equal(obs(g),obs(others[0])) for g in others)
            for j,g in enumerate(['',others[0],'graph114','graph133']):
                v=obs(g);x=j+(-.19 if i==0 else .19);mean=v.mean()
                ax.bar(x,mean,width=.33,color=fc,edgecolor=ec,linewidth=.85)
                if hatch and mean:
                    unit={'f1_pct':105,'fn':27,'fp':3.2}[k]
                    rise=.087*unit
                    for start in np.arange(-rise,mean,.063*unit):
                        lo=max(0.,-start/rise);hi=min(1.,(mean-start)/rise)
                        if hi>lo:
                            ax.plot([x-.165+.33*lo,x-.165+.33*hi],[start+rise*lo,start+rise*hi],lw=.47,c=ec)
                if mean:
                    ax.errorbar(x,mean,yerr=[[mean-v.min()],[v.max()-mean]],fmt='none',ecolor=ink,lw=.72,capsize=1.9,capthick=.72)
                else:ax.plot(x,0,marker='_',ms=5,color=ec,clip_on=False)
        ax.set(ylabel=ylabel,xticks=range(4),xticklabels=['Full','Other','114','133'],xlabel='Reference condition')
        if k=='f1_pct':ax.set(ylim=(0,107),yticks=[0,25,50,75,100])
        if k=='fn':ax.set(ylim=(0,27),yticks=[0,5,10,15,20,25])
        if k=='fp':ax.set_ylim(0,max(3,ax.get_ylim()[1]))
        panel(ax,sub)
    legend(fig,[Patch(facecolor='#91B4D1',edgecolor=blue,label='Primary'),Patch(facecolor='#F0BD96',edgecolor=orange,hatch='///',label='Teacher / OAS')],2)
    save(fig,'wget_deletion')
if __name__=='__main__':
    sensitivity()
    wget()
