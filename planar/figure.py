"""Generate the main figure directly from the bootstrap table."""
from extract import OUT,models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
t=np.genfromtxt(OUT/'intervals.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
names=['Pythia 14M','Pythia 160M','Pythia 410M','Qwen2.5 0.5B','Qwen2.5 1.5B']
ink='#142e40'; detail='#486171'; teal='#087b76'; blue='#355bb0'
fig,axs=plt.subplots(1,2,figsize=(12,5.7))
fig.subplots_adjust(left=.17,right=.968,wspace=.27,top=.715,bottom=.245)
fig.text(.04,.916,'Do the fitted axes improve on principal components?',color=ink,weight='bold',size=18)
fig.text(.04,.85,'Error relative to PCA. Values below 1 favor the fitted axes. Each panel uses a different horizontal scale.',color=detail,size=11.2)
for idx,(ax,test,metric,xlim,ticks,title,color) in enumerate(zip(axs,['pairs','full1.0'],['invariant','KL'],[(.75,1.025),(.04,2.02)],[[.8,.85,.9,.95,1],[.25,.5,.75,1,1.25,1.5,1.75,2]],['Interaction across 96 word pairs','Prediction error on 128 new prompts'],[teal,blue])):
    ax.set_title(title,loc='left',pad=13,fontsize=12.5,weight='bold',color=ink)
    ax.set_xlim(*xlim);ax.set_ylim(-.55,4.55)
    ax.axvspan(xlim[0],1,color=color,alpha=.042)
    ax.axvline(1,color=ink,lw=1.15,ls='--')
    ax.set_yticks(np.arange(5),names[::-1] if not idx else ['']*5,color=ink)
    ax.set_xticks(ticks,[f'{x:g}' for x in ticks],color=detail)
    ax.tick_params(length=0,pad=9)
    for i,m in enumerate(models):
        r=t[(t['model']==m)&(t['test']==test)&(t['metric']==metric)&(t['base']=='pca')][0]
        y=4-i
        v=r['ratio']
        ax.axhline(y,color='#dde6ec',lw=.75,zorder=0)
        ax.plot([r['lo'],r['hi']],[y,y],lw=2.7,color=color,solid_capstyle='round')
        ax.scatter([v],[y],s=63,color=color,edgecolors='white',linewidth=1.2,zorder=4)
        ax.text(v,y+.18,f'{v:.2f}',ha='center',va='bottom',fontsize=9.5,color=color,weight='bold')
    ax.set_xlabel(['RMS distance from the other three outputs’ span','Mean KL divergence over the full vocabulary'][idx],color=detail,labelpad=10,fontsize=10)
fig.text(.04,.072,'Bars show 95% bootstrap intervals across words, conditional on the fitted axes and sampled edits.',size=10,color=detail)
fig.text(.04,.032,'The geometric measure improved more consistently than probability prediction. A lower KL need not change the top token.',size=10,color=detail)
fig.savefig('comparison.png',dpi=165,facecolor='white')
