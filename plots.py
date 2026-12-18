from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
root=Path(__file__).resolve().parent/'results'
r=root/'random'
df=pd.read_csv(r/'predictions.csv')
a=df.query('split=="train"')
t=df.query('split=="test"').copy()
teal,orange,navy='#007b78','#c14c1b','#183653'
plt.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#91a6b0','xtick.color':navy,'ytick.color':navy,'axes.axisbelow':True})
def fig(h=2.35):
    f,ax=plt.subplots(figsize=(3.55,h),layout='constrained')
    ax.grid(axis='y',color='#dfe6ea',lw=.6)
    return ax
def save(name):
    plt.savefig(root/(name+'.png'),dpi=300)
    plt.close()
ax=fig()
for i,(k,g) in enumerate(a.groupby('vyska')):
    ax.scatter(i+np.random.default_rng(i).uniform(-.19,.19,len(g)),g.zataz,s=6,alpha=.36,color=[teal,orange][i],linewidths=0)
    ax.hlines(g.zataz.median(),i-.28,i+.28,color=navy,lw=2)
ax.set(xticks=[0,1],xticklabels=['3,5 m','7 m'],xlabel='Výška budovy',ylabel='Tepelná záťaž Y1',xlim=(-.5,1.5))
save('height')
ax=fig()
for (k,g),c in zip(a.groupby('vyska'),[teal,orange]):
    g.groupby('zasklenie').zataz.mean().plot(ax=ax,marker='o',label=str(k).replace('.',',')+' m',color=c)
ax.set(xticks=[0,.1,.25,.4],xticklabels=['0','0,10','0,25','0,40'],xlabel='Podiel zasklenia X7',ylabel='Priemerná záťaž Y1')
ax.legend(frameon=False)
save('glass')
for name in ['MLP1','MLP2']:
    v=pd.read_csv(r/'validation.csv').query('model==@name').sort_values('val').iloc[0]
    h=pd.read_csv(r/f'curve_{v.hidden}.csv')
    ax=fig(2.12)
    for col,c,label in [('train',teal,'Tréning'),('val',orange,'Validácia')]:
        ax.plot(h.epoch,h[col],lw=.95,color=c,label=label)
    ax.scatter(v.best,v.val,s=23,color=navy,zorder=4)
    ax.set(yscale='log',xlabel='Epocha',ylabel='RMSE',yticks=[.3,.5,1,2,5,10],yticklabels=['0,3','0,5','1','2','5','10'])
    ax.minorticks_off()
    ax.legend(frameon=False)
    save(name)
ax=fig(3.1)
ax.plot([4,46],[4,46],ls='--',color=navy,lw=1)
for name,c,m in [('LR',orange,'x'),('MLP1','#6389ba','o'),('MLP2',teal,'.')]:
    ax.scatter(t.zataz,t[name],s=17,marker=m,facecolors='none' if m=='o' else c,edgecolors=c if m=='o' else None,lw=.75,label=name)
ax.set(aspect='equal',xlabel='Simulovaná záťaž Y1',ylabel='Predikcia',xlim=(4,46),ylim=(4,46))
ax.legend(frameon=False,loc='upper left',handletextpad=.1)
save('pred')
ax=fig(2.25)
t['error']=t.MLP2-t.zataz
for (k,g),c in zip(t.groupby('vyska'),[teal,orange]):
    ax.scatter(g.zataz,g.error,s=12,color=c,alpha=.8,label=str(k).replace('.',',')+' m')
ax.axhline(0,color=navy,lw=.8)
ax.set(xlabel='Simulovaná záťaž Y1',ylabel='Predikcia − Y1',ylim=(-1.6,2.1))
ax.legend(frameon=False,ncol=2,loc='upper center')
save('err')
ax=fig()
for i,(folder,label,c) in enumerate([('random','Známe tvary',teal),('shapes','Nové tvary',orange)]):
    z=pd.read_csv(root/folder/'test.csv')
    b=ax.bar(np.arange(3)+.18*(2*i-1),z.MAE,width=.35,color=c,label=label)
    ax.bar_label(b,labels=[f'{v:.2f}'.replace('.',',') for v in z.MAE],padding=2,fontsize=8)
ax.set(xticks=range(3),xticklabels=z.model,ylabel='Testovacia MAE',ylim=(0,8.9))
ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=8)
save('compare')
