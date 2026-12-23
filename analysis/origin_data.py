"""Origin 多图层工程的工作表。依次运行 measure.py、matched.py、controls.py 后生成。"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from measure import tracks,OUT,DATA
dest=OUT.parent/'origin'/'tables'
dest.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(OUT/(n+'.csv'))
def save(name,**kwargs):
    pd.DataFrame({k:pd.Series(np.asarray(v)) for k,v in kwargs.items()}).to_csv(dest/(name+'.csv'),index=False)
t=list(tracks())
a=t[0][1]
save('G01Track',sec=a.t_s,x1=a.x_um,x2=t[1][1].x_um,x3=t[2][1].x_um,sec20=a.t_s[:201],x20=a.x_um[:201],sec1=a.t_s[:201:10],pts=a.x_um[:201:10])
fall=pd.read_csv(DATA/'fall.csv')
res=read('results')
u={};h={};f={};d={};b={}
for j,g in t:
    sl=fall[(fall.drop_id==j)&(fall.fit_used==1)]
    tm=sl.t_s-res.t0.iloc[j-1]
    u.update({f't{j}':tm,f'down{j}':sl.down_um,f'fit{j}':np.polyval(np.polyfit(tm,sl.down_um,1),tm)})
    for lag in (1,5):
        z=np.diff(g.x_um.to_numpy()[::lag*10])
        bins=np.arange(-16,21,2) if lag==1 else np.arange(-30,41,5)
        den,e=np.histogram(z,bins,density=True)
        x=np.linspace(bins[0],bins[-1],201)
        h.update({f'{k}{j}t{lag}':v for k,v in zip(['bin','density','dx','fit'],[(e[1:]+e[:-1])/2,den,x,norm.pdf(x,z.mean(),z.std(ddof=1))])})
    l=read('lags').query('drop==@j')
    p=l.iloc[:5]
    fit=read('fits').query('drop==@j and points==5').iloc[0]
    ya=2*fit.D*p.tau+fit.c
    yc=2*fit.Dc*p.tau+fit.cc
    f.update({k+str(j):v for k,v in zip(['tau','lin','raw','linc','center','res','resc'],[p.tau,ya,p.MSD,yc,p.MSDc,p.MSD-ya,p.MSDc-yc])})
    d.update({f'tau{j}':l.tau,f'raw{j}':l.Dapp,f'center{j}':l.Dappc})
    bl=read('blocks').query('drop==@j')
    b.update({k+str(j):v for k,v in zip(['seg','v','err','end','zero'],[bl.block,bl.v,bl.se,np.full(8,res.drift.iloc[j-1]),np.zeros(8)])})
save('G02Fall',**u)
save('G03Hist',**h)
save('G04MSD',**f)
save('G05App',**d)
save('G06Block',**b)
s=read('speed');l=read('limits').query('sigma==0')
save('G07Model',v=s.v,raw=s.raw,cc=s.centered,sel=s.selected.iloc[::3],vx=s.v.iloc[::3],duration=l.duration,mean=l['mean'],sd=l.sd,ref=np.full(len(l),9))
a=t[1][1]
dd=read('window').eval('D4-D6')
y,e=np.histogram(dd,np.linspace(-4.765,4.765,51));assert sum(y)==10000
x=(e[1:]+e[:-1])/2
assert y[abs(x)>.953].sum()==3743
q={'time':a.t_s,'V':a.U_display_V,'bin':x,'freq':y,'tail':np.where(abs(x)>.953,y,np.nan)}
for i,v in enumerate([138.2,151.2,264.9,278.6,-.953,.953]):
    q['x'+str(i)]=[v,v];q['y'+str(i)]=[242.5,249.5] if i<4 else [0,800]
save('G08Check',**q)
sel=read('matched').query('scenario=="matched" and scale==1')
save('G09KB',x=[.5,3.5],k0=[1.380649]*2,i1=res['drop']-.07,raw=res.k_raw,i2=res['drop']+.07,cc=res.k_centered,i=res['drop'],selected=res.k_selected,sd=sel.sd_selected*1.380649/sel.ref)

