"""复算拟合窗口、速度、时长与定位误差对照。长度单位 μm，时间单位 s。"""
import numpy as np
import pandas as pd
from matched import OUT, TAU, Z_CRIT, estimate, reference
from measure import M, T

def walk(rng,n,d,count):
    dx=np.sqrt(d*.2)*rng.standard_normal((count,n-1))
    return np.column_stack([np.zeros(count),dx.cumsum(axis=1)])

def intervals(x):
    z=[x[:,i:]-x[:,:-i] for i in M[:6]]
    m=np.array([(a*a).mean(axis=1) for a in z])
    out=[]
    for k in (4,5,6):
        u=T[:k]-T[:k].mean()
        out.append((u@m[:k])/(2*(u@u)))
    return np.array(out).T

def window():
    rng=np.random.default_rng(20261225)
    d=np.vstack([intervals(walk(rng,3900,9.8579,200)) for _ in range(50)])
    delta=d[:,0]-d[:,2]
    t=pd.read_csv(OUT/'fits.csv').query('drop==3')
    observed=round(t.D.iloc[0],3)-round(t.D.iloc[-1],3)
    print('四点减六点',observed,np.quantile(delta,[.025,.975]),np.sum(abs(delta)>=abs(observed)))
    pd.DataFrame(d,columns=['D4','D5','D6']).to_csv(OUT/'window.csv',index=False)

def sweep():
    # 固定油滴 2 的样本长度和物理参考。同一批随机轨迹叠加不同速度，比较三种算法。
    rng=np.random.default_rng(20261226)
    n=3349
    d=reference(2)
    duration=(n-1)/10
    x=np.vstack([walk(rng,n,d,200) for _ in range(10)])
    limit=Z_CRIT*np.sqrt(2*d/duration)
    mu=[]; msd=[]
    for h in M[:5]:
        z=x[:,h:]-x[:,:-h]
        mu.append(z.mean(axis=1))
        msd.append((z*z).mean(axis=1))
    mu,msd=np.stack(mu,axis=1),np.stack(msd,axis=1)
    u=TAU-TAU.mean()
    w=u/(2*(u@u))
    rows=[]
    centered=(msd-mu**2)@w
    for v in np.linspace(0,2,41):
        m=mu+v*TAU
        raw=centered+(m*m)@w
        reject=abs(x[:,-1]/duration+v)>limit
        sel=np.where(reject,centered,raw)
        rms=lambda a: np.sqrt(np.mean((a-d)**2))
        rows.append([v,rms(raw),rms(centered),rms(sel),reject.mean()])
    tab=pd.DataFrame(rows,columns=['v','raw','centered','selected','reject'])
    tab.to_csv(OUT/'speed.csv',index=False)
    print(tab.iloc[::5])

def limits():
    rng=np.random.default_rng(20261227)
    rows=[]
    # 1 000 次，D=9，无漂移。固定 120 s 比较不同定位噪声。
    for duration,sigma in ([(u,0) for u in (10,30,60,120,200,400,800)]
                           +[(120,u) for u in (.1,.3,.5,1.)]):
        n=10*duration+1
        runs=[]
        for _ in range(5):
            x=walk(rng,n,9,200)
            if sigma:
                x+=sigma*rng.standard_normal(x.shape)
            runs.append(estimate(x)[2])
        a=np.concatenate(runs)
        rows.append([duration,sigma,a.mean(),a.std(ddof=1),np.sqrt(np.mean((a-9)**2))])
    result=pd.DataFrame(rows,columns=['duration','sigma','mean','sd','rmse'])
    print(result)
    result.to_csv(OUT/'limits.csv',index=False)

if __name__=='__main__':
    window()
    sweep()
    limits()
