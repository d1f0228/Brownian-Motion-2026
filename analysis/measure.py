"""从现场读数和已定位的坐标重算实测量。运行后写入本目录的 CSV 与附录表格。"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
DATA = OUT.parent/'data'
M = np.array([1, 2, 5, 10, 20, 50, 100])
T = M / 10
K0 = 1.380649  # kB 的单位为 10^-23 J/K

def tracks():
    df = pd.read_csv(DATA/'brownian.csv')
    for j, group in df.groupby('drop_id'):
        dt = np.diff(group.t_s)
        assert np.allclose(dt[:-1], .1) and np.isclose(dt[-1], .2)
        yield j, group.iloc[:-1]

def calc(x, seg=None, count=5):
    z = [x[i:]-x[:-i] for i in M]
    if seg is not None:
        z = [a[(seg[h:]==seg[:-h]) & (seg[h:]>0)] for h,a in zip(M,z)]
    mu = np.array([a.mean() for a in z])
    sd = np.array([a.std(ddof=1) for a in z])
    msd = np.array([(a*a).mean() for a in z])
    center = msd - mu**2
    y = np.stack((msd,center),axis=1)
    slope, c = np.polyfit(T[:count],y[:count],1)
    error = y[:count] - (T[:count,None]*slope+c)
    r2 = 1 - (error**2).mean(axis=0) / y[:count].var(axis=0)
    return mu, sd, y, slope/2, c, r2

def model(tg, temp=296.35, p=101600., ax=1., ay=1.):
    """ax、ay 是相对基准的标定倍率。ax 影响测得 D，不影响沉降参考 D。"""
    eta = 1.716e-5*(temp/273.15)**1.5*(273.15+110.4)/(temp+110.4)
    rhoa = p/(287.05*temp)
    q = 0.00823/p
    r = math.sqrt((q/2)**2 + 9*eta*0.0016*ay/(2*(981-rhoa)*9.79*tg))-q/2
    cc = 1+q/r
    dref = K0*1e-23*temp*cc/(6*math.pi*eta*r)*1e12
    return r*1e6, cc, dref, K0*ax**2/dref

def main():
    flags = pd.read_csv(DATA/'crossings.csv')
    fall = pd.read_csv(DATA/'fall.csv')
    results, lags, norm, blocks, tests, fits, sensitivity = [],[],[],[],[],[],[]
    lines = []
    for j,g in tracks():
        x = g.x_um.to_numpy()
        n, duration = len(x), g.t_s.iloc[-1]
        a = flags.loc[flags.drop_id==j]
        tc = a.t_a_s+(a.line_px-a.v_a_px)*(a.t_b_s-a.t_a_s)/(a.v_b_px-a.v_a_px)
        tg = np.diff(tc)[0]
        fit = fall[(fall.drop_id==j) & (fall.fit_used==1)]
        lin = stats.linregress(fit.t_s, fit.down_um)
        r,cc,ref,factor = model(tg)
        mu,sd,y,d,c,r2 = calc(x)
        v = (x[-1]-x[0])/duration
        vfit = mu[:5]@T[:5]/(T[:5]@T[:5])
        edges = np.linspace(0,n-1,9,dtype=int)
        dt = np.diff(edges)*0.1
        vb = np.diff(x[edges])/dt
        q = np.sum(dt*(vb-v)**2)/(2*ref)
        p = 2*stats.norm.sf(abs(v)*np.sqrt(duration/(2*ref)))
        sign = int(p < .05/3)
        results.append(dict(drop=j,t0=tc.iloc[0],t1=tc.iloc[1],tg=tg,speed=1600/tg,
            n_fit=len(fit),slope=lin.slope,R2=lin.rvalue**2,r_um=r,Cc=cc,Dref=ref,
            drift=v,drift_fit=vfit,p_zero=p,Q=q,p_constant=stats.chi2.sf(q,7),
            D_raw=d[0],D_centered=d[1],D_selected=d[sign],k_raw=d[0]*factor,
            k_centered=d[1]*factor,k_selected=d[sign]*factor,relative_pct=100*(d[sign]/ref-1)))
        for k in (4,5,6):
            _,_,_,dk,ck,rk = calc(x,count=k)
            fits.append(dict(drop=j,points=k,D=dk[0],Dc=dk[1],c=ck[0],cc=ck[1],R2=rk[0],R2c=rk[1]))
        for i in range(8):
            blocks.append(dict(drop=j,block=i+1,first=edges[i],last=edges[i+1],
                               seconds=dt[i],v=vb[i],se=np.sqrt(2*ref/dt[i])))
        # 描述性区间采用互不重叠的位置段，和 Q 检验的首尾分段分别处理。
        segment_means = np.array([calc(h)[0] for h in np.array_split(x,8)])
        hw = stats.t.ppf(.975,7)*segment_means.std(ddof=1,axis=0)/np.sqrt(8)
        for i,h in enumerate(M):
            lags.append(dict(drop=j,tau=T[i],pairs=n-h,mean=mu[i],SD=sd[i],
                lo=mu[i]-hw[i],hi=mu[i]+hw[i],MSD=y[i,0],MSDc=y[i,1],
                Dapp=y[i,0]/(2*T[i]),Dappc=y[i,1]/(2*T[i])))
            lines.append(f"{j} & {T[i]:.1f} & {n-h} & {mu[i]:.3f} & {sd[i]:.3f} & "
                         f"{y[i,0]:.3f} & {y[i,1]:.3f} & {y[i,0]/(2*T[i]):.3f} & {y[i,1]/(2*T[i]):.3f} "+r"\\")
        if j<3:
            lines.append(r"\midrule")
        for h in (10,50):
            z=np.diff(x[::h])
            w,pw=stats.shapiro(z)
            norm.append(dict(drop=j,tau=h/10,n=len(z),mean=z.mean(),SD=z.std(ddof=1),
                             variance=z.var(ddof=1),negative=sum(z<0),W=w,p=pw))
        if j in (1,2):
            seg = (g.strict_segment.to_numpy() if j==1 else
                   1+np.searchsorted([1382,1512,2649,2786],g.frame,side='right'))
            ds=calc(x,seg)[3]
            tests.append(dict(drop=j,D=ds[0],Dc=ds[1],change_pct=100*(ds[1]/d[1]-1)))
        scenarios = {'A_temperature_pressure':dict(temp=298.15,p=101300),
            'T_low':dict(temp=294.35),'T_high':dict(temp=298.35),
            'p_low':dict(p=100000),'p_high':dict(p=103000),
            'time_instrument':dict(tg=[6.20,6.01,7.91][j-1])}
        for xscale in (.95,.99,1.01,1.05):
            scenarios[f'ax_{xscale}'] = dict(ax=xscale)
            scenarios[f'both_{xscale}'] = dict(ax=xscale,ay=xscale)
        for key,kw in scenarios.items():
            new=model(**{'tg':tg,**kw})[-1]
            sensitivity.append(dict(drop=j,scenario=key,change_pct=100*(new/factor-1)))
    for stem,table in [('results',results),('lags',lags),('blocks',blocks),('normal',norm),
                       ('quality',tests),('fits',fits),('sensitivity',sensitivity)]:
        pd.DataFrame(table).to_csv(OUT/(stem+'.csv'),index=False)
    (OUT/'lag_rows.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for a in (results,norm,fits,tests):
        print(pd.DataFrame(a).round(6).to_string(index=False))

if __name__=='__main__':
    main()
