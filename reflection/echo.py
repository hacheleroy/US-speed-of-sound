"""One-sided synthetic IQ experiment. Units: mm, microseconds, MHz, m/s."""
from pathlib import Path
import csv
import numpy as np

OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
SEED=221226
N=256
F=np.arange(3.,7.1,.5)
P=np.exp(-.5*((F-5)/1.2)**2)
P/=np.linalg.norm(P)
V=1/16  # E|noise|^2 per complex coefficient
U=np.arange(-15.,16.,2.)
A=np.array([-15.,-5.,5.,15.])
DESIGNS={
    'center':(U*0,U*0),
    'mono10':(U/3,U/3),
    'tx1':(U*0,U),
    'grid4':(A.repeat(4),np.tile(A,4)),
    'mono30':(U,U),
}
def save(name,rows):
    with (OUT/name).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def cn(g,shape):
    return (g.normal(size=shape)+1j*g.normal(size=shape))/np.sqrt(2.)

def delay(c,t,design,x=0.):
    """t = 2000 z/c is the two-way time directly above the scatterer."""
    a,b=DESIGNS[design]
    c,t,x=[np.asarray(q)[...,None] for q in (c,t,x)]
    z=c*t/2000
    return 1000*(np.hypot(x-a,z)+np.hypot(x-b,z))/c

def atom(tau):
    return np.exp(-2j*np.pi*tau[...,None]*F)*P

def data():
    g=np.random.default_rng(SEED)
    c=g.uniform(1440,1640,N)
    t=g.uniform(25.5,26.5,N)
    alpha=cn(g,(N,1,1))
    noise=np.sqrt(V)*cn(g,(N,16,len(F)))
    return c,t,alpha,noise

def grid(nc,nt):
    return 1440+(np.arange(nc)+.5)*200/nc,25.5+(np.arange(nt)+.5)/nt

def infer(y,d,nc=400,nt=250):
    """Uniform midpoint quadrature, integrate out one circular complex coefficient.
    Input shape (trial,pair,frequency). No true ranges or speeds used here.
    """
    c,t=grid(nc,nt)
    scores=[]
    # Compress exactly repeated delays (symmetry for x=0).
    paths=np.sort(np.abs(np.stack(DESIGNS[d],axis=1)),axis=1)
    _,idx,labels=np.unique(paths,axis=0,return_index=True,return_inverse=True)
    ysum=np.stack([y[:,labels==j].sum(1) for j in range(len(idx))],axis=1)
    rhs=ysum.reshape(len(y),-1).T.copy()
    for start in range(0,nc,16):
        tau=delay(c[start:start+16,None],t,d)[...,idx]
        a=atom(tau).reshape(-1,len(rhs))
        scores.append((a.conj()@rhs).reshape(-1,nt,len(y)))
    h=np.concatenate(scores)
    logp=np.abs(h)**2/(V*(V+16))
    post=np.exp(logp-logp.max((0,1)))
    post/=post.sum((0,1))
    pc=post.sum(1)
    z=c[:,None]*t/2000
    return dict(c=c@pc,z=z.ravel()@post.reshape(-1,len(y)),
                alpha=np.einsum('ijk,ijk->k',post,h)/(V+16),
                pc=pc,axis=c)

def quantile(r,q):
    p,c=r['pc'],r['axis']
    cum=p.cumsum(0)
    j=(cum>=q).argmax(0)
    ij=j,np.arange(len(j))
    return c[j]+(c[1]-c[0])*(.5-(cum[ij]-q)/p[ij])

def summarize(d,case,r,c,z,alpha,details):
    lo,hi=[quantile(r,p) for p in (.025,.975)]
    e=r['c']-c
    ez=r['z']-z
    ea=np.abs(r['alpha']-alpha.ravel())
    for i in range(len(c)):
        details.append(dict(design=d,case=case,trial=i,c_true=c[i],c_mean=r['c'][i],
          c_lo=lo[i],c_hi=hi[i],z_true=z[i],z_mean=r['z'][i],abs_alpha=abs(alpha.ravel()[i]),
          alpha_error=ea[i]))
    rms=lambda e: float(np.sqrt(np.mean(e**2)))
    return dict(design=d,case=case,rmse_c=rms(e),median_ae=np.median(abs(e)),p90_ae=np.quantile(abs(e),.9),
            bias=e.mean(),rmse_z=rms(ez),rmse_alpha=rms(ea),coverage=((lo<=c)&(c<=hi)).mean(),
            width=(hi-lo).mean(),outlier20=(abs(e)>20).mean())

def main():
    c,t,alpha,noise=data()
    z=c*t/2000
    results,details,checks=[],[],[]
    plots={}
    for d in DESIGNS:
        for case in (['matched','x100um','phase'] if d in ('tx1','mono30','grid4') else ['matched']):
            a=atom(delay(c,t,d,.1 if case=='x100um' else 0.))
            if case=='phase':
                g=np.random.default_rng(SEED+2)
                a*=np.exp(1j*g.normal(0,.5,(N,16,1)))
            y=alpha*a+noise
            r=infer(y,d)
            results.append(summarize(d,case,r,c,z,alpha,details))
            print(results[-1],flush=True)
            if case=='matched':
                plots[d]=r['pc'][:,0]
                if d in ('mono30','grid4','mono10'):
                    fine=infer(y[:12],d,800,500)
                    for key in ('c','z','alpha'):
                        checks.append(dict(design=d,parameter=key,max_diff=np.max(abs(fine[key]-r[key][:12]))))
    plots.update(axis=r['axis'],truth=c[0])
    np.savez(OUT/'marginals.npz',**plots)
    save('iq.csv',results)
    save('trials.csv',details)
    save('refinement.csv',checks)

if __name__=='__main__':
    main()
