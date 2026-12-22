"""Re-use the SAME off-axis measurements. Integrate the unknown x as well."""
from echo import data,delay,atom,grid,summarize,save,V,N
import numpy as np

def joint(y,d='mono30',nc=320,nt=200,nx=100):
    c,t=grid(nc,nt)
    x=-.15+.30*(np.arange(nx)+.5)/nx
    rhs=y.reshape(len(y),-1).T.copy()
    # Sequential log-sum-exp: compress t and x conditional on c.
    mass=np.zeros((nc,len(y)))
    mean=np.zeros((3,nc,len(y)),complex)
    for i,ci in enumerate(c):
        tau=delay(ci,t[:,None],d,x)
        a=atom(tau).reshape(-1,len(rhs))
        h=(a.conj()@rhs).reshape(nt,nx,len(y))
        logp=np.abs(h)**2/(V*(V+16))
        offset=logp.max((0,1))
        w=np.exp(logp-offset)
        norm=w.sum((0,1))
        mass[i]=offset+np.log(norm)
        w/=norm
        mean[0,i]=x@w.sum(0)
        mean[1,i]=ci*(t@w.sum(1))/2000
        mean[2,i]=np.einsum('ijk,ijk->k',w,h)/(V+16)
    pc=np.exp(mass-mass.max(0))
    pc/=pc.sum(0)
    mx,mz,ma=(mean*pc).sum(1)
    return dict(c=c@pc,pc=pc,axis=c,x=mx.real,z=mz.real,alpha=ma)

if __name__=='__main__':
    c,t,alpha,noise=data()
    d='mono30'
    y=alpha*atom(delay(c,t,d,.1))+noise
    r=joint(y)
    details=[]
    row=summarize(d,'free_x',r,c,c*t/2000,alpha,details)
    row['x_rmse_um']=1000*np.sqrt(np.mean((r['x']-.1)**2))
    row['x_median_ae_um']=1000*np.median(abs(r['x']-.1))
    print(row,flush=True)
    for i in range(N):
        details[i].update(x_true=.1,x_mean=r['x'][i])
    save('joint.csv',[row])
    save('joint_trials.csv',details)
    fine=joint(y[:6],nc=480,nt=300,nx=150)
    save('joint_refinement.csv',[dict(parameter=k,max_diff=np.max(abs(fine[k]-r[k][:6]))) for k in ('c','z','x','alpha')])
