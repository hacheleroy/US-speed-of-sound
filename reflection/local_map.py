"""Local information experiment only. Independent, labelled echoes, unit modulus.
Lengths in mm times delta slowness in us/m give ns. No nonlinear map recovery.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_solve,cho_factor
from echo import DESIGNS,F,P,V,OUT,save,SEED,N

L=32
S=1e6/1540
Z,X=np.indices((L,L))+.5
XY=np.column_stack([X.ravel(),Z.ravel()])
K=100*np.exp(-cdist(XY,XY)/2.5)
HALF=np.where(Z.ravel()<16,1.,-1.)
LR=np.where(X.ravel()<16,1.,-1.)
TARGETS={'bottom':[(x,32.) for x in np.arange(1.,32.,2.)],
         'levels':[(x,8.*(1+i%4)) for i,x in enumerate(np.arange(1.,32.,2.))]}

def leg(a,x,z):
    # Cell boundaries, including equal sharing on internal vertical edges.
    cuts=np.arange(z+1)/z
    if a!=x:
        t=(np.arange(1,L)-a)/(x-a)
        cuts=np.unique(np.r_[cuts,t[(t>0)&(t<1)]])
    mid=(cuts[1:]+cuts[:-1])/2
    ix=np.floor(a+mid*(x-a)).astype(int)
    iz=np.floor(z*mid).astype(int)
    length=np.hypot(x-a,z)
    row=np.bincount(iz*L+ix,weights=np.diff(cuts)*length,minlength=L*L)
    if a==x and x.is_integer() and x>0:
        row=(row+np.roll(row,-1))/2
    return row,np.array([x-a,z])*S/length

def paths(d,x,z):
    legs={float(a):leg(float(a),float(x),z) for a in np.unique(DESIGNS[d])+16}
    pairs=[(legs[a+16],legs[b+16]) for a,b in zip(*DESIGNS[d])]
    return [np.stack([i[k]+j[k] for i,j in pairs]) for k in (0,1)]

def whitener(mode='common'):
    # Square root of efficient delay Fisher information, after eliminating alpha.
    J=np.ones((16,16))/16
    f2=P**2@F**2
    b=np.sqrt(f2-(P**2@F)**2)
    if mode=='independent':
        return np.sqrt(2/V)*2*np.pi*1e-3*b*np.eye(16)
    return np.sqrt(2/V)*2*np.pi*1e-3*(np.sqrt(f2)*(np.eye(16)-J)+b*J)

def effective(d,layout,mode='common',free=True):
    blocks=[]
    W=whitener(mode)
    for x,z in TARGETS[layout]:
        a,b=paths(d,x,z)
        h=W@a
        if free:
            u,s,_=np.linalg.svd(W@b,full_matrices=True)
            q=u[:,np.count_nonzero(s>1e-8):]
            h=q.T@h
            h[abs(h)<1e-12]=0.
        blocks.append(h)
    return np.vstack(blocks)

def posterior(h):
    B=K@h.T
    G=cho_solve(cho_factor(h@B+np.eye(len(h))),B.T).T
    C=K-G@B.T
    return G,(C+C.T)/2

def ratio(C,v):
    return np.sqrt((v@C@v)/(v@K@v))

def main():
    g=np.random.default_rng(SEED+10)
    sims=np.linalg.cholesky(K)@g.standard_normal((L*L,N))
    noise=g.standard_normal((256,N))
    rows=[]
    arrays={}
    for layout in TARGETS:
        for d in DESIGNS:
            for mode,free in [('common',True),('common',False),('independent',True)]:
                h=effective(d,layout,mode,free)
                G,C=posterior(h)
                m=G@(h@sims+noise[:len(h)])
                err=np.sqrt(np.mean((1e6/(S+m)-1e6/(S+sims))**2,axis=0))
                row=dict(layout=layout,design=d,reflectivity=mode,free_xy=int(free),
                     rank=np.linalg.matrix_rank(h,tol=1e-8),dof=np.sum(G*h.T),
                     contrast_norm=np.linalg.norm(h@HALF),depth_ratio=ratio(C,HALF),
                     lateral_ratio=ratio(C,LR),rmse=err.mean(),se=err.std(ddof=1)/np.sqrt(N))
                rows.append(row)
                if mode=='common' and free:
                    arrays[d+'_'+layout]=np.sqrt(np.diag(C)).reshape(L,L)
                    arrays['sv_'+d+'_'+layout]=np.linalg.svd(h,compute_uv=False)
    save('local.csv',rows)
    np.savez(OUT/'map_sd.npz',**arrays)

if __name__=='__main__':
    main()
