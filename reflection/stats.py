"""Resample paired trials, not individual channels."""
import numpy as np
from echo import OUT,N,SEED,save

def read(name):
    return np.genfromtxt(OUT/name,names=True,dtype=None,encoding='utf8',delimiter=',')
def subset(a,d,case='matched'):
    return a[(a['design']==d)&(a['case']==case)]
def errors(a):
    return a['c_mean']-a['c_true']
def main():
    a=read('trials.csv')
    b=read('joint_trials.csv')
    idx=np.random.default_rng(SEED+50).integers(N,size=(5000,N))
    ref=subset(a,'mono30')
    rows=[]
    for A,B in [(ref,subset(a,d)) for d in ['mono10','tx1','grid4']]+[(b,subset(a,'mono30','x100um')),(b,ref)]:
        assert np.array_equal(A['c_true'],B['c_true'])
        rms=lambda x:np.sqrt(np.mean(x*x,axis=-1))
        u,v=errors(A),errors(B)
        low,high=np.quantile(rms(u[idx])-rms(v[idx]),[.025,.975])
        rows.append(dict(A=A['design'][0]+'_'+A['case'][0],B=B['design'][0]+'_'+B['case'][0],
                      rmse_difference=rms(u)-rms(v),low=low,high=high))
    save('paired.csv',rows)
    rows=[]
    for trial in [ref,b]:
        order=np.argsort(trial['abs_alpha'])
        for k,ii in enumerate(np.array_split(order,4)):
            e=errors(trial)[ii]
            rows.append(dict(case=trial['case'][0],quartile=k+1,n=len(ii),max_amplitude=trial['abs_alpha'][ii].max(),
                rmse=rms(e),share_sse=np.sum(e**2)/np.sum(errors(trial)**2),n20=np.sum(abs(e)>20)))
    save('amplitude.csv',rows)
if __name__=='__main__':
    main()
