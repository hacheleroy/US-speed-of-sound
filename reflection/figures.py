"""Generate the vector figures used in the note."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from echo import OUT
from stats import read,subset,errors
from local_map import TARGETS
ink='#16324b'
teal='#00756b'
orange='#bd4b2d'
blue='#316cb0'
gray='#53677b'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#A5B6BF','axes.labelcolor':ink,'text.color':ink,
        'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold',
        'axes.titlesize':10,'pdf.fonttype':42})
def finish(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def principle():
    fig,(l,r)=plt.subplots(1,2,figsize=(7.1,2.52),layout='constrained')
    u=np.linspace(-15,15,201)
    for c,col in zip([1460,1540,1620],[orange,gray,teal]):
        z=c*26/2000
        l.plot(u,2000*np.hypot(u,z)/c,c=col,lw=1.8,label=f'{c} m/s · {z:.2f} mm'.replace('.',','))
    l.set(title='A   Même temps au centre',xlabel='Position monostatique (mm)',ylabel='Temps aller-retour (µs)',ylim=(25.5,35))
    l.legend(frameon=False,loc='upper center',fontsize=8)
    q=np.load(OUT/'marginals.npz')
    r.axvline(float(q['truth']),ls=':',lw=1.4,color=ink,label='Vitesse simulée')
    for key,label,col in [('center','Centre',gray),('mono10','10 mm',orange),('mono30','30 mm',teal)]:
        r.semilogy(q['axis'],2*q[key],label=label,c=col,lw=1.8)
    r.set(title='B   Vitesse après observation',xlabel='Vitesse (m/s)',ylabel='Densité (s/m)',xlim=(1440,1640),ylim=(.0001,2))
    r.legend(loc='upper left' if q['truth']>1540 else 'upper right',frameon=False,fontsize=8)
    finish(fig,'principle')
def sensitivity():
    a=read('trials.csv')
    b=read('joint_trials.csv')
    r=subset(a,'mono30')
    fig,(l,m)=plt.subplots(1,2,figsize=(7.15,2.46),layout='constrained')
    for j,col,label in [(subset(a,'mono30','x100um'),orange,'Position imposée'),(b,teal,'Position estimée')]:
        v=np.sort(abs(errors(j)))
        l.step(v,np.arange(1,len(v)+1)/len(v)*100,label=label,c=col,lw=1.8)
    l.set(xscale='log',xlim=(.05,150),ylim=(0,102),xlabel='Erreur absolue de vitesse (m/s)',ylabel='Essais cumulés (%)',title='A   Cible décalée de 100 µm')
    l.legend(frameon=False,fontsize=8,loc='upper left')
    m.scatter(r['abs_alpha'],abs(errors(r)),s=10,alpha=.72,color=teal,linewidth=0)
    m.axhline(20,color=orange,lw=1,ls='--')
    m.set(yscale='log',xlabel='Module de la réflectivité simulée',ylabel='Erreur absolue (m/s)',title='B   Cible centrée et bien localisée')
    for ax in [l,m]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d8e2e8',lw=.6)
    finish(fig,'sensitivity')
def maps():
    v=np.load(OUT/'map_sd.npz')
    fig,ax=plt.subplots(1,3,figsize=(7.1,2.58),layout='constrained')
    for j,(d,k,t) in enumerate([('mono30','bottom','A   Au fond · mono 30'),('mono30','levels','B   Répartis · mono 30'),('grid4','levels','C   Répartis · 4 × 4')]):
        a=ax[j]
        im=a.imshow(v[d+'_'+k],extent=(0,32,32,0),vmin=0,vmax=10,cmap='viridis_r',interpolation='nearest')
        a.scatter(*np.array(TARGETS[k]).T,marker='o',s=14,c='white',edgecolors=ink,lw=.7,clip_on=False,zorder=3)
        a.set(title=t,xlabel='Position (mm)',xticks=[0,8,16,24,32],yticks=[0,8,16,24,32])
        if j==0:
            a.set_ylabel('Profondeur (mm)')
        else:
            a.set_yticklabels([])
    fig.colorbar(im,ax=ax,shrink=.82,pad=.02,label='Écart-type (µs/m)')
    finish(fig,'maps')
if __name__=='__main__':
    principle()
    maps()
    sensitivity()
