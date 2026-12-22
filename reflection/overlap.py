"""Two nearby on-axis points at known support. Oracle conditioning, no inversion of c."""
import numpy as np
from echo import atom,delay,save,V
def pair(c,z,dz,d='mono30'):
    A=atom(delay(c,2000*np.array([z,z+dz])/c,d)).reshape(2,-1).T
    G=A.conj().T@A
    rho=abs(G[0,1])/16
    C=np.linalg.inv(np.eye(2)+G/V)
    return dict(dz_um=1000*dz,coherence=rho,weak_var=float(np.linalg.eigvalsh(C)[1]),
                strong_var=float(np.linalg.eigvalsh(C)[0]))
if __name__=='__main__':
    rows=[pair(1540.,20.,dz*.001) for dz in [0,1,5,10,20,50,100,200,500]]
    save('overlap.csv',rows)
