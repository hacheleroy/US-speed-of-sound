import unittest
import numpy as np
from echo import delay,DESIGNS,atom,grid,infer,V,P,F
from local_map import effective,paths,HALF,whitener,posterior,K
from lateral import joint

class TestEcho(unittest.TestCase):
    def test_scale_and_reciprocity(self):
        np.testing.assert_allclose(delay(1440,26.,'center'),delay(1640,26.,'center'))
        tau=delay(1580,26.,'grid4',.1).reshape(4,4)
        np.testing.assert_allclose(tau,tau.T)
    def test_parabola(self):
        c,x,t=1551.,.12,26.2
        u=DESIGNS['mono30'][0]
        a,b,d=np.polyfit(u,delay(c,t,'mono30',x)**2,2)
        np.testing.assert_allclose([2000/np.sqrt(a),-b/(2*a),np.sqrt(d/a-x*x)],[c,x,c*t/2000])
    def test_flat(self):
        y=atom(delay(1501,26.,'center'))[None]
        np.testing.assert_allclose(infer(y,'center',20,21)['pc'],.05,atol=1e-10)
    def test_direct_covariance(self):
        # Check the marginal likelihood against independent dense Gaussian solves.
        y=atom(delay(1520,26.,'grid4')).ravel()*.04
        c,t=grid(3,3)
        score=np.zeros((3,3))
        for i,ci in enumerate(c):
            for j,tj in enumerate(t):
                a=atom(delay(ci,tj,'grid4')).ravel()
                M=V*np.eye(len(a))+np.outer(a,a.conj())
                score[i,j]=-np.vdot(y,np.linalg.solve(M,y)).real-np.linalg.slogdet(M)[1]
        w=np.exp(score-score.max())
        np.testing.assert_allclose(infer(y.reshape(1,16,-1),'grid4',3,3)['pc'][:,0],w.sum(1)/w.sum())
    def test_joint(self):
        c,t=grid(8,9)
        y=atom(delay(c[4],t[4],'mono30',.1))[None]
        r=joint(y,nc=8,nt=9,nx=3)
        self.assertAlmostEqual(r['x'][0],.1,places=5)
        self.assertAlmostEqual(r['c'][0],c[4],places=4)
    def test_whitening(self):
        a=atom(delay(1540.,26.,'tx1'))
        v=a.ravel()
        J=np.einsum('ij,ik->ijk',np.eye(16),a*(-2j*np.pi*F*1e-3)).reshape(16,-1).T
        Q=J-np.outer(v,v.conj()@J)/np.vdot(v,v)
        W=whitener()
        np.testing.assert_allclose(2/V*(Q.conj().T@Q).real,W.T@W,atol=1e-14)
    def test_rays(self):
        for d,(a,b) in DESIGNS.items():
            A,B=paths(d,12.,24.)
            np.testing.assert_allclose(A.sum(1),np.hypot(a+4,24)+np.hypot(b+4,24))
            def times(x,z):
                return (np.hypot(a+16-x,z)+np.hypot(b+16-x,z))*1e6/1540
            e=1e-5
            np.testing.assert_allclose(B[:,0],(times(12+e,24)-times(12-e,24))/(2*e),atol=1e-5)
            np.testing.assert_allclose(B[:,1],(times(12,24+e)-times(12,24-e))/(2*e),atol=1e-5)
    def test_nullspace(self):
        for d in DESIGNS:
            np.testing.assert_allclose(effective(d,'bottom')@HALF,0.,atol=1e-10)
        self.assertTrue(np.linalg.norm(effective('mono30','levels')@HALF)>1)
        self.assertEqual(np.linalg.matrix_rank(effective('grid4','levels'),tol=1e-8),32)
        self.assertFalse(effective('center','levels').any())
    def test_overlap(self):
        from overlap import pair
        self.assertAlmostEqual(pair(1540.,20.,0.)['weak_var'],1.)
        for dz in (.01,.05,.1):
            q=pair(1540.,20.,dz)
            self.assertAlmostEqual(q['weak_var'],1/(1+16*(1-q['coherence'])/V))
    def test_posterior(self):
        h=effective('tx1','levels')
        G,C=posterior(h)
        np.testing.assert_allclose(C@h.T,G,atol=1e-8)
        np.linalg.cholesky(C)
        self.assertTrue(np.all(np.diag(C)<=np.diag(K)+1e-10))
if __name__=='__main__':
    unittest.main()
